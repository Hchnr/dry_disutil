"""Build a cold OLMo factor artifact and replay the original native arithmetic fixtures."""

import argparse
import fcntl
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from drydistill.olmo_shared_qk_residual import FACTOR_FILE, load_shared_qk_residual
from drydistill.query_compact import read_weights
from scripts import audit_olmo31_high_band_shared_factor as spectrum
from scripts import eval_olmo31_distance_arithmetic_holdout as original
from scripts import export_olmo31_lag_operator_swaps as lag
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = spectrum.REPORT / "physical", lag.WORK / "shared_high_band_factor"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "checkpoint.json"
ROLE = "shared_gain_weighted_high_rows"
MODEL = lag.MODEL
NATIVE, READ, WRITE = original.native, lag.READ, lag.WRITE
DENSE_ROWS_CHECK = original.REPORT / "ffn_funded_qk/checkpoint.json"


def freeze():
    weights = READ(lag.LOCK)
    spectral = READ(spectrum.RESULT)
    verify(spectrum.LOCK, spectral["protocol_sha256"])
    donor = READ(DENSE_ROWS_CHECK)["models"]["ffn_funded_high_quartile"]
    baseline = original.freeze()
    plan = {
        "pins": {str(f): sha(f) for f in (
            Path(__file__), Path(NATIVE.__file__), Path(spectrum.__file__), lag.LOCK, spectrum.LOCK,
            spectrum.RESULT, DENSE_ROWS_CHECK, original.LOCK, original.ROWS,
            Path("src/drydistill/olmo_shared_qk_residual.py"),
        )},
        "source_action": weights["source_compact"], "data_free_ffn_slices": donor, "dense": weights["dense"],
        "base_parameter_limit": weights["parameters"], "role": ROLE,
        "shape": {k: baseline[k] for k in ("batch", "groups", "shape", "stops", "draws", "seed")},
        "scope": "Reuse precisely the FFN channels removed by the fixed exact-row funded arm. Keep the "
                 "action Q/K projections including their original RMS compensators. Restore the omitted "
                 "highest-frequency slots with a per-layer shared BF16 input basis, independent Q/K "
                 "coefficients and their original BF16 gains. Insert restored normalized outputs using "
                 "the unchanged compact projection denominator. Retain actual RoPE axes and position "
                 "tables. Freeze the original 48 arithmetic pairs as retrospective deployment probes.",
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, plan)
    return plan


def factors(plan, cfg, state):
    qk = {}
    band = torch.arange(cfg["hidden_size"]) % 64 < 16
    for row in READ(spectrum.RESULT)["layers"]:
        i, rank = row["layer"], row["rank"]
        raw, gain = {}, {}
        for side, name in lag.SIDES.items():
            stem = f"model.layers.{i}.self_attn.{side}"
            mask = band.clone()
            mask[cfg[name][i]["keep"]] = False
            ids = mask.nonzero(as_tuple=True)[0]
            qk[f"{i}.{side}.rows"] = ids
            raw[side] = state[stem + "_proj.weight"][ids].float()
            gain[side] = state[stem + "_norm.weight"][ids]
            qk[f"{i}.{side}.gains"] = gain[side]
        w, g = torch.cat(list(raw.values())), torch.cat(list(gain.values()))
        basis, _ = spectrum.weighted_root(w, g, rank)
        qk[f"{i}.basis"] = basis.T.bfloat16().contiguous()
        for side in lag.SIDES:
            qk[f"{i}.{side}.coefficients"] = (raw[side] @ basis).bfloat16().contiguous()
    factor_parameters = sum(x.numel() for key, x in qk.items() if not key.endswith(".rows"))
    if factor_parameters > spectrum.PER_LAYER * len(cfg["layer_types"]):
        raise ValueError("Shared factors exceed the recorded physical allocation")
    return qk, factor_parameters


@torch.inference_mode()
def export(plan):
    with (WORK / "export.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if RECEIPT.exists():
            verify(LOCK, READ(RECEIPT)["protocol_sha256"])
            return
        out = WORK / ROLE
        if out.exists():
            raise ValueError("An unregistered artifact occupies the destination")
        action, donor, dense = (plan[k] for k in ("source_action", "data_free_ffn_slices", "dense"))
        checks = [(Path(s["path"]) / n, h) for s in (action, donor, dense)
                  for n, h in (s["shards"] | s["metadata"]).items()]
        with ThreadPoolExecutor(max_workers=6) as workers:
            list(workers.map(lambda item: verify(*item), checks))
        source = Path(action["path"])
        cfg = READ(source / "config.json")
        middle = READ(Path(donor["path"]) / "config.json")["intermediate_sizes"]
        state, donor_tensors = read_weights(source), read_weights(Path(donor["path"]))
        if any(a - b != 64 for a, b in zip(cfg["intermediate_sizes"], middle, strict=True)):
            raise ValueError("Wrong pinned 64-channel per-layer FFN funding")
        changed = {k for k in state if ".mlp." in k and k.endswith("_proj.weight")}
        base = {key: donor_tensors[key] if key in changed else value for key, value in state.items()}
        del donor_tensors
        restored, factor_count = factors(plan, cfg, read_weights(Path(dense["path"])))
        count = sum(t.numel() for t in base.values()) + factor_count
        if count > plan["base_parameter_limit"]:
            raise ValueError("Shared factor artifact exceeds the original 5.098 percent parameter cap")
        tuned_config = cfg | {"intermediate_sizes": middle, "shared_qk_residual_parameters": count}
        with TemporaryDirectory(prefix=".export-", dir=WORK) as tmp:
            stage = Path(tmp) / ROLE
            stage.mkdir(mode=0o700)
            for f in source.iterdir():
                if f.name not in (MODEL, "config.json", "mapping.json"):
                    shutil.copyfile(f, stage / f.name)
            write_json(stage / "config.json", tuned_config)
            save_file(base, stage / MODEL, metadata={"format": "pt"})
            save_file(restored, stage / FACTOR_FILE, metadata={"format": "pt"})
            shards = {f: sha(stage / f) for f in (MODEL, FACTOR_FILE)}
            spec = NATIVE.model_record({"path": stage, "shards": shards, "parameters": count})
            reloaded = load_shared_qk_residual(stage, "cpu")
            if not torch.equal(reloaded.lm_head.weight, state[lag.HEAD]):
                raise ValueError("The whole BF16 output head changed during export")
            for layer in reloaded.model.layers:
                attn = layer.self_attn
                if attn.q_proj.basis_ref() is not attn.k_proj.basis_ref():
                    raise ValueError("The standalone layer lost physical sharing of the input basis")
            del reloaded
            stage.rename(out)
        result = {"protocol_sha256": sha(LOCK), "models": {ROLE: spec | {"path": str(out)}},
                  "base_native_parameters": count - factor_count, "shared_residual_parameters": factor_count,
                  "unused_parameters": plan["base_parameter_limit"] - count,
                  "same_exact_ffn_slicing_as_direct_rows": len(changed),
                  "unchanged_full_output_head": True, "cpu_native_cold_reload": True}
        WRITE(RECEIPT, result)
        print(RECEIPT, sha(RECEIPT), count, result["unused_parameters"], flush=True)


def run(plan, group, gpu):
    receipt = READ(RECEIPT)
    verify(LOCK, receipt["protocol_sha256"])
    controls = READ(original.LOCK)
    controls["models"][ROLE] = receipt["models"][ROLE]
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with (
        patch.multiple(NATIVE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=original.ROWS,
                       load_variable=load_shared_qk_residual),
        lease.open("a") as handle,
    ):
        fcntl.flock(handle, fcntl.LOCK_EX)
        NATIVE.run(controls, ROLE, group, gpu)


def compare():
    controls = READ(original.LOCK)
    source_check = original.REPORT / "comparison.json"
    old_packets = READ(source_check)["packets"]
    rows = READ(original.ROWS)
    receipts, results = {}, {}
    comparison_roles = (ROLE, original.ACTION, original.LARGER)
    for role in comparison_roles:
        new = role == ROLE
        lock = LOCK if new else original.LOCK
        work, report = (WORK, REPORT) if new else (original.WORK, original.REPORT)
        role_states = {}
        with patch.multiple(NATIVE, LOCK=lock, WORK=work, REPORT=report, ROWS=original.ROWS):
            for group in NATIVE.GROUPS:
                collected = {}
                for start in range(0, len(rows[group]), controls["batch"]):
                    keys = [x["id"] for x in rows[group][start:start + controls["batch"]]]
                    path, _ = NATIVE.packet_paths(role, group, start)
                    if not new:
                        verify(path, old_packets[str(path)])
                    packet = NATIVE.read_result(role, group, start, sha(lock), keys)
                    collected.update((x["id"], x) for x in packet)
                    receipts[str(path)] = sha(path)
                role_states[group] = [collected[x["id"]] for x in rows[group]]
        results[role] = role_states
    counts = {r: {original.VIEWS[g]: {
        "strict": sum(x["strict"] for x in series), "exact": sum(x["correct"] for x in series),
        "eos": sum(x["finish"] == "eos" for x in series),
    } for g, series in a.items()} for r, a in results.items()}
    effects = {}
    n = len(rows[NATIVE.GROUPS[0]])
    boot = np.random.default_rng(controls["seed"]).integers(n, size=(controls["draws"], n))
    for r in comparison_roles[1:]:
        arr = np.array([[a["strict"] - b["strict"] for a, b in zip(results[ROLE][g], results[r][g], strict=True)]
                        for g in NATIVE.GROUPS])
        effects[r] = {label: {"delta_pp": float(100 * x.mean()),
                              "ci95_pp": (100 * np.quantile(x[boot].mean(1), [.025, .975])).tolist()}
                      for label, x in zip(("near", "far", "far_minus_near"),
                                          (arr[0], arr[1], arr[1] - arr[0]), strict=True)}
    result = {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(RECEIPT), "counts": counts,
              "paired_strict": effects, "receipts": receipts}
    WRITE(REPORT / "comparison.json", result)
    print(counts, effects, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("export")
    sub.add_parser("compare")
    gen = sub.add_parser("run")
    gen.add_argument("group", choices=NATIVE.GROUPS)
    gen.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    torch.set_num_threads(16 if args.stage == "export" else 4)
    info = freeze()
    if args.stage == "export":
        export(info)
    elif args.stage == "run":
        run(info, args.group, args.gpu)
    else:
        compare()
