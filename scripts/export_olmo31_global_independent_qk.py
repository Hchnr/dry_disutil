"""Export the audited global-rank, gain-weighted, independently factorized Q/K arm."""

import argparse
import fcntl
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import save_file

from drydistill.olmo_independent_qk_residual import FACTOR_FILE, load_independent_qk_residual
from drydistill.query_compact import read_weights
from scripts import audit_olmo31_global_high_band_ranks as audit
from scripts import export_olmo31_shared_qk_residual as local
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = audit.REPORT / "independent_physical", local.WORK.parent / "global_independent_qk"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "checkpoint.json"
ROLE = "global_independent_gain_weighted_rows"
SCENARIO = "balanced_explicit_gain"
MODEL = local.MODEL
READ, WRITE = audit.READ, audit.WRITE


def freeze():
    results = READ(audit.RESULT)
    verify(audit.LOCK, results["protocol_sha256"])
    previous = READ(local.RECEIPT)
    verify(local.LOCK, previous["protocol_sha256"])
    prior = READ(local.LOCK)
    allocation = results["solutions"][SCENARIO]["separate"]
    if allocation["solver_status"] != 0 or allocation["all_parameters"] > results["budget"]:
        raise ValueError("Require the optimal explicit-gain allocation")
    base = previous["models"][local.ROLE]
    if previous["base_native_parameters"] + results["budget"] != prior["base_parameter_limit"]:
        raise ValueError("Existing FFN cuts do not fund the audited global budget")
    paths = (Path(__file__), Path(audit.__file__), audit.LOCK, audit.RESULT, local.LOCK, local.RECEIPT,
             Path("src/drydistill/olmo_independent_qk_residual.py"),
             Path("src/drydistill/olmo_shared_qk_residual.py"))
    plan = {
        "pins": {str(p): sha(p) for p in paths},
        "role": ROLE, "same_base": base, "same_base_parameters": previous["base_native_parameters"],
        "dense": prior["dense"], "scenario": SCENARIO, "allocation": allocation,
        "action_parameter_cap": prior["base_parameter_limit"],
        "scope": "No calibration input or fitting. Reuse the exact base shard and FFN cuts of the prior "
                 "layer-local shared-factor artifact. Use the frozen global, independent Q/K optimum "
                 "that charges explicit gain storage. Restore the identical highest-frequency omitted "
                 "rows under the original compact RMS denominator and RoPE axes.",
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, plan)
    return plan


def factors(plan, cfg, dense):
    tensors, layers = {}, []
    spectrum = READ(audit.RESULT)
    ranks = iter(plan["allocation"]["ranks"])
    hidden = cfg["hidden_size"]
    half = hidden // cfg["num_attention_heads"] // 2
    band = torch.arange(hidden).remainder(half) < half // 4
    for row in spectrum["layers"]:
        i = row["layer"]
        layer = {"layer": i, "sides": {}}
        for side, key in local.lag.SIDES.items():
            mask = band.clone()
            mask[cfg[key][i]["keep"]] = False
            ids = mask.nonzero(as_tuple=True)[0]
            stem = f"model.layers.{i}.self_attn.{side}"
            raw = dense[stem + "_proj.weight"][ids].float()
            gains = dense[stem + "_norm.weight"][ids]
            rank = next(ranks)
            block = row["blocks"][side]
            if len(ids) != block["omitted_rows"] or hidden + len(ids) != block["unit_cost"]:
                raise ValueError(f"The audited missing row set changed for layer {i} {side.upper()}")
            values, vectors, _ = audit.spectrum(raw, gains)
            np.testing.assert_allclose(values, block["full_squared_singular_values"], atol=1e-10, rtol=1e-9)
            left = torch.from_numpy(vectors[:, :rank])
            weighted = raw.double() * gains.double()[:, None]
            basis_fp32 = ((weighted.T @ left) / torch.from_numpy(values[:rank]).clamp_min(1e-30).sqrt()).float()
            coefficients = (raw @ basis_fp32).bfloat16().contiguous()
            basis = basis_fp32.T.bfloat16().contiguous()
            approximation = coefficients.float() @ basis.float()
            omitted_energy = (raw * gains.float()[:, None]).double().square().sum()
            residual = ((raw - approximation) * gains.float()[:, None]).double().square().sum()
            layer["sides"][side] = {"rank": rank, "count": len(ids), "energy": float(omitted_energy),
                                    "residual": float(residual), "basis_parameters": basis.numel(),
                                    "coefficient_parameters": coefficients.numel(), "gain_parameters": gains.numel()}
            tensors.update({f"{i}.{side}.{k}": v for k, v in
                            {"rows": ids, "gains": gains, "basis": basis, "coefficients": coefficients}.items()})
        layers.append(layer)
        print("factorized", i, {side: value["rank"] for side, value in layer["sides"].items()}, flush=True)
    if next(ranks, None) is not None:
        raise ValueError("Unconsumed global rank blocks")
    parameters = sum(t.numel() for k, t in tensors.items() if not k.endswith(".rows"))
    if parameters != plan["allocation"]["all_parameters"]:
        raise ValueError("BF16 residual inventory differs from the audited allocation")
    sides = [info for row in layers for info in row["sides"].values()]
    return tensors, parameters, layers, 100 * (1 - sum(x["residual"] for x in sides) / sum(x["energy"] for x in sides))


@torch.inference_mode()
def export(plan):
    with (WORK / "export.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if RECEIPT.exists():
            verify(LOCK, READ(RECEIPT)["protocol_sha256"])
            return
        target = WORK / ROLE
        if target.exists():
            raise ValueError("The independent factor destination is occupied without a receipt")
        base, dense = plan["same_base"], plan["dense"]
        source = Path(base["path"])
        hashes = [(Path(m["path"]) / name, digest) for m in (base, dense)
                  for name, digest in (m["shards"] | m["metadata"]).items()]
        with ThreadPoolExecutor(max_workers=5) as threads:
            list(threads.map(lambda pair: verify(*pair), hashes))
        config = READ(source / "config.json")
        tensors, parameters, layers, gain_recovered = factors(plan, config, read_weights(Path(dense["path"])))
        count = plan["same_base_parameters"] + parameters
        if count > plan["action_parameter_cap"]:
            raise ValueError("The independently factored artifact exceeds the original count")
        del config["shared_qk_residual_parameters"]
        config["independent_qk_residual_parameters"] = count
        with TemporaryDirectory(prefix=".export-", dir=WORK) as tmp:
            stage = Path(tmp) / ROLE
            stage.mkdir(mode=0o700)
            for path in source.iterdir():
                if path.is_file() and path.name not in ("config.json", "mapping.json", *base["shards"].keys()):
                    shutil.copyfile(path, stage / path.name)
            shutil.copyfile(source / MODEL, stage / MODEL)
            verify(stage / MODEL, base["shards"][MODEL])
            save_file(tensors, stage / FACTOR_FILE, metadata={"format": "pt"})
            write_json(stage / "config.json", config)
            shards = {MODEL: base["shards"][MODEL], FACTOR_FILE: sha(stage / FACTOR_FILE)}
            new = local.NATIVE.model_record({"path": stage, "shards": shards, "parameters": count})
            loaded = load_independent_qk_residual(stage, "cpu")
            if any(x.self_attn.q_proj.basis_ref() is x.self_attn.k_proj.basis_ref() for x in loaded.model.layers):
                raise ValueError("The candidate loaded a shared input factor rather than independent factors")
            del loaded
            stage.rename(target)
        result = {"protocol_sha256": sha(LOCK), "models": {ROLE: new | {"path": str(target)}},
                  "base_byte_identical_to_layer_local": True, "unmodified_full_bf16_output_head": True,
                  "unchanged_compact_denominator_and_ffn_slices": True, "cpu_native_cold_reload": True,
                  "residual_parameters": parameters, "unused_parameters": plan["action_parameter_cap"] - count,
                  "bf16_gain_recovered_pct": gain_recovered, "layers": layers}
        WRITE(RECEIPT, result)
        print(RECEIPT, sha(RECEIPT), count, gain_recovered, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "export"))
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    contract = freeze()
    if args.stage == "export":
        export(contract)
    else:
        print(LOCK, sha(LOCK), flush=True)
