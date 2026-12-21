"""Keep the first half of the Q/K sidecar exact and optimize only the late ranks."""

import argparse
import fcntl
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from drydistill.olmo_layerwise_qk_residual import FACTOR_FILE, load_layerwise_qk_residual
from drydistill.olmo_shared_qk_residual import FACTOR_FILE as LOCAL_SIDECAR
from drydistill.query_compact import read_weights
from scripts import audit_olmo31_global_high_band_ranks as audit
from scripts import export_olmo31_shared_qk_residual as local
from scripts.ifeval_run import sha, verify, write_json

REPORT = audit.REPORT / "late_only_ranks"
WORK = local.WORK.parent / "late_only_ranks"
LOCK, RECEIPT = REPORT / "protocol.json", REPORT / "checkpoints.json"
READ, WRITE = local.READ, local.WRITE
FIRST = 16
MODES = {"shared": "late_shared_early_exact", "separate": "late_separate_early_exact"}


def nparams(tensors):
    return sum(x.numel() for k, x in tensors.items() if not k.endswith(".rows"))


def early_tensors(spec):
    root = Path(spec["path"])
    return {k: v for k, v in load_file(root / LOCAL_SIDECAR).items() if int(k.split(".", 1)[0]) < FIRST}


def allocate(spectrum, early_parameters):
    tail = spectrum["layers"][FIRST:]
    gain_charge = sum(x["blocks"]["shared"]["omitted_rows"] for x in tail)
    remaining = spectrum["budget"] - early_parameters - gain_charge
    out = {}
    for mode, names, floor in (("shared", ("shared",), 64), ("separate", ("q", "k"), 32)):
        blocks = [{"layer": row["layer"], "side": side, "cost": row["blocks"][side]["unit_cost"],
                   "spectrum": np.array(row["blocks"][side]["full_squared_singular_values"])}
                  for row in tail for side in names]
        allocated = audit.allocation(blocks, remaining, floor)
        total = early_parameters + gain_charge + allocated["factor_parameters"]
        if total > spectrum["budget"] or allocated["ideal_upper_pct"] - allocated["ideal_gain_recovered_pct"] > 1e-3:
            raise ValueError("The independently balanced late rank allocation did not certify")
        out[mode] = allocated | {
            "late_explicit_gain_parameters": gain_charge, "early_exact_parameters": early_parameters,
            "total_residual_parameters": total,
            "unused_cap": spectrum["budget"] - total,
            "blocks": [[x["layer"], x["side"], r] for x, r in zip(blocks, allocated["ranks"], strict=True)],
        }
    return out


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for name, digest in plan["pins"].items():
            verify(name, digest)
        return plan
    record, prior, spectrum = map(READ, (local.RECEIPT, local.LOCK, audit.RESULT))
    verify(local.LOCK, record["protocol_sha256"])
    verify(audit.LOCK, spectrum["protocol_sha256"])
    base = record["models"][local.ROLE]
    root = Path(base["path"])
    verify(root / LOCAL_SIDECAR, base["shards"][LOCAL_SIDECAR])
    early = early_tensors(base)
    counts = nparams(early)
    if record["base_native_parameters"] + spectrum["budget"] != prior["base_parameter_limit"]:
        raise ValueError("The original funding cuts no longer match the cap")
    fixed = allocate(spectrum, counts)
    paths = (Path(__file__), Path(audit.__file__), audit.LOCK, audit.RESULT, local.RECEIPT, local.LOCK,
             Path("src/drydistill/olmo_layerwise_qk_residual.py"))
    plan = {
        "pins": {str(p): sha(p) for p in paths},
        "source": base, "dense": prior["dense"], "base_native_parameters": record["base_native_parameters"],
        "full_parameter_cap": prior["base_parameter_limit"], "early_layers_exact": list(range(FIRST)),
        "allocations": fixed, "roles": MODES,
        "scope": "No new samples or activation fitting. Keep the local shared artifact's first 16 layer "
                 "factor tensors exactly, and leave the entire BF16 base shard unchanged. Optimize only "
                 "late rank counts under the remaining physical budget and explicit gain cost. Match two "
                 "arms with the same early parameters, restored slots, Q/K RMS denominators, FFN cuts, "
                 "and full output head. Fix shared vs independent and rank floors before generation.",
    }
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    WRITE(LOCK, plan)
    print("frozen early", counts, "late allocations", {m: (p["unused_cap"], p["ideal_gain_recovered_pct"])
                                                   for m, p in fixed.items()}, flush=True)
    return plan


def build_late(plan, cfg, dense):
    reference = READ(audit.RESULT)
    ranks = {m: {(i, side): count for i, side, count in p["blocks"]} for m, p in plan["allocations"].items()}
    sidecars = {m: {} for m in MODES}
    measurements = {m: [] for m in MODES}
    for row in reference["layers"][FIRST:]:
        i = row["layer"]
        groups, _ = audit.layer_groups(dense, cfg, i)
        for mode, sides in (("shared", ("shared",)), ("separate", ("q", "k"))):
            factors = sidecars[mode]
            for side in sides:
                raw, gain = groups[side]
                values, vectors, _ = audit.spectrum(raw, gain)
                expected = row["blocks"][side]
                np.testing.assert_allclose(values, expected["full_squared_singular_values"], atol=1e-10, rtol=1e-9)
                rank = ranks[mode][i, side]
                eig = torch.from_numpy(values[:rank]).clamp_min(1e-30).sqrt()
                weighted = raw.double() * gain.double()[:, None]
                basis = ((weighted.T @ torch.from_numpy(vectors[:, :rank])) / eig).float()
                prefix = f"{i}" if side == "shared" else f"{i}.{side}"
                stored_basis = basis.T.bfloat16().contiguous()
                factors[f"{prefix}.basis"] = stored_basis
                coefficients = (raw @ basis).bfloat16().contiguous()
                energy = weighted.square().sum()
                reconstructed = coefficients.float() @ stored_basis.float()
                residual = ((raw - reconstructed).double() * gain.double()[:, None]).square().sum()
                measurements[mode].append({
                    "layer": i, "projection": side, "rank": rank, "energy": float(energy),
                    "residual": float(residual),
                })
                if side == "shared":
                    split = len(groups["q"][0])
                    factors[f"{i}.q.coefficients"] = coefficients[:split].contiguous()
                    factors[f"{i}.k.coefficients"] = coefficients[split:].contiguous()
                else:
                    factors[f"{prefix}.coefficients"] = coefficients
            for side, field in local.lag.SIDES.items():
                half = cfg["hidden_size"] // cfg["num_attention_heads"] // 2
                band = torch.arange(cfg["hidden_size"]).remainder(half) < half // 4
                band[cfg[field][i]["keep"]] = False
                ids = band.nonzero(as_tuple=True)[0]
                if len(ids) != row["blocks"][side]["omitted_rows"]:
                    raise ValueError("A restored Q/K index set differs from the spectrum")
                stem = f"model.layers.{i}.self_attn.{side}"
                factors[f"{i}.{side}.rows"] = ids
                factors[f"{i}.{side}.gains"] = dense[stem + "_norm.weight"][ids]
        print("factorized late layer", i, flush=True)
    return sidecars, measurements


@torch.inference_mode()
def export(plan):
    with (WORK / "export.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if RECEIPT.exists():
            verify(LOCK, READ(RECEIPT)["protocol_sha256"])
            return
        base = plan["source"]
        source = Path(base["path"])
        checks = [(Path(spec["path"]) / name, digest) for spec in (base, plan["dense"])
                  for name, digest in (spec["shards"] | spec["metadata"]).items()]
        with ThreadPoolExecutor(max_workers=6) as workers:
            list(workers.map(lambda pair: verify(*pair), checks))
        cfg = READ(source / "config.json")
        first = early_tensors(base)
        sidecars, measurements = build_late(plan, cfg, read_weights(Path(plan["dense"]["path"])))
        ordered_results = {}
        for mode, role in MODES.items():
            tensors = first | sidecars[mode]
            count = plan["base_native_parameters"] + nparams(tensors)
            if (count != plan["allocations"][mode]["total_residual_parameters"] + plan["base_native_parameters"]
                    or count > plan["full_parameter_cap"]):
                raise ValueError("Hybrid sidecar parameter count does not match the exact predicted cap")
            config = cfg.copy()
            del config["shared_qk_residual_parameters"]
            config["layerwise_qk_factor_layout"] = ["shared"] * FIRST + [mode] * (len(cfg["layer_types"]) - FIRST)
            config["layerwise_qk_residual_parameters"] = count
            target = WORK / role
            if target.exists():
                raise FileExistsError(target)
            with TemporaryDirectory(prefix=".build-", dir=WORK) as scratch:
                stage = Path(scratch) / role
                stage.mkdir(mode=0o700)
                for p in source.iterdir():
                    if p.is_file() and p.name not in ("config.json", "mapping.json", LOCAL_SIDECAR):
                        shutil.copyfile(p, stage / p.name)
                verify(stage / local.MODEL, base["shards"][local.MODEL])
                save_file(tensors, stage / FACTOR_FILE, metadata={"format": "pt"})
                serialized = load_file(stage / FACTOR_FILE)
                if any(not torch.equal(serialized[k].view(torch.int16) if v.dtype == torch.bfloat16 else serialized[k],
                                       v.view(torch.int16) if v.dtype == torch.bfloat16 else v)
                       for k, v in first.items()):
                    raise ValueError("An originally shared early factor changed its stored bits")
                write_json(stage / "config.json", config)
                model = load_layerwise_qk_residual(stage, "cpu")
                head_path = model.lm_head.weight
                if head_path.dtype != torch.bfloat16 or sum(x.numel() for x in model.parameters()) != count:
                    raise ValueError("The layerwise checkpoint changed its BF16 head or physical count")
                del model
                spec = local.NATIVE.model_record({
                    "path": stage, "parameters": count,
                    "shards": {local.MODEL: base["shards"][local.MODEL], FACTOR_FILE: sha(stage / FACTOR_FILE)},
                })
                stage.rename(target)
            ordered_results[role] = spec | {"path": str(target)}
            print(role, count, "cap slack", plan["full_parameter_cap"] - count, flush=True)
        value = {"protocol_sha256": sha(LOCK), "models": ordered_results, "early_tensors_exact": len(first),
                 "same_base_bf16_shard": True, "late_bf16_residual": measurements}
        WRITE(RECEIPT, value)
        print(RECEIPT, sha(RECEIPT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "export"))
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    plan = freeze()
    if args.stage == "export":
        export(plan)
