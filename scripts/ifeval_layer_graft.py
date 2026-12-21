"""Test complete BF16 donor-layer grafts with independent short calibration."""

import argparse
from contextlib import chdir
from itertools import combinations
from pathlib import Path

from drydistill.fusion_export import Weights, _serialize, check_sources, finalize, groups
from drydistill.generation import run as generate_code
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts.ifeval_anchor_layer_rope import ROOT as OLD_ROOT
from scripts.ifeval_anchor_layer_rope import aliases, pinned_runner, ref_model
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_output_layer_rope import verify_previous
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

PLAN = Path("configs/ifeval_layer_graft.json")
LOCK = REPORTS / "ifeval_layer_graft_lock.json"
GEOMETRY = REPORTS / "ifeval_layer_graft_geometry.json"
WEIGHT_ENERGY = REPORTS / "ifeval_layer_graft_weight_energy.json"
CALIBRATION = REPORTS / "ifeval_layer_graft_calibration.json"
ROOT = Path("results/ifeval_fusion/layer_graft")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/ifeval_layer_graft")


def sources(plan):
    code, donor = (Weights(ref_model(plan[k])) for k in ("anchor", "donor"))
    check_sources(code, donor, None)
    return code, donor


def verify_lock(plan):
    verify_previous(plan)
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    for path, checksum in lock["reference_output_sha256"].items():
        verify(path, checksum)
    return lock


def freeze(plan):
    from tokenizers import Tokenizer

    verify_previous(plan)
    (ROOT / "artifacts/f").mkdir(parents=True, exist_ok=True)
    for kind in ("configs", "data"):
        link, target = ROOT / kind, Path(kind).resolve()
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
        if link.resolve() != target:
            raise ValueError(f"unexpected experimental path: {link}")
    if LOCK.exists():
        verify_lock(plan)
        return
    cfg = read_json(DIRECT_CONFIG)
    samples = plan["examples"]
    overlap_inputs = [{**row, "format": row["prompt"], "plain": row["prompt"]} for row in samples]
    overlap = audit_overlap(overlap_inputs, cfg)
    vocab_path = Path(cfg["tokenizer"]["path"]) / "tokenizer.json"
    verify(vocab_path, cfg["tokenizer"]["sha256"])
    tokenizer = Tokenizer.from_file(str(vocab_path))
    model_scans = 2 + 2 * len(plan["bands_zero_based"])
    rows = []
    for sample in samples:
        prompt = plan["calibration_template"].format(prompt=sample["prompt"])
        prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
        answer = tokenizer.encode(sample["response"], add_special_tokens=False).ids + [
            cfg["generation"]["stop_ids"][0]
        ]
        rows.append(
            {
                "id": sample["id"],
                "domain": sample["domain"],
                "partition": sample["partition"],
                "input_ids": prefix + answer[:-1],
                "target_ids": answer,
            }
        )
    count_per_model = sum(len(row["input_ids"]) for row in rows)
    total = count_per_model * model_scans
    if total > plan["total_calibration_input_tokens_max"]:
        raise ValueError(f"the frozen calibration would cost {total} input tokens")
    archives = {}
    for name in aliases(plan):
        for path in (
            OLD_ROOT / "results/generation" / name / "diag.jsonl",
            OLD_ROOT / "ifeval" / name / "rows.jsonl",
        ):
            archives[str(path)] = sha(path)
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "reference_output_sha256": archives,
            "overlap": overlap,
            "input_tokens_per_model": count_per_model,
            "input_tokens_total": total,
            "model_forward_scans": model_scans,
            "rows": rows,
        },
    )
    print(f"frozen input tokens: {model_scans} × {count_per_model} = {total}", flush=True)


def dispersed_near_energy(bands, energy, full, target, count, full_count, capacity):
    import numpy as np

    layer_band = np.repeat(np.arange(len(bands)), [hi - lo for lo, hi in bands])
    local = np.asarray(list(combinations(np.flatnonzero(~full), count - full_count)), dtype=np.int16)
    local_bands = layer_band[local]
    local_counts = np.stack([(local_bands == i).sum(axis=1) for i in range(len(bands))], axis=1)
    local_energy = energy[local].sum(axis=1)
    best = float("inf"), [], 0.0
    for global_layers in combinations(np.flatnonzero(full), full_count):
        global_layers = [int(layer) for layer in global_layers]
        occupancy = local_counts + np.bincount(layer_band[global_layers], minlength=len(bands))
        allowed = (occupancy.max(axis=1) <= capacity) & ((occupancy > 0).sum(axis=1) >= 3)
        combined = local_energy + energy[global_layers].sum()
        cost = np.where(allowed, np.abs(combined / target - 1), np.inf)
        pick = cost.argmin()
        if cost[pick] < best[0]:
            best = float(cost[pick]), sorted([*global_layers, *local[pick].tolist()]), float(combined[pick])
    return best


def match_spread(bands, energies, layer_types, k, max_error, relaxed_capacity=None):
    import numpy as np

    energy = np.asarray(energies)
    full = np.asarray([kind == "full_attention" for kind in layer_types])
    pools = np.asarray([list(combinations(range(lo, hi), k)) for lo, hi in bands])
    coords = np.indices((pools.shape[1],) * len(bands)).reshape(len(bands), -1).T
    dispersed = pools[np.arange(len(bands)), coords].reshape(len(coords), -1)
    energies_spread = energy[dispersed].sum(axis=1)
    counts = full[dispersed].sum(axis=1)
    matches, rejected = {}, {}
    for lo, hi in bands:
        continuous = list(range(lo, hi))
        if len(continuous) != dispersed.shape[1]:
            raise ValueError("the spread control must have as many layers as the continuous block")
        reference_energy = energy[continuous].sum()
        cost = np.abs(energies_spread / reference_energy - 1)
        cost[counts != full[continuous].sum()] = np.inf
        best = cost.argmin()
        name = f"{lo:02d}-{hi - 1:02d}"
        error, spread, spread_energy = (
            float(cost[best]),
            dispersed[best].tolist(),
            float(energies_spread[best]),
        )
        mode = "two_per_band"
        if error > max_error and relaxed_capacity is not None:
            mode = "relaxed_bands"
            error, spread, spread_energy = dispersed_near_energy(
                bands,
                energy,
                full,
                reference_energy,
                len(continuous),
                int(full[continuous].sum()),
                relaxed_capacity,
            )
        if error > max_error:
            rejected[name] = {
                "target": float(reference_energy),
                "best_relative_error": error if np.isfinite(error) else None,
            }
            continue
        matches[name] = {
            "contiguous": continuous,
            "spread": spread,
            "matching_mode": mode,
            "contiguous_bf16_squared_displacement": float(reference_energy),
            "spread_bf16_squared_displacement": spread_energy,
            "relative_bf16_difference": error,
            "full_attention_layers_per_model": int(full[spread].sum()),
        }
    return matches, rejected


def geometry(plan, device):
    import torch

    verify_lock(plan)
    if GEOMETRY.exists():
        verify(LOCK, read_json(GEOMETRY)["lock_sha256"])
        return
    code, donor = sources(plan)
    if not WEIGHT_ENERGY.exists():
        energies = [0.0] * code.cfg["num_hidden_layers"]
        compared = 0
        with torch.inference_mode():
            for layer, _, keys in groups(code):
                if layer is None:
                    continue
                for key in keys:
                    a, b = (source.tensor(key, device) for source in (code, donor))
                    if a.dtype != torch.bfloat16 or b.dtype != a.dtype or a.shape != b.shape:
                        raise ValueError(f"incompatible physical tensors: {key}")
                    energies[layer] += float((a.float() - b.float()).square().sum(dtype=torch.float64))
                compared += len(keys)
        write_json(
            WEIGHT_ENERGY,
            {
                "sources": {
                    plan[key]: sha(source.path / "source.json")
                    for key, source in (("anchor", code), ("donor", donor))
                },
                "physical_bf16_layer_energy": energies,
                "compared_tensors": compared,
            },
        )
    energy = read_json(WEIGHT_ENERGY)
    for key, source in (("anchor", code), ("donor", donor)):
        verify(source.path / "source.json", energy["sources"][plan[key]])
    matches, rejected = match_spread(
        plan["bands_zero_based"],
        energy["physical_bf16_layer_energy"],
        code.cfg["layer_types"],
        plan["spread_layers_per_band"],
        plan["spread_max_relative_bf16_energy_difference"],
        plan["spread_relaxed_max_layers_per_band"],
    )
    if not matches:
        raise ValueError(f"the donor block energy leaves no eligible geometric controls: {rejected}")
    write_json(
        GEOMETRY,
        {
            "lock_sha256": sha(LOCK),
            "weight_energy_sha256": sha(WEIGHT_ENERGY),
            "pairs": matches,
            "rejected_before_calibration": rejected,
        },
    )
    print(matches, rejected, flush=True)


def summarize(rows):
    groups = {}
    for row in rows:
        key = row["partition"] + "_" + row["domain"]
        groups.setdefault(key, []).append(row["loss_nats_per_token"])
    return {key: sum(xs) / len(xs) for key, xs in groups.items()}


def pick_pair(plan, scores, names):
    code = scores[plan["anchor"]]["fit_code"]
    guard = plan["fit_code_cost_ceiling_nats_per_token_vs_code"]
    allowed = [band for band in names if scores[band + "/contiguous"]["fit_code"] <= code + guard]
    fallback = not allowed

    def cost(band):
        stats = scores[band + "/contiguous"]
        code_cost = max(0, stats["fit_code"] - code) if fallback else 0
        return stats["fit_instruction"] + plan["fallback_code_cost_weight"] * code_cost

    return min(allowed or names, key=cost), allowed, fallback


def calibrate(plan, device):
    import torch
    from transformers import AutoModelForCausalLM

    lock = verify_lock(plan)
    geo = read_json(GEOMETRY)
    verify(LOCK, geo["lock_sha256"])
    verify(WEIGHT_ENERGY, geo["weight_energy_sha256"])
    if CALIBRATION.exists():
        verify(GEOMETRY, read_json(CALIBRATION)["geometry_sha256"])
        return
    code, donor = sources(plan)
    model = AutoModelForCausalLM.from_pretrained(
        code.path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
        local_files_only=True,
    ).eval()
    state = dict(model.named_parameters())
    if state.keys() != set(code.keys):
        raise ValueError("model loader and on-disk parameter keys differ")
    blocks = {k: layer for layer, _, keys in groups(code) for k in keys}
    layouts = {plan["anchor"]: set()}
    for band, matched in geo["pairs"].items():
        for arrangement in ("contiguous", "spread"):
            layers = set(matched[arrangement])
            layouts[band + "/" + arrangement] = {key for key, layer in blocks.items() if layer in layers}
    layouts[plan["donor"]] = set(state)
    token_budget = lock["input_tokens_per_model"] * len(layouts)
    if token_budget > lock["input_tokens_total"]:
        raise ValueError("the admitted layouts exceed the frozen token ceiling")
    reservation = ROOT / "calibration.reserved.json"
    with reservation.open("x", encoding="utf-8"):
        pass
    write_json(reservation, {"geometry_sha256": sha(GEOMETRY), "reserved_tokens": token_budget})
    records, count, loaded = {}, 0, set()
    with torch.inference_mode(), olmo_layer_rope(model):
        for name, restored in layouts.items():
            for key in sorted(loaded ^ restored):
                source = donor if key in restored else code
                state[key].copy_(source.tensor(key, "cpu"))
            loaded = restored
            rows = []
            for row in lock["rows"]:
                ids = torch.tensor([row["input_ids"]], device=device)
                targets = torch.tensor(row["target_ids"], device=device)
                logits = model(ids, use_cache=False, logits_to_keep=len(targets)).logits[0]
                losses = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")
                count += ids.numel()
                rows.append(
                    {
                        "id": row["id"],
                        "domain": row["domain"],
                        "partition": row["partition"],
                        "input_tokens": ids.numel(),
                        "scored_target_tokens": len(targets),
                        "loss_nats_per_token": float(losses.mean()),
                    }
                )
            records[name] = {"summary": summarize(rows), "examples": rows}
            print(name, records[name]["summary"], flush=True)
    if count != token_budget:
        raise ValueError("actual token cost differs from the frozen budget")
    summaries = {name: result["summary"] for name, result in records.items()}
    selected, allowed, fallback = pick_pair(plan, summaries, list(geo["pairs"]))
    write_json(
        CALIBRATION,
        {
            "geometry_sha256": sha(GEOMETRY),
            "actual_input_tokens": count,
            "actual_forward_calls": sum(len(row["examples"]) for row in records.values()),
            "selected_band": selected,
            "guarded_bands": allowed,
            "fallback": fallback,
            "results": records,
        },
    )
    print("selected", selected, flush=True)


def export(plan):
    from safetensors import safe_open

    verify_lock(plan)
    calibration = read_json(CALIBRATION)
    verify(GEOMETRY, calibration["geometry_sha256"])
    matched = read_json(GEOMETRY)["pairs"][calibration["selected_band"]]
    code, donor = sources(plan)
    provenance = {"code": code.provenance(), "if": donor.provenance()}
    for name, arrangement in zip(plan["candidates"], ("contiguous", "spread"), strict=True):
        folder = ARTIFACTS / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "fusion.json").exists():
            verify(CALIBRATION, read_json(folder / "fusion.json")["calibration_sha256"])
            continue
        layers = set(matched[arrangement])
        selected = {key for layer, _, keys in groups(code) if layer in layers for key in keys}
        record = {
            "method": name,
            "sources": provenance,
            "selection_rule_sha256": sha(PLAN),
            "calibration_sha256": sha(CALIBRATION),
            "sample_tokens": calibration["actual_input_tokens"],
            "copied_layers_zero_based": sorted(layers),
            "copied_bf16_tensors": sorted(selected),
            "actual_bf16_squared_displacement": matched[arrangement + "_bf16_squared_displacement"],
            "shards": {},
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        }
        for shard in sorted(set(code.mapping.values())):
            with safe_open(code.path / shard, framework="pt", device="cpu") as store:
                keys = store.keys()
                weights = {
                    key: donor.tensor(key, "cpu") if key in selected else store.get_tensor(key)
                    for key in keys
                }
                _serialize(folder, shard, weights, record)
        finalize(name, code, folder, {"results": str(REPORTS)}, record)
        print("sealed", name, record["total_parameters"], flush=True)


def run(plan, name, device):
    verify_lock(plan)
    if name not in plan["candidates"]:
        raise ValueError(f"unregistered graft: {name}")
    artifact = ARTIFACTS / name
    manifest = read_json(artifact / "fusion.json")
    verify(PLAN, manifest["selection_rule_sha256"])
    verify(CALIBRATION, manifest["calibration_sha256"])
    link = ROOT / "artifacts/f" / name
    if not link.is_symlink():
        link.symlink_to(artifact, target_is_directory=True)
    if link.resolve() != artifact:
        raise ValueError(f"unexpected graft artifact: {link}")
    runner = pinned_runner()
    cfg = read_json(DIRECT_CONFIG)
    rows, split = runner.dataset_split(cfg["dataset"])
    with decoder_layer_rope():
        with chdir(ROOT):
            generate_code(name, "diag", device, 24)
        runner.run(name, device, rows, split, cfg, DIRECT_CONFIG, ROOT / "ifeval", artifact=artifact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "geometry", "calibrate", "export", "run"))
    parser.add_argument("model", nargs="?")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    plan = read_json(PLAN)
    if args.action == "run":
        run(plan, args.model, args.device)
    elif args.action == "geometry":
        geometry(plan, args.device)
    elif args.action == "calibrate":
        calibrate(plan, args.device)
    elif args.action == "export":
        export(plan)
    else:
        freeze(plan)


if __name__ == "__main__":
    main()
