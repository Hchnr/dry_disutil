"""Restore Q/K planes and pay for them with FFN channels at exactly the old budget."""

import argparse
import gc
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from compression_nll import load_checkpoint
from olmo2_ffn_diagonal_propagation import measure_masks
from query_layered_frontier import write_student
from query_plane_frontier import output_factors
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from scripts import repair_fused_qk_energy as energy
from scripts import repair_fused_qk_logits as benchmark
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

NAME = "math_delta_path_qk_ffn_budget"
REPORT = REPORTS / NAME
WORK = Path("results/ifeval_fusion") / NAME
LOCK = REPORT / "protocol.json"
ART = energy.previous.prior.ARTIFACTS / NAME
MASK_METADATA = Path("artifacts/query_compact_frontier/plane_moment_qk_only_5_r9/mapping.json")
VARIANTS = {"ffn128": 128, "ffn256": 256}
STAGES = ("reserve", "original")
ROLES = ("dense", "qk", *VARIANTS)


def freeze():
    original = energy.freeze()
    reserve = benchmark.freeze()
    paths = (Path(__file__), MASK_METADATA, energy.LOCK, energy.previous.FOLDER / "deployment.json",
             energy.cohort.MODELS["anchor"], benchmark.LOCK, benchmark.REPORT / "reserve_scores.json",
             Path("scripts/olmo2_ffn_diagonal_propagation.py"),
             Path("scripts/query_plane_frontier.py"), Path("scripts/query_layered_frontier.py"),
             Path("src/drydistill/query_compact.py"), Path(energy.engine.__file__))
    fixed = {"sources": {str(path): sha(path) for path in paths}, "ffn_channels_removed_per_layer": VARIANTS,
             "parameters": energy.previous.COUNT, "original_parameters": energy.previous.ORIGINAL,
             "cohorts": {"reserve": reserve["reserve"], "original": original["cohorts"]["original"]},
             "generation": original["settings"],
             "geometry": "Restore the highest estimated squared logit loss per originally absent row, "
                         "reciprocally restoring all removed Q/K coordinates of that rotary plane together. "
                         "Use the dense fusion's gains, row norms and normalized per-head V/O squared response.",
             "ffn_ranking": {"marginal_order": 24, "attention_self_mass": 0.25, "attention_neighbors": 8,
                             "profile": {"embedding_chunk": 8192}},
             "scope": "Two frozen allocations, no calibration, no forward/backward. Reuse the previously "
                      "reported paired diagnoses to isolate the change in the pruned structure. Report each arm."}
    return energy.previous.seal(LOCK, fixed)


def restoration_order(priority, removed, restore):
    costs = removed.sum(dim=(1, 3))
    weighted = priority / costs.clamp_min(1)
    candidates = weighted.flatten().argsort(descending=True, stable=True).tolist()
    counts = costs.flatten().tolist()
    per_projection = removed.sum(dim=3).permute(0, 2, 3, 1).reshape(-1, 2).tolist()
    base_capacity = (removed.sum(dim=(2, 3, 4)) - 10).tolist()
    layer_size = costs.shape[-2] * costs.shape[-1]
    chosen = torch.zeros(costs.numel(), dtype=torch.bool)
    balance = restore
    for i in candidates:
        n = counts[i]
        layer = i // layer_size
        q, k = per_projection[i]
        if 0 < n <= balance and q <= base_capacity[layer][0] and k <= base_capacity[layer][1]:
            chosen[i] = True
            balance -= n
            base_capacity[layer][0] -= q
            base_capacity[layer][1] -= k
            if balance == 0:
                break
    if balance:
        # The highest-ranked feasible single-plane exchange preserves exact budget.
        selections = {n: [] for n in range(1, 5)}
        for i in candidates:
            if counts[i] and not chosen[i]:
                selections[counts[i]].append(i)
        for i in reversed(candidates):
            offsets = selections.get(counts[i] + balance, [])
            if not chosen[i]:
                continue
            for j in offsets:
                layer = j // layer_size
                q, k = base_capacity[layer]
                if layer == i // layer_size:
                    q += per_projection[i][0]
                    k += per_projection[i][1]
                if per_projection[j][0] <= q and per_projection[j][1] <= k:
                    chosen[i], chosen[j] = False, True
                    balance = 0
                    break
            if not balance:
                break
    if balance or int(costs.flatten()[chosen].sum()) != restore:
        raise ValueError("Cannot exactly reassign the desired budget using complete rotary planes")
    return chosen.reshape_as(costs)


@torch.inference_mode()
def attention_geometry(model, plans, device):
    heads = model.config.num_attention_heads
    head_width = model.config.hidden_size // heads
    config = read_json(energy.SOURCE / "config.json")
    if heads != model.config.num_key_value_heads or head_width % 2:
        raise ValueError("Expected the frozen MHA geometry")
    raw = torch.empty((len(model.model.layers), 2, heads * head_width), dtype=torch.float64)
    direct = raw.clone()
    removed = torch.ones(raw.shape, dtype=torch.bool)
    body = {n: p for n, p in model.named_parameters()}
    for key, (layer, kind, plan) in plans.items():
        j = list(PROJECTION_CONFIGS).index(kind)
        norm_key = key.replace(f"{kind}_proj", f"{kind}_norm")
        energy_row = body[key].float().square().sum(dim=1).cpu().double()
        raw[layer, j] = energy_row
        direct[layer, j] = energy_row * body[norm_key].float().cpu().double().square()
        removed[layer, j, plan["keep"]] = False
    factors = output_factors(body, len(model.model.layers), heads, head_width, device)
    shape = (len(model.model.layers), 2, heads, 2, head_width // 2)
    removed = removed.reshape(shape)
    weight = direct.reshape(shape) / raw.sum(dim=2)[:, :, None, None, None]
    all_energy = weight.sum(dim=3).prod(dim=1)
    kept_energy = weight.masked_fill(removed, 0).sum(dim=3).prod(dim=1)
    priority = (0.5 * (all_energy - kept_energy) * factors[:, :, None]).clamp_min(0)
    if not torch.isfinite(priority).all() or int(removed.sum()) - 64 * 9 != 89_294:
        raise ValueError("Unexpected original Q/K budget or proxy")
    return removed, priority, config


def narrow(state, config, removed, masks, original_mask, plans, master_config, old, seed):
    stats = {"qk": [], "ffn": []}
    for key, (layer, kind, _) in plans.items():
        j = list(PROJECTION_CONFIGS).index(kind)
        mask = removed[layer, j].reshape(-1)
        old_mask = original_mask[layer, j].reshape(-1)
        norm = key.replace(f"{kind}_proj", f"{kind}_norm")
        item = config[PROJECTION_CONFIGS[kind]][layer]
        if not torch.equal(mask, old_mask):
            state[key], state[norm], keep = query_weights(state[key], state[norm], mask, 9, seed + layer, True)
            item["keep"] = keep.tolist()
        else:
            state[key], state[norm] = old.get_tensor(key), old.get_tensor(norm)
        stats["qk"].append({"key": key, "old_keep": len(master_config[PROJECTION_CONFIGS[kind]][layer]["keep"]),
                            "new_keep": len(item["keep"]), "restored_rows": int((old_mask & ~mask).sum())})
    for layer, cut in enumerate(masks):
        keep = torch.ones(master_config["intermediate_size"], dtype=torch.bool)
        keep[cut] = False
        for name in ("gate", "up", "down"):
            key = f"model.layers.{layer}.mlp.{name}_proj.weight"
            state[key] = (state[key][:, keep] if name == "down" else state[key][keep]).contiguous()
        stats["ffn"].append({"layer": layer, "removed": cut})
    return stats


@torch.inference_mode()
def export(device):
    plan = freeze()
    energy.validate_base()
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    model = energy.cohort.checkpoint("anchor", energy.cohort.freeze())
    inventory = energy.projection_inventory()
    original_mask, priority, original_config = attention_geometry(model, inventory, device)
    masks, _, timing = measure_masks(
        model, plan["ffn_ranking"] | {"removed_per_layer": max(VARIANTS.values())}, device, diagonal=True,
    )
    del model
    torch.cuda.empty_cache()
    gc.collect()
    dense = read_weights(energy.DENSE)
    seed = read_json(MASK_METADATA)["seed"]
    torch.set_float32_matmul_precision("highest")
    for role, width in VARIANTS.items():
        target = ART / role
        receipt = REPORT / f"{role}.json"
        if receipt.exists():
            verify(LOCK, read_json(receipt)["protocol_sha256"])
            verify(target / "model.safetensors", read_json(receipt)["weight_sha256"])
            continue
        restored = len(masks) * 3 * width
        selected = restoration_order(priority, original_mask, restored)
        final_mask = original_mask & ~selected[:, None, :, None, :]
        config = read_json(energy.SOURCE / "config.json")
        config["intermediate_size"] -= width
        state = dense.copy()
        with safe_open(energy.SOURCE / "model.safetensors", framework="pt", device="cpu") as old:
            stats = narrow(state, config, final_mask, [row[:width] for row in masks], original_mask,
                           inventory, original_config, old, seed)
        count = sum(v.numel() for v in state.values())
        if count != energy.previous.COUNT or sum(x["restored_rows"] for x in stats["qk"]) != restored:
            raise ValueError("Budget transfer changed total parameters or retained the wrong rows")
        digest = write_student(state, config, energy.SOURCE, target)
        copyfile(energy.SOURCE / "chat_template.jinja", target / "chat_template.jinja")
        with safe_open(target / "model.safetensors", framework="pt", device="cpu") as built:
            if any(not torch.equal(tensor.view(torch.int16), built.get_tensor(k).view(torch.int16))
                   for k, tensor in state.items()):
                raise ValueError("Stored BF16 rows failed the exact reload check")
        out = {
            "protocol_sha256": sha(LOCK), "path": str(target), "parameters": count,
            "weight_sha256": digest, "config_sha256": sha(target / "config.json"),
            "valid_tensor_count": len(state), "calibration_tokens": 0, "forward_calls": 0, "backward_calls": 0,
            "ffn_ranking_timing": timing, "ffn_width": config["intermediate_size"], "restored_qk": restored,
            "restored_planes": int(selected.sum()), "estimated_restored_energy": float(priority[selected].sum()),
        } | stats
        write_json(receipt, out)
        write_json(target / "mapping.json", out)
        print("ready", role, count, restored, sha(receipt), flush=True)


def previous_rows(stage, role):
    if stage == "reserve":
        role = {"dense": "dense", "qk": "original"}[role]
        data = read_json(benchmark.WORK / f"{role}.json")
        verify(benchmark.LOCK, data["protocol_sha256"])
        verify(benchmark.receipt(role), data["checkpoint_sha256"])
        return data["rows"]
    role = {"dense": "dense", "qk": "original"}[role]
    return energy.read_run("original", role)


@torch.inference_mode()
def run(stage, role, device):
    plan = freeze()
    out = WORK / f"{stage}_{role}.json"
    record = REPORT / f"{role}.json"
    model = read_json(record)
    verify(LOCK, model["protocol_sha256"])
    if out.exists():
        raw = read_json(out)
        verify(LOCK, raw["protocol_sha256"])
        verify(record, raw["checkpoint_sha256"])
        return
    path = ART / role
    verify(path / "model.safetensors", model["weight_sha256"])
    verify(path / "config.json", model["config_sha256"])
    torch.cuda.set_device(device)
    torch.manual_seed(plan["generation"]["seed"])
    native = load_checkpoint(path, device)
    if sum(p.numel() for p in native.parameters()) != plan["parameters"]:
        raise ValueError("Rebalanced model failed to load the promised physical budget")
    tok = Tokenizer.from_file(plan["generation"]["tokenizer"])
    rows, preflight = energy.engine.generate(native, plan["cohorts"][stage], tok, plan["generation"])
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(out, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(record),
                      "preflight": preflight, "rows": rows})
    print(stage, role, len(rows), sha(out), flush=True)


def scores(stage):
    fixed = freeze()
    rows = []
    for role in ROLES:
        if role in VARIANTS:
            data = read_json(WORK / f"{stage}_{role}.json")
            verify(LOCK, data["protocol_sha256"])
            verify(REPORT / f"{role}.json", data["checkpoint_sha256"])
            raw = data["rows"]
        else:
            raw = previous_rows(stage, role)
        indexed = {r["id"]: r for r in raw}
        if len(indexed) != len(raw):
            raise ValueError("Duplicate prediction IDs")
        rows.append(indexed)
    m = sorted(b["row"]["id"] for b in fixed["cohorts"][stage] if b["row"]["task"] == "gsm_diag")
    c = sorted(b["row"]["id"] for b in fixed["cohorts"][stage] if b["row"]["task"] == "mbpp_diag")
    if any(set(x) != set(m + c) for x in rows):
        raise ValueError("Prediction roles are not paired")
    math = np.array([[r[i]["correct"] for i in m] for r in rows], dtype=float)
    complete = np.array([[r[i]["correct"] and r[i]["finish"] != "length" for i in m] for r in rows], dtype=float)
    code = np.array([[r[i]["correct"] for i in c] for r in rows], dtype=float)
    intervals = {}
    for name, metric in (("raw", math), ("complete", complete)):
        means, samples = bootstrap({"math": metric, "code": code}, 10_000, 20261219)
        intervals[name] = {
            role: {ref: {k: paired(x[i] - x[j], samples[k][i] - samples[k][j]) for k, x in means.items()}
                   for j, ref in enumerate(ROLES[:2])}
            for i, role in enumerate(ROLES) if role in VARIANTS
        }
    result = {"protocol_sha256": sha(LOCK), "task_counts": [len(m), len(c)], "intervals": intervals,
              "counts": {n: dict(zip(ROLES, map(int, v.sum(1)), strict=True))
                         for n, v in (("raw", math), ("complete", complete), ("code", code))},
              "passed_code": {r: [i for i in c if rows[j][i]["correct"]] for j, r in enumerate(ROLES)}}
    write_json(REPORT / f"{stage}_scores.json", result)
    print(stage, result["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "export", "score", *STAGES))
    parser.add_argument("role", nargs="?")
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "export":
        export(args.device)
    elif args.action == "score":
        if args.role not in STAGES:
            parser.error("Score requires an evaluation stage")
        scores(args.role)
    elif args.role not in VARIANTS:
        parser.error("Generation requires a rebalanced model role")
    else:
        run(args.action, args.role, args.device)
