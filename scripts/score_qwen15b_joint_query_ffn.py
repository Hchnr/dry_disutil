"""Allocate an identical physical Qwen budget between query planes and FFN channels."""

import argparse
import gc
import shutil
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
import score_qwen15b_q_plane_allocation as allocated
import score_qwen15b_q_plane_fold as fold
import score_qwen15b_q_planes as q_planes
import score_qwen15b_rank128_ffn_calibrated as calibrated
import score_qwen15b_rank128_ffn_capacity as capacity
import score_qwen15b_rank128_ffn_layer_replay as replay
import score_qwen15b_rank96_weight_parent as screen
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, FILES, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_query_planes import BiasFilledQuery

REPORT = q_planes.REPORT.with_name("qwen15b_rank128_joint_query_ffn")
OUT = REPORT / "fresh_capacity_screen"
WORK = q_planes.WORK.with_name("qwen15b_rank128_joint_query_ffn")
ARM = "rank128_weight_parent_joint_query_ffn"
ANCHOR, DEVICE = q_planes.ANCHOR, q_planes.DEVICE
LAYERS, HIDDEN, HEADS = q_planes.LAYERS, q_planes.HIDDEN, q_planes.HEADS
HALF = q_planes.DIMENSION // 2
GROUPS, MIN_FFN, MAX_FFN, PREFIX = 84, 12, 48, 96


def freeze():
    anchor, training, docs, counts = calibrated.inputs()
    q_plan = read(q_planes.REPORT / "plan.json")
    fixed = read(q_planes.REPORT / "construction.json")
    if docs != q_plan["training_only_sources"] or counts != q_plan["unique_training_body_tokens"]:
        raise ValueError("This single candidate must keep the original seven domains and training partition")
    refs = (Path(__file__), Path(allocated.__file__), Path(q_planes.__file__), Path(calibrated.__file__),
            Path("src/drydistill/qwen_query_planes.py"), ANCHOR / "construction.json",
            q_planes.REPORT / "construction.json", allocated.REPORT / "plan.json",
            allocated.REPORT / "static_rank_transfer.json", RECEIPT)
    return {"anchor": anchor, "teacher": q_plan["teacher"], "parameters": fixed["parameters"],
            "teacher_parameters": q_plan["teacher_parameters"], "additional_parameters_removed": q_planes.DELTA,
            "uniform_query_same_budget": fixed, "training_docs": docs, "unique_training_tokens": counts,
            "source_sha256": {str(p): sha256(p) for p in refs},
            "frozen_groups": {"units": GROUPS, "query_planes_per_group": 3, "ffn_channels_per_group": 2,
                              "complete_BF16_parameters_saved_per_group": 9216, "base_one_query_plane_per_layer": True,
                              "min_ffn_groups": MIN_FFN, "max_ffn_groups": MAX_FFN,
                              "at_most_per_layer": {"query_groups": 5, "ffn_groups": 4}},
            "rule": "Retain earlier fit-only per-plane order from full causal Fisher and native O response, with at most "
                    "two Q removals per head. Order FFN by the worst-domain real BF16 SwiGLU squared activation times "
                    "down-column squared norm, divided by the actual block residual squared norm, then by the domain "
                    "total. First use one Q plane per layer. Measure every Q or FFN budget prefix by reproducing the "
                    "actual BF16 layer and one unchanged following layer on the first fixed 96-token prefix of the "
                    "first registered fit document per domain. Shared risk is squared perturbation relative to the "
                    "same complete anchor state after this two-layer path. Consecutive prefixes use the worst-domain "
                    "positive marginal with a cumulative running maximum to prevent cancellation rewards. Reserve the 12 "
                    "lowest available FFN groups then greedily compare both equal-cost group types until 84 groups are used.",
            "training_admission": "Replay all distinct registered training probes through both complete native models, "
                                  "with intact qualified rank128 as the hidden reference. The joint/uniform query final "
                                  "residual MSE ratio may not exceed 1.10 as equal-domain mean and 1.25 in any single domain.",
            "evaluation": "New frozen 256 natural records must meet original four criteria, then original 800 strict protocol "
                          "and original utility. No score in a prior validation cohort participates in structure selection."}, training


@torch.inference_mode()
def collect(model, training):
    q_sums, ffn_sums = {}, {}
    pending = {}
    role = None

    def install(i, layer, stack):
        def query(_module, _args, result):
            q_sums.setdefault((i, role), []).append(result[0, :-1].float().sum(0))

        def feedforward(_module, args):
            pending[i] = args[0][0, :-1].float()

        def after(_module, _args, value):
            x = pending.pop(i)
            invariant = value[0, :-1].float().square().sum(1).clamp_min(1e-12)
            ffn_sums.setdefault((i, role), []).append((x.square() / invariant[:, None]).sum(0))

        stack.enter_context(layer.self_attn.q_proj.register_forward_hook(query))
        stack.enter_context(layer.mlp.down_proj.register_forward_pre_hook(feedforward))
        stack.enter_context(layer.register_forward_hook(after))

    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            install(i, layer, stack)
        for role, splits in training.items():
            for row in splits["fit"]:
                model.model(input_ids=torch.tensor(row, device=DEVICE)[None], use_cache=False)
    means, ordered = [], []
    for i, layer in enumerate(model.model.layers):
        counts = {k: sum(len(row) - 1 for row in v["fit"]) for k, v in training.items()}
        means.append(torch.stack([torch.stack(q_sums[i, k]).sum(0) / counts[k] for k in training]).mean(0).bfloat16())
        down = layer.mlp.down_proj.weight.float().square().sum(0)
        scores = torch.stack([torch.stack(ffn_sums[i, k]).sum(0) / counts[k] * down for k in training])
        ordered.append((scores / scores.sum(1, keepdim=True).clamp_min(1e-20)).amax(0).argsort(stable=True)[:8].tolist())
    return means, ordered


def q_order():
    audit = read(allocated.REPORT / "static_rank_transfer.json")
    sequence = []
    for axes, risk in zip(audit["fit_per_layer_shortlist_axes"], audit["fit_combined_shortlist_risk"], strict=True):
        entries = sorted((score, head, axes[head][j]) for head, group in enumerate(risk) for j, score in enumerate(group))
        taken, planes = Counter(), []
        for _, head, axis in entries:
            if taken[head] < 2:
                planes.append(head * HALF + axis)
                taken[head] += 1
            if len(planes) == 16:
                break
        sequence.append(planes)
    return sequence


def compact_ffn(mlp, remove):
    mask = torch.ones(mlp.gate_proj.out_features, device=DEVICE, dtype=torch.bool)
    mask[torch.tensor(remove, device=DEVICE, dtype=torch.long)] = False
    rows = mask.nonzero().flatten()
    modules = []
    for old, axis in ((mlp.gate_proj, 0), (mlp.up_proj, 0), (mlp.down_proj, 1)):
        kept = old.weight.index_select(axis, rows).contiguous()
        new = nn.Linear(kept.shape[1], kept.shape[0], bias=False, device=DEVICE, dtype=torch.bfloat16)
        new.weight.copy_(kept)
        modules.append(new)
    return modules


@contextmanager
def intervention(layer, q, ffn):
    actual = (layer.self_attn.q_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    layer.self_attn.q_proj = q
    if ffn:
        layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj = ffn
    try:
        yield
    finally:
        layer.self_attn.q_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj = actual


@torch.inference_mode()
def local_paths(model, training, means, ordered_q, ordered_ffn):
    original, domain = {}, None

    def hook(i):
        def capture(_module, args, kwargs, output):
            original[domain][i] = (args[0], kwargs, output)
        return capture

    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            stack.enter_context(layer.register_forward_hook(hook(i), with_kwargs=True))
        for domain, data in training.items():
            original[domain] = {}
            model.model(input_ids=torch.tensor(data["fit"][0][:PREFIX], device=DEVICE)[None], use_cache=False)
    local = []
    for i, layer in enumerate(model.model.layers):
        follow = min(i + 1, LAYERS - 1)
        options = {"Q": [], "FFN": []}
        original_query = layer.self_attn.q_proj
        minimum = q_planes.physical_query(original_query, means[i], sorted(ordered_q[i][:1]))
        for role, max_group in (("Q", 5), ("FFN", 4)):
            for groups in range(max_group + 1):
                if role == "Q":
                    query = q_planes.physical_query(original_query, means[i], sorted(ordered_q[i][:1 + 3 * groups]))
                    ffn = None
                else:
                    query = minimum
                    ffn = compact_ffn(layer.mlp, ordered_ffn[i][:2 * groups]) if groups else None
                risks = {}
                with intervention(layer, query, ffn):
                    for domain, records in original.items():
                        x, args, _ = records[i]
                        predicted = layer(x, **args)
                        if follow != i:
                            predicted = model.model.layers[follow](predicted, **records[follow][1])
                        ref = records[follow][2].float()
                        risks[domain] = float(((predicted.float() - ref).square().sum(-1) /
                                               ref.square().sum(-1).clamp_min(1e-12)).mean())
                options[role].append(risks)
        local.append(options)
        print("Exact BF16 same-cost layer residual paths", i + 1, flush=True)
    return local


def allocate(local):
    options, chosen = [], [{"Q": 0, "FFN": 0} for _ in local]
    for layer in local:
        risks = {}
        for role, values in layer.items():
            for j in range(1, len(values)):
                marginal = max(max(values[j][d] - max(v[d] for v in values[:j]), 0.0) for d in values[j])
                risks[role, j] = max(marginal, risks.get((role, j - 1), 0.))
        options.append(risks)
    ffn_groups = 0
    for count in range(GROUPS):
        roles = ("FFN",) if count < MIN_FFN else (("Q",) if ffn_groups == MAX_FFN else ("Q", "FFN"))
        available = [(choices[role, current[role] + 1], i, role) for i, (choices, current) in
                     enumerate(zip(options, chosen, strict=True)) for role in roles if (role, current[role] + 1) in choices]
        _, layer, role = min(available)
        chosen[layer][role] += 1
        ffn_groups += role == "FFN"
    return chosen


@torch.inference_mode()
def export(plan, training):
    anchor = plan["anchor"]
    start = Path(anchor["path"])
    uniform = Path(plan["uniform_query_same_budget"]["path"])
    check_files(start, anchor["files"])
    check_files(uniform, plan["uniform_query_same_budget"]["files"])
    model = prepared_student(anchor, DEVICE)
    ordered_q = q_order()
    means, ordered_ffn = collect(model, training)
    local = local_paths(model, training, means, ordered_q, ordered_ffn)
    budget = allocate(local)
    q_masks = [sorted(ordered_q[i][:1 + 3 * v["Q"]]) for i, v in enumerate(budget)]
    ffn_masks = [sorted(ordered_ffn[i][:2 * v["FFN"]]) for i, v in enumerate(budget)]
    nq, nf = sum(map(len, q_masks)), sum(map(len, ffn_masks))
    if 2 * HIDDEN * nq + 3 * HIDDEN * nf != q_planes.DELTA:
        raise ValueError("Mixed budget changed the original exact removed parameters")
    sequence = {(domain, j): ids for domain, groups in training.items() for j, ids in enumerate(groups["probe"])}

    def model_outputs():
        return {key: model.model(input_ids=torch.tensor(ids, device=DEVICE)[None], use_cache=False).last_hidden_state
                for key, ids in sequence.items()}

    reference = model_outputs()
    original_q = [layer.self_attn.q_proj for layer in model.model.layers]
    uniform_plan = read(uniform / "config.json")["drydistill_qwen_query_planes"]
    uniform_state = load_file(uniform / "model.safetensors")
    for i, layer in enumerate(model.model.layers):
        projection = BiasFilledQuery(HIDDEN, HEADS, q_planes.DIMENSION, uniform_plan[i], device=DEVICE, dtype=torch.bfloat16)
        key = f"model.layers.{i}.self_attn.q_proj."
        projection.weight.copy_(uniform_state[key + "weight"])
        projection.bias.copy_(uniform_state[key + "bias"])
        layer.self_attn.q_proj = projection
    baseline = model_outputs()
    del uniform_state
    for i, layer in enumerate(model.model.layers):
        layer.self_attn.q_proj = q_planes.physical_query(original_q[i], means[i], q_masks[i])
        if ffn_masks[i]:
            layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj = compact_ffn(layer.mlp, ffn_masks[i])
    candidate = model_outputs()
    risks = {}
    for domain in training:
        keys = [key for key in sequence if key[0] == domain]
        before, after = (sum(float((record[key].float() - reference[key].float()).square().sum()) for key in keys)
                         for record in (baseline, candidate))
        energy = sum(float(reference[key].float().square().sum()) for key in keys)
        risks[domain] = {"joint_relative_final_state_rms_pct": 100 * (after / energy) ** .5,
                         "pure_query_relative_final_state_rms_pct": 100 * (before / energy) ** .5,
                         "joint_vs_pure_Q_final_state_mse_ratio": after / max(before, 1e-20)}
    ratios = [x["joint_vs_pure_Q_final_state_mse_ratio"] for x in risks.values()]
    admitted = sum(ratios) / len(ratios) <= 1.10 and max(ratios) <= 1.25
    save(REPORT / "static_rank_transfer.json", {"native_training_admitted": admitted, "local_native_fit_probes": local,
         "held_training_native_cumulative": risks, "fixed_mixed_group_allocation": budget,
         "dropped_query_plane_ids_by_layer": q_masks, "dropped_ffn_physical_ids_by_layer": ffn_masks,
         "frozen_per_layer_query_plane_counts": list(map(len, q_masks)), "Q_planes_removed": nq, "FFN_channels_removed": nf})
    print("Fixed hybrid allocation Q/FFN", nq, nf, "native training admitted", admitted, risks, flush=True)
    if not admitted:
        raise ValueError("The fixed independent cumulative training probe rejects the single mixed entity")
    state = load_file(start / "model.safetensors")
    widths = []
    for i, layer in enumerate(model.model.layers):
        widths.append(layer.mlp.gate_proj.out_features)
        key = f"model.layers.{i}."
        q = layer.self_attn.q_proj
        state[key + "self_attn.q_proj.weight"] = q.weight.cpu().contiguous()
        state[key + "self_attn.q_proj.bias"] = q.bias.cpu().contiguous()
        if ffn_masks[i]:
            for name in ("gate_proj", "up_proj", "down_proj"):
                state[key + "mlp." + name + ".weight"] = getattr(layer.mlp, name).weight.cpu().contiguous()
    del model
    gc.collect()
    count = sum(w.numel() for w in state.values()) + sum(w.numel() for w in load_file(start / "vocabulary.safetensors").values())
    if count != plan["parameters"]:
        raise ValueError("Incorrect physically mixed parameter ledger")
    path = WORK / ARM
    path.mkdir(parents=True, exist_ok=True)
    for asset in (*ASSETS, "vocabulary.safetensors"):
        shutil.copyfile(start / asset, path / asset)
    config, mapping = read(start / "config.json"), read(start / "mapping.json")
    save(path / "config.json", {**config, "drydistill_qwen_query_planes": q_masks, "intermediate_sizes": widths})
    save(path / "mapping.json", {**mapping, "parameters": count})
    temporary = path / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path / "model.safetensors")
    files = {name: sha256(path / name) for name in (*FILES, "vocabulary.safetensors")}
    if any(files[name] != anchor["files"][name] for name in ("tokenizer.json", "vocabulary.safetensors")):
        raise ValueError("The fixed tied rank128 vocabulary changed")
    save(REPORT / "construction.json", {**anchor, "path": str(path), "parameters": count, "files": files,
         "original_staged_runtime_sha256": read(RECEIPT)["state_sha256"], "plan_sha256": sha256(REPORT / "plan.json")})
    print("One physical hybrid checkpoint with exact count", count, flush=True)


def native(device):
    with patch.object(allocated, "REPORT", REPORT):
        return allocated.native(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "freeze", "run"))
    action = parser.parse_args().action
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if action == "export":
        plan, training = freeze()
        lock = REPORT / "plan.json"
        if lock.exists() and read(lock) != plan:
            raise ValueError("Changing the training-locked hybrid candidate is prohibited")
        if not lock.exists():
            save(lock, plan)
        if (REPORT / "construction.json").exists():
            raise ValueError("The only mixed artifact has already been completed")
        export(plan, training)
    else:
        with patch.object(capacity, "REPORT", REPORT):
            capacity.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-query-ffn-9216-budget-v1",
                            HISTORY=[*screen.HISTORY, capacity.OLD_CAPACITY, capacity.OUT / "protocol.json",
                                     calibrated.OUT / "protocol.json", replay.OUT / "protocol.json",
                                     q_planes.OUT / "protocol.json", fold.OUT / "protocol.json",
                                     allocated.OUT / "protocol.json"]):
            screen.prepare() if action == "freeze" else screen.run()
