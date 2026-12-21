"""Allocate a fixed physical Qwen query budget by training-only Fisher and O response."""

import argparse
import gc
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen2.modeling_qwen2 import repeat_kv

from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE, prepared_student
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
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput
from drydistill.qwen_query_planes import BiasFilledQuery, load_qwen_query_planes
from drydistill.qwen_vocab_subspace import SubspaceInput, restore_subspace_vocabulary

REPORT = q_planes.REPORT.with_name("qwen15b_rank128_query_plane_allocation")
OUT = REPORT / "fresh_capacity_screen"
WORK = q_planes.WORK.with_name("qwen15b_rank128_query_plane_allocation")
ARM = "rank128_weight_parent_query280_layer_allocated"
ANCHOR, DEVICE = q_planes.ANCHOR, q_planes.DEVICE
HEADS, KV_HEADS, D, HIDDEN, LAYERS = (q_planes.HEADS, q_planes.KV_HEADS, q_planes.DIMENSION,
                                    q_planes.HIDDEN, q_planes.LAYERS)
HALF = D // 2
SHORT, TOTAL, LOWER, UPPER, HEAD_CAP = 8, 280, 4, 16, 2


def plan():
    anchor, training, docs, counts = calibrated.inputs()
    earlier = read(q_planes.REPORT / "plan.json")
    fixed = read(q_planes.REPORT / "construction.json")
    if docs != earlier["training_only_sources"] or counts != earlier["unique_training_body_tokens"] or anchor != earlier["anchor"]:
        raise ValueError("No change to the original seven-domain fit/probe windows is permitted")
    refs = (Path(__file__), Path(q_planes.__file__), Path(calibrated.__file__), Path(screen.__file__),
            Path("src/drydistill/qwen_query_planes.py"), ANCHOR / "construction.json", RECEIPT,
            q_planes.REPORT / "construction.json", q_planes.REPORT / "plan.json")
    return {"anchor": anchor, "teacher": earlier["teacher"], "teacher_parameters": earlier["teacher_parameters"],
            "parameters": anchor["parameters"] - 2 * HIDDEN * TOTAL, "additional_parameters_removed": 2 * HIDDEN * TOTAL,
            "training_only_registered_documents": docs, "fit_probe_unique_training_body_tokens": counts,
            "fixed_same_budget_uniform_causal_control": fixed, "shortlist_per_head": SHORT,
            "query_plane_budget": TOTAL, "minimum_per_layer": LOWER, "maximum_per_layer": UPPER, "maximum_per_head": HEAD_CAP,
            "fixed_construction": "Freeze the same pre-RoPE constant replacement in each plane as the earlier training-only "
                                  "method. Pre-screen the eight smallest worst-domain Fisher-risk planes within each head. "
                                  "For each screened plane calculate exact softmax Jacobian times its centered logit "
                                  "perturbation using actual causal fit probabilities and BF16 native K, V and RoPE. "
                                  "Compute the first-order squared response in the original head-specific O Gram metric, "
                                  "then normalize each position by its actual intact decoder block output squared norm. "
                                  "Normalize O response and Fisher scores by their respective shared mean over all "
                                  "layers/eligible head-planes per domain, combine 3:1 and take the worst domain. Freeze each "
                                  "layer's first four lowest risks, then fill remaining slots globally by ascending risk "
                                  "subject to the caps. Stable layer and physical plane ties. Only query weights and "
                                  "the removed-coordinate bias constants change.",
            "native_held_training_gate": "Actual BF16 output probe at the original O projection must have each domain's "
                                         "total relative RMS ≤5% and maximum single layer-domain ≤25%. In full native body "
                                         "replay compare final residual squared error against original qualification anchor. "
                                         "The equal-domain allocated/uniform ratio must be ≤1.05, and every domain ≤1.20. "
                                         "Frozen candidate is discarded if this independent training sanity filter fails.",
            "source_sha256": {str(p): sha256(p) for p in refs}}, training


@torch.inference_mode()
def capture(model, sequences):
    records, final, pending = [{} for _ in range(LAYERS)], {}, [{} for _ in range(LAYERS)]
    active = None

    def register(i, layer, stack):
        def record_projection(name):
            def save_projection(_module, _args, output):
                pending[i][name] = output[0].detach()
            return save_projection

        def attention(m, args, kwargs, result):
            if args or kwargs.get("past_key_values") is not None or kwargs["attention_mask"] is not None or m.sliding_window is not None:
                raise ValueError("Expected original native causal no-cache Qwen GQA")
            pending[i]["rope"] = kwargs["position_embeddings"]
            if active[1] == "probe":
                pending[i].update({"native_kwargs": kwargs, "native_output": result[0].detach()})

        def decoder(_module, _args, result):
            if result.dtype != torch.bfloat16 or result.shape[-1] != HIDDEN:
                raise ValueError("Expected actual BF16 anchor residuals")
            if active[1] == "fit":
                pending[i]["block_norm_sq"] = result[0].float().square().sum(-1)
            records[i][active] = pending[i].copy()
            pending[i].clear()

        attn = layer.self_attn
        for name, proj in (("query", attn.q_proj), ("key", attn.k_proj), ("value", attn.v_proj)):
            stack.enter_context(proj.register_forward_hook(record_projection(name)))
        stack.enter_context(attn.register_forward_hook(attention, with_kwargs=True))
        stack.enter_context(layer.register_forward_hook(decoder))

    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            register(i, layer, stack)
        for active, ids in sequences.items():
            result = model.model(input_ids=torch.tensor(ids, device=DEVICE)[None], use_cache=False).last_hidden_state
            if active[1] == "probe":
                final[active] = result.detach()
    return records, final


def grouped_fisher(records):
    fit = {key: r for key, r in records.items() if key[1] == "fit"}
    domains = sorted({key[0] for key in fit})
    groups = {domain: [row for key, row in fit.items() if key[0] == domain] for domain in domains}
    means = [torch.cat([item["query"][:-1] for item in rows]).float().mean(0) for rows in groups.values()]
    mean = torch.stack(means).mean(0).to(torch.bfloat16)
    totals = []
    for group in groups.values():
        scores, norm = [], []
        for row in group:
            q, k = q_planes.rotate(row["query"], row["key"], row["rope"])
            fixed, _ = q_planes.rotate(mean.expand_as(row["query"]), row["key"], row["rope"])
            variance, denom = q_planes.risk(q, k, fixed)
            scores.append(variance)
            norm.append(denom)
        totals.append(torch.stack(scores).sum(0) / torch.stack(norm).sum().clamp_min(1e-20))
    fisher = torch.stack(totals)
    eligible = fisher.amax(0).argsort(dim=-1, stable=True)[:, :SHORT].sort(dim=-1).values
    return groups, mean, fisher.gather(2, eligible[None].expand(len(domains), -1, -1)), eligible


def response(records, axes, mean, output_weight):
    metric = output_weight.float().reshape(HIDDEN, HEADS, D).permute(1, 0, 2)
    metric = metric.transpose(1, 2) @ metric
    output = []
    for group in records.values():
        total = torch.zeros((HEADS, SHORT), device=DEVICE)
        count = 0
        for row in group:
            q, k = q_planes.rotate(row["query"], row["key"], row["rope"])
            constant, _ = q_planes.rotate(mean.expand_as(row["query"]), row["key"], row["rope"])
            prob, _ = q_planes.causal_probabilities(q_planes.full_logits(q, k))
            delta = (q - constant) * D ** -.5
            samples = len(row["query"])
            index = axes[:, None].expand(-1, samples, -1)
            qa, qb = (z.gather(2, index).transpose(1, 2) for z in delta.split(HALF, dim=-1))
            ka, kb = (z.gather(2, index).transpose(1, 2) for z in k.split(HALF, dim=-1))
            logit = qa[..., None] * ka[..., None, :] + qb[..., None] * kb[..., None, :]
            probability = prob[:, None]
            shift = (logit * probability).sum(-1, keepdim=True)
            jacobian = probability * (logit - shift)
            value = row["value"].reshape(1, samples, KV_HEADS, D).transpose(1, 2)
            value = repeat_kv(value, HEADS // KV_HEADS)[0].float()
            vectors = jacobian @ value[:, None]
            projected_square = ((vectors @ metric[:, None]) * vectors).sum(-1).clamp_min(0)
            total += (projected_square / row["block_norm_sq"].clamp_min(1e-12)).sum(-1)
            count += samples
        output.append(total / count)
    return torch.stack(output)


def allocation(fisher, output, axes):
    fisher_scale = fisher.mean(dim=(0, 2, 3)).clamp_min(1e-30)
    output_scale = output.mean(dim=(0, 2, 3)).clamp_min(1e-30)
    scores = (fisher / fisher_scale[None, :, None, None] +
              3 * output / output_scale[None, :, None, None]).amax(dim=1) / 4
    scores_cpu, coordinates = scores.cpu().tolist(), axes.cpu().tolist()
    candidates = [(risk, layer, head, coordinates[layer][head][r])
                  for layer, by_head in enumerate(scores_cpu) for head, by_plane in enumerate(by_head)
                  for r, risk in enumerate(by_plane)]
    candidates.sort()
    anointed = [[] for _ in range(LAYERS)]
    budgets = [Counter() for _ in range(LAYERS)]
    used = set()

    def add(item, limit):
        _, layer, head, axis = item
        plane = head * HALF + axis
        if len(anointed[layer]) >= limit or budgets[layer][head] >= HEAD_CAP or (layer, plane) in used:
            return
        anointed[layer].append(plane)
        used.add((layer, plane))
        budgets[layer][head] += 1

    for candidate in candidates:
        add(candidate, LOWER)
    if len(used) != LAYERS * LOWER:
        raise ValueError("Each real layer requires the frozen guaranteed query budget")
    for candidate in candidates:
        if len(used) == TOTAL:
            break
        add(candidate, UPPER)
    if len(used) != TOTAL:
        raise ValueError("The fixed global budget was unreachable")
    return [sorted(layer) for layer in anointed], scores_cpu, fisher_scale.tolist(), output_scale.tolist()


@torch.inference_mode()
def compare_full_body(model, sequences, anchor_final, baseline, proposed):
    def evaluate(projection):
        for layer, q in zip(model.model.layers, projection, strict=True):
            layer.self_attn.q_proj = q
        totals = {}
        for key, expected in anchor_final.items():
            hidden = model.model(input_ids=torch.tensor(sequences[key], device=DEVICE)[None], use_cache=False).last_hidden_state
            diff = (hidden.float() - expected.float()).square().sum().item()
            scale = expected.float().square().sum().item()
            accumulated = totals.setdefault(key[0], {"squared_error": 0., "anchor_squared": 0., "tokens": 0})
            accumulated["squared_error"] += diff
            accumulated["anchor_squared"] += scale
            accumulated["tokens"] += len(sequences[key])
        return totals

    old, new = evaluate(baseline), evaluate(proposed)
    return {domain: {"uniform_final_residual_rms_pct": 100 * (old[domain]["squared_error"] / old[domain]["anchor_squared"]) ** .5,
                     "allocated_final_residual_rms_pct": 100 * (new[domain]["squared_error"] / new[domain]["anchor_squared"]) ** .5,
                     "allocated_vs_uniform_final_residual_mse_ratio": new[domain]["squared_error"] /
                                                                      max(old[domain]["squared_error"], 1e-30),
                     "independent_registered_positions": new[domain]["tokens"]}
            for domain in old}


@torch.inference_mode()
def export(frozen, training):
    anchor = frozen["anchor"]
    before = Path(anchor["path"])
    baseline = frozen["fixed_same_budget_uniform_causal_control"]
    uniform_path = Path(baseline["path"])
    check_files(before, anchor["files"])
    check_files(uniform_path, baseline["files"])
    body = prepared_student(anchor, DEVICE)
    sequences = {(domain, role, i): ids for domain, groups in training.items() for role, rows in groups.items()
                 for i, ids in enumerate(rows)}
    registered, reference = capture(body, sequences)
    fit_axes, mean_values, fisher, responses = [], [], [], []
    for i, layer in enumerate(body.model.layers):
        group, mean, scores, shortlist = grouped_fisher(registered[i])
        measured = response(group, shortlist, mean, layer.self_attn.o_proj.weight)
        fit_axes.append(shortlist)
        mean_values.append(mean)
        fisher.append(scores)
        responses.append(measured)
        print("Actual GQA Fisher and O-response fit", i + 1, flush=True)
    planes, risk, fisher_scale, output_scale = allocation(torch.stack(fisher), torch.stack(responses), torch.stack(fit_axes))
    uniform_masks = read(uniform_path / "config.json")["drydistill_qwen_query_planes"]
    old_state = load_file(uniform_path / "model.safetensors")
    proposal, baseline_q, audit = [], [], {}
    for i, layer in enumerate(body.model.layers):
        attn = layer.self_attn
        key = f"model.layers.{i}.self_attn.q_proj."
        current = q_planes.physical_query(attn.q_proj, mean_values[i], planes[i])
        fixed = BiasFilledQuery(HIDDEN, HEADS, D, uniform_masks[i], device=DEVICE, dtype=torch.bfloat16)
        fixed.weight.copy_(old_state[key + "weight"])
        fixed.bias.copy_(old_state[key + "bias"])
        proposal.append(current)
        baseline_q.append(fixed)
        probes = q_planes.probe(attn, current, registered[i])
        audit[str(i + 1)] = {"physical_removed_query_plane_ids": planes[i], "held_training_probe": probes,
                             "same_removed_planes_as_uniform": len(set(planes[i]).intersection(uniform_masks[i]))}
        registered[i] = None
        print("Fixed allocated Q planes and BF16 native O probe", i + 1, len(planes[i]),
              round(max(entry["relative_output_rms_pct"] for entry in probes.values()), 5), flush=True)
    del old_state
    full = compare_full_body(body, sequences, reference, baseline_q, proposal)
    del body, baseline_q
    gc.collect()
    per_domain = {}
    for domain in next(iter(audit.values()))["held_training_probe"]:
        values = [entry["held_training_probe"][domain] for entry in audit.values()]
        per_domain[domain] = {
            "relative_output_rms_pct": 100 * (sum(v["squared_error"] for v in values) /
                                              sum(v["target_squared"] for v in values)) ** .5,
            "worst_layer_rms_pct": max(v["relative_output_rms_pct"] for v in values)}
    ratios = [entry["allocated_vs_uniform_final_residual_mse_ratio"] for entry in full.values()]
    checks = {"native_local_output": all(row["relative_output_rms_pct"] <= 5 and row["worst_layer_rms_pct"] <= 25
                                         for row in per_domain.values()),
              "mean_final_body_mse": sum(ratios) / len(ratios) <= 1.05, "max_domain_final_body_mse": max(ratios) <= 1.20}
    save(REPORT / "static_rank_transfer.json",
         {"by_layer": audit, "held_training_native_O_aggregates": per_domain, "held_training_final_body_matched": full,
          "native_training_admitted": all(checks.values()), "native_training_checks": checks,
          "frozen_per_layer_query_plane_counts": [len(row) for row in planes],
          "fit_domain_names_in_order": sorted(training), "fit_shared_fisher_scales": fisher_scale,
          "fit_shared_O_response_scales": output_scale, "fit_per_layer_shortlist_axes": torch.stack(fit_axes).tolist(),
          "fit_combined_shortlist_risk": risk})
    if not all(checks.values()):
        raise ValueError(f"Fixed original training probe rejected physical export: {checks} and {full}")
    state = load_file(before / "model.safetensors")
    for i, project in enumerate(proposal):
        key = f"model.layers.{i}.self_attn.q_proj."
        state[key + "weight"] = project.weight.cpu().contiguous()
        state[key + "bias"] = project.bias.cpu().contiguous()
    count = sum(v.numel() for v in state.values()) + sum(v.numel() for v in load_file(before / "vocabulary.safetensors").values())
    if count != frozen["parameters"] or count != baseline["parameters"]:
        raise ValueError("The variable Q planes must leave the uniform physical parameter budget")
    path = WORK / ARM
    path.mkdir(parents=True, exist_ok=True)
    for asset in (*ASSETS, "vocabulary.safetensors"):
        shutil.copyfile(before / asset, path / asset)
    config, mapping = read(before / "config.json"), read(before / "mapping.json")
    save(path / "config.json", {**config, "drydistill_qwen_query_planes": planes})
    save(path / "mapping.json", {**mapping, "parameters": count})
    pending = path / "model.partial"
    save_file(state, pending, metadata={"format": "pt"})
    pending.replace(path / "model.safetensors")
    files = {name: sha256(path / name) for name in (*FILES, "vocabulary.safetensors")}
    if any(files[name] != anchor["files"][name] for name in ("tokenizer.json", "vocabulary.safetensors")):
        raise ValueError("The original rank128 embeddings or tokenizer changed")
    save(REPORT / "construction.json", {**anchor, "path": str(path), "files": files, "parameters": count,
         "original_staged_runtime_sha256": read(RECEIPT)["state_sha256"], "plan_sha256": sha256(REPORT / "plan.json")})
    print("Physical globally allocated query candidate", count, "training cumulative probe", full, flush=True)


@torch.inference_mode()
def native(device):
    proof = read(REPORT / "construction.json")
    directory = Path(proof["path"])
    check_files(directory, proof["files"])
    if sha256(STATE) != proof["original_staged_runtime_sha256"] or sha256(REPORT / "plan.json") != proof["plan_sha256"]:
        raise ValueError("A frozen variable-query source changed")
    model = restore_subspace_vocabulary(load_qwen_query_planes(directory, device), directory)
    staged = load_file(STATE, device=device)
    incoming, outgoing = model.get_input_embeddings(), model.get_output_embeddings()
    coefficients = torch.nn.Parameter(staged["coefficients"], requires_grad=False)
    model.set_input_embeddings(SubspaceInput(incoming.weight, incoming.basis, coefficients, incoming.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(outgoing.weight, outgoing.basis, coefficients, outgoing.logical_rows,
                                                   staged["directions"], staged["indices"], staged["correction"]))
    src, dst = model.get_input_embeddings(), model.get_output_embeddings()
    physical = [layer.self_attn.q_proj.weight.shape[0] for layer in model.model.layers]
    expected = read(REPORT / "static_rank_transfer.json")["frozen_per_layer_query_plane_counts"]
    if (physical != [HEADS * D - 2 * n for n in expected] or sum(v.numel() for v in model.parameters()) != proof["parameters"]
            or src.weight is not dst.weight or src.basis is not dst.basis or src.coefficients is not dst.coefficients
            or model.config.vocab_size != 151936):
        raise ValueError("Native Q geometry or tied rank128 parameter count changed")
    print("Native physically variable Q rows with original GQA shape", min(physical), max(physical), flush=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "freeze", "run"))
    action = parser.parse_args().action
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if action == "export":
        frozen, training = plan()
        lock = REPORT / "plan.json"
        if lock.exists() and read(lock) != frozen:
            raise ValueError("The sole allocation protocol changed")
        if not lock.exists():
            save(lock, frozen)
        if (REPORT / "construction.json").exists():
            raise ValueError("The completed physical artifact cannot change")
        export(frozen, training)
    else:
        with patch.object(capacity, "REPORT", REPORT):
            capacity.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-global-query280-fisher-O-v1",
                            HISTORY=[*screen.HISTORY, capacity.OLD_CAPACITY, capacity.OUT / "protocol.json",
                                     calibrated.OUT / "protocol.json", replay.OUT / "protocol.json",
                                     q_planes.OUT / "protocol.json", fold.OUT / "protocol.json"]):
            screen.prepare() if action == "freeze" else screen.run()
