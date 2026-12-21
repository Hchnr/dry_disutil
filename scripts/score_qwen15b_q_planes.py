"""One Qwen2 capacity candidate with physically deleted RoPE query planes."""

import argparse
import gc
import shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE, prepared_student
import score_qwen15b_rank128_ffn_calibrated as calibrated
import score_qwen15b_rank128_ffn_capacity as prior
import score_qwen15b_rank128_ffn_layer_replay as replay
import score_qwen15b_rank96_weight_parent as screen
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, FILES, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_morphology_tail_residual import MorphologyTailOutput
from drydistill.qwen_query_planes import BiasFilledQuery, load_qwen_query_planes, retained_query_rows
from drydistill.qwen_vocab_subspace import SubspaceInput, restore_subspace_vocabulary

REPORT = calibrated.REPORT.with_name("qwen15b_rank128_query_planes")
OUT = REPORT / "fresh_capacity_screen"
WORK = calibrated.WORK.with_name("qwen15b_rank128_query_planes")
ARM = "rank128_weight_parent_query280"
ANCHOR, DEVICE = calibrated.ANCHOR, calibrated.DEVICE
HEADS, KV_HEADS, DIMENSION, HIDDEN, LAYERS = 12, 2, 128, 1536, 28
PER_LAYER, PER_HEAD = 10, 2
DELTA = 2 * PER_LAYER * HIDDEN * LAYERS


def freeze():
    anchor, training, docs, counts = calibrated.inputs()
    previous = prior.locked_plan()
    if anchor != previous["anchor"] or counts != {"fit": 3584, "probe": 3584}:
        raise ValueError("One fixed training-only split and qualified anchor are required")
    refs = (Path(__file__), Path(calibrated.__file__), Path(screen.__file__),
            Path("src/drydistill/qwen_query_planes.py"), ANCHOR / "construction.json",
            ANCHOR / "strict_prior_natural/decision.json", prior.REPORT / "plan.json",
            calibrated.REPORT / "plan.json", RECEIPT)
    return {"anchor": anchor, "teacher": previous["teacher"], "teacher_parameters": previous["teacher_parameters"],
            "parameters": anchor["parameters"] - DELTA, "additional_parameters_removed": DELTA,
            "unique_training_body_tokens": counts, "training_only_sources": docs,
            "native_query_heads": HEADS, "native_key_value_heads": KV_HEADS, "head_dim": DIMENSION,
            "planned_removed_query_planes_per_layer": PER_LAYER, "max_removed_planes_per_head": PER_HEAD,
            "rules": "One original native BF16 body pass captures actual Q/K, RoPE and the native attention inputs/outputs "
                     "on the old seven-domain fit/probe split. For each Q coordinate compute equally weighted domain mean "
                     "from fit samples. Each half-split rotary pair is scored by the causal original-softmax weighted "
                     "variance of its logit effect when its raw Q values are replaced by those means. Both original and "
                     "replacement Q rotate using the native positions; K uses the actual repeated GQA head. "
                     "Normalize within each domain by mean full attention-logit variance. Sort plane risks by maximum "
                     "across fit domains with stable plane ties. Select ten planes per layer, at most two per Q head. "
                     "Remove both physical Q rows in each pair, replace their BF16 bias slots with the fixed means, "
                     "keep all Q bias slots, and keep K/V/O, FFN, original rank128 vocabulary and output residual unchanged.",
            "native_local_gate": "The greatest measured old training-probe domain relative attention output RMS, across "
                                 "all layers combined, must be at most 15%. The greatest single-layer/domain RMS must be "
                                 "at most 50%. Compute with native BF16 output/O projection and unchanged K/V.",
            "source_sha256": {str(p): sha256(p) for p in refs}}, training


@torch.inference_mode()
def capture(model, sequences):
    rows = [{} for _ in range(LAYERS)]
    temporary = [{} for _ in range(LAYERS)]
    current = None

    def attach(index, layer, stack):
        def query(_module, _args, result):
            temporary[index]["query"] = result[0].detach()

        def key(_module, _args, result):
            temporary[index]["key"] = result[0].detach()

        def output(module, args, kwargs, result):
            if (args or kwargs.get("past_key_values") is not None or module.sliding_window is not None
                    or kwargs["attention_mask"] is not None or result[0].dtype != torch.bfloat16
                    or module.num_key_value_groups != HEADS // KV_HEADS):
                raise ValueError("Q-plane calibration requires the original causal BF16 no-cache attention")
            record = temporary[index].copy()
            record["rope"] = kwargs["position_embeddings"]
            if current[1] == "probe":
                record.update({"native_kwargs": kwargs, "native_output": result[0].detach()})
            rows[index][current] = record
            temporary[index].clear()

        attention = layer.self_attn
        stack.enter_context(attention.q_proj.register_forward_hook(query))
        stack.enter_context(attention.k_proj.register_forward_hook(key))
        stack.enter_context(attention.register_forward_hook(output, with_kwargs=True))

    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            attach(i, layer, stack)
        for current, ids in sequences.items():
            model.model(input_ids=torch.tensor(ids, device=DEVICE)[None], use_cache=False)
    if any(len(layer) != len(sequences) for layer in rows):
        raise ValueError("The original native model did not emit all Q/K captures")
    return rows


def rotate(query, key, rope):
    q = query.reshape(1, len(query), HEADS, DIMENSION).transpose(1, 2)
    k = key.reshape(1, len(key), KV_HEADS, DIMENSION).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rope)
    return q[0].float(), repeat_kv(k, HEADS // KV_HEADS)[0].float()


def full_logits(q, k):
    return (q @ k.transpose(1, 2)) / DIMENSION ** .5


def causal_probabilities(logits):
    future = torch.ones(logits.size(-1), logits.size(-1), device=logits.device, dtype=torch.bool).triu(1)
    masked = logits.masked_fill(future, -torch.inf)
    return masked.softmax(dim=-1), masked.logsumexp(dim=-1)


def risk(q, k, replacement):
    keep = DIMENSION // 2
    logits = full_logits(q, k)
    probs, _ = causal_probabilities(logits)
    difference = (q - replacement) / DIMENSION ** .5
    a, b = difference.split(keep, dim=-1)
    x, y = k.split(keep, dim=-1)
    moment = probs @ torch.cat((x, y, x.square(), x * y, y.square()), dim=-1)
    mx, my, xx, xy, yy = moment.split(keep, dim=-1)
    variance = (a.square() * xx + 2 * a * b * xy + b.square() * yy - (a * mx + b * my).square()).clamp_min(0)
    original_variance = ((probs * logits.square()).sum(-1) - (probs * logits).sum(-1).square()).clamp_min(0)
    return variance.sum(dim=1), original_variance.sum()


@torch.inference_mode()
def select(layer_rows):
    fits = {key: record for key, record in layer_rows.items() if key[1] == "fit"}
    domains = sorted({key[0] for key in fits})
    means, by_domain = [], {}
    for domain in domains:
        group = [(key, record) for key, record in fits.items() if key[0] == domain]
        means.append(torch.cat([record["query"][:-1] for _, record in group]).float().mean(0))
        by_domain[domain] = group
    mean = torch.stack(means).mean(0).to(torch.bfloat16)
    risks = []
    for domain in domains:
        all_risks, denominators = [], []
        for _, row in by_domain[domain]:
            q, k = rotate(row["query"], row["key"], row["rope"])
            constant, _ = rotate(mean.expand_as(row["query"]), row["key"], row["rope"])
            error, variance = risk(q, k, constant)
            all_risks.append(error)
            denominators.append(variance)
        risks.append(torch.stack(all_risks).sum(0) / torch.stack(denominators).sum().clamp_min(1e-20))
    risk_table = torch.stack(risks).reshape(len(domains), -1)
    ordered = risk_table.amax(0).argsort(stable=True).tolist()
    counts, chosen = [0] * HEADS, []
    for plane in ordered:
        head = plane // (DIMENSION // 2)
        if counts[head] == PER_HEAD:
            continue
        chosen.append(plane)
        counts[head] += 1
        if len(chosen) == PER_LAYER:
            break
    chosen.sort()
    return chosen, mean, {domain: float(risk_table[i, chosen].sum()) for i, domain in enumerate(domains)}


@torch.inference_mode()
def physical_query(original, mean, planes):
    projector = BiasFilledQuery(HIDDEN, HEADS, DIMENSION, planes, device=original.weight.device, dtype=torch.bfloat16)
    projector.weight.copy_(original.weight.index_select(0, projector.keep))
    projector.bias.copy_(mean)
    projector.bias.index_copy_(0, projector.keep, original.bias.index_select(0, projector.keep))
    return projector


@torch.inference_mode()
def probe(attention, projector, layer_rows):
    tests = {key: row for key, row in layer_rows.items() if key[1] == "probe"}
    native = next(iter(tests.values()))
    original = attention(**native["native_kwargs"])[0]
    if not torch.equal(original.view(torch.int16), native["native_output"].view(torch.int16)):
        raise ValueError("Actual native no-cache attention fails BF16 replay verification")
    before = attention.q_proj
    attention.q_proj = projector
    accum = {}
    try:
        for (domain, _, _), row in tests.items():
            kwargs = row["native_kwargs"]
            output = attention(**kwargs)[0]
            measured_new_q = projector(kwargs["hidden_states"])[0]
            ref, key = rotate(row["query"], row["key"], row["rope"])
            new, _ = rotate(measured_new_q, row["key"], row["rope"])
            logits, trial = full_logits(ref, key), full_logits(new, key)
            probs, normalizer = causal_probabilities(logits)
            _, changed_normalizer = causal_probabilities(trial)
            kl = ((probs * (logits - trial)).sum(-1) + changed_normalizer - normalizer).clamp_min(0)
            target = row["native_output"].float()
            result = accum.setdefault(domain, {"squared_error": 0., "target_squared": 0.,
                                                "attention_kl_sum": 0., "native_query_positions": 0})
            result["squared_error"] += float((output.float() - target).square().sum())
            result["target_squared"] += float(target.square().sum())
            result["attention_kl_sum"] += float(kl.sum())
            result["native_query_positions"] += kl.numel()
    finally:
        attention.q_proj = before
    for fields in accum.values():
        fields["relative_output_rms_pct"] = 100 * (fields["squared_error"] / max(fields["target_squared"], 1e-20)) ** .5
        fields["mean_attention_kl_nats_per_head_query"] = fields["attention_kl_sum"] / fields["native_query_positions"]
    return accum


@torch.inference_mode()
def export(plan, training):
    anchor = plan["anchor"]
    check_files(Path(anchor["path"]), anchor["files"])
    model = prepared_student(anchor, DEVICE)
    cfg = model.config
    if ((cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size, cfg.num_hidden_layers)
            != (HEADS, KV_HEADS, HIDDEN, LAYERS)):
        raise ValueError("Architecture differs from the frozen Qwen2 GQA shape")
    sequences = {(domain, role, j): ids for domain, splits in training.items() for role, docs in splits.items()
                 for j, ids in enumerate(docs)}
    activation = capture(model, sequences)
    audit, config_planes, physical = {}, [], {}
    for i, layer in enumerate(model.model.layers):
        rows = activation[i]
        planes, mean, risks = select(rows)
        attn = layer.self_attn
        projection = physical_query(attn.q_proj, mean, planes)
        results = probe(attn, projection, rows)
        audit[str(i + 1)] = {"removed_half_split_query_plane_ids": planes, "fit_selection_risk_sum": risks,
                             "actual_BF16_probe_by_domain": results}
        physical[f"model.layers.{i}.self_attn.q_proj.weight"] = projection.weight.cpu().contiguous()
        physical[f"model.layers.{i}.self_attn.q_proj.bias"] = projection.bias.cpu().contiguous()
        config_planes.append(planes)
        activation[i] = None
        print("Frozen query pairs and local native RMS", i + 1, planes,
              round(max(r["relative_output_rms_pct"] for r in results.values()), 4), flush=True)
    del model
    gc.collect()
    domain_names = audit["1"]["actual_BF16_probe_by_domain"]
    final = {}
    for domain in domain_names:
        lanes = [x["actual_BF16_probe_by_domain"][domain] for x in audit.values()]
        error = sum(x["squared_error"] for x in lanes)
        denom = sum(x["target_squared"] for x in lanes)
        final[domain] = {"relative_output_rms_pct": 100 * (error / denom) ** .5,
                         "worst_layer_rms_pct": max(x["relative_output_rms_pct"] for x in lanes),
                         "mean_attention_kl_nats_per_head_query": sum(x["attention_kl_sum"] for x in lanes) /
                                                                 sum(x["native_query_positions"] for x in lanes)}
    admitted = all(d["relative_output_rms_pct"] <= 15 and d["worst_layer_rms_pct"] <= 50 for d in final.values())
    save(REPORT / "static_rank_transfer.json", {"by_layer": audit, "training_probe": final,
         "native_direct_attention_verified_layers": LAYERS, "fixed_zero_extra_basis": True, "native_local_admitted": admitted,
         "total_removed_query_rows": 2 * PER_LAYER * LAYERS, "expected_physical_parameter_reduction": DELTA})
    if not admitted:
        raise ValueError(f"Fixed native local attention limits rejected the single design: {final}")
    origin = Path(anchor["path"])
    weights = load_file(origin / "model.safetensors")
    weights.update(physical)
    persisted = sum(w.numel() for w in weights.values()) + sum(
        w.numel() for w in load_file(origin / "vocabulary.safetensors").values())
    if persisted != plan["parameters"] or anchor["parameters"] - persisted != DELTA:
        raise ValueError("Physical query reduction did not reach the fixed parameter budget")
    config = read(origin / "config.json")
    mapping = read(origin / "mapping.json")
    output = WORK / ARM
    output.mkdir(parents=True, exist_ok=True)
    for asset in (*ASSETS, "vocabulary.safetensors"):
        shutil.copyfile(origin / asset, output / asset)
    save(output / "config.json", {**config, "drydistill_qwen_query_planes": config_planes})
    save(output / "mapping.json", {**mapping, "parameters": persisted})
    temporary = output / "model.partial"
    save_file(weights, temporary, metadata={"format": "pt"})
    temporary.replace(output / "model.safetensors")
    files = {name: sha256(output / name) for name in (*FILES, "vocabulary.safetensors")}
    if any(files[name] != anchor["files"][name] for name in ("tokenizer.json", "vocabulary.safetensors")):
        raise ValueError("The tokenizer or rank128 vocabulary changed")
    save(REPORT / "construction.json", {**anchor, "path": str(output), "files": files, "parameters": persisted,
         "original_staged_runtime_sha256": read(RECEIPT)["state_sha256"],
         "plan_sha256": sha256(REPORT / "plan.json")})
    print("Genuine physical query model", persisted, 100 * (1 - persisted / plan["teacher_parameters"]), final, flush=True)


@torch.inference_mode()
def native(device):
    proof = read(REPORT / "construction.json")
    path = Path(proof["path"])
    check_files(path, proof["files"])
    if sha256(STATE) != proof["original_staged_runtime_sha256"] or sha256(REPORT / "plan.json") != proof["plan_sha256"]:
        raise ValueError("The frozen qualified rank128 output residual or candidate plan changed")
    model = restore_subspace_vocabulary(load_qwen_query_planes(path, device), path)
    state = load_file(STATE, device=device)
    incoming, outgoing = model.get_input_embeddings(), model.get_output_embeddings()
    coeff = torch.nn.Parameter(state["coefficients"], requires_grad=False)
    model.set_input_embeddings(SubspaceInput(incoming.weight, incoming.basis, coeff, incoming.logical_rows))
    model.set_output_embeddings(MorphologyTailOutput(outgoing.weight, outgoing.basis, coeff, outgoing.logical_rows,
                                                    state["directions"], state["indices"], state["correction"]))
    src, dst = model.get_input_embeddings(), model.get_output_embeddings()
    if (sum(p.numel() for p in model.parameters()) != proof["parameters"] or model.config.vocab_size != 151936
            or src.weight is not dst.weight or src.basis is not dst.basis or src.coefficients is not dst.coefficients
            or any(layer.self_attn.q_proj.weight.shape != (HEADS * DIMENSION - 2 * PER_LAYER, HIDDEN)
                   for layer in model.model.layers)):
        raise ValueError("The real native entity has a different tie, vocabulary, or query shape")
    print("Physical Q width is 1516, native dense GQA width is 1536 and full vocabulary is tied", flush=True)
    return model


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
            raise ValueError("The fixed Qwen query design changed")
        if not lock.exists():
            save(lock, plan)
        if (REPORT / "construction.json").exists():
            raise ValueError("The single frozen Q-plane artifact already exists")
        export(plan, training)
    else:
        with patch.object(prior, "REPORT", REPORT):
            prior.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-rank128-query-physical-280-v1",
                            HISTORY=[*screen.HISTORY, prior.OLD_CAPACITY, prior.OUT / "protocol.json",
                                     calibrated.OUT / "protocol.json", replay.OUT / "protocol.json"]):
            screen.prepare() if action == "freeze" else screen.run()
