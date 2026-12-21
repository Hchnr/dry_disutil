"""Compare static and calibrated BPE row selection on tied-embedding SmolLM2."""

import argparse
import gc
import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo2_context_vocab_transfer import native_context_risk
from olmo_bpe_weight_trim import compare, normalized_inputs, source_plan
from prepare_olmo_bpe_context_risk import calibration_inputs, deletion_risk, forced_splits
from prepare_olmo_bpe_semantic_guard import mask_statistics, normalized_log_mass
from prepare_olmo_bpe_visibility import map_controls, merge_index, non_ascii_byte_ids, protected_ids
from report_query_frontier import save as save_table
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import ByteLevel

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.single_export import file_hash
from drydistill.single_probe import dump
from drydistill.weight_moments import add_attention, embedding_gaussian, ff_metric_and_residual, quadrature, swiglu_moments


EMBED = "model.embed_tokens.weight"
ARMS = ("teacher", "static", "context")


def check_runtime(net, parameters):
    input_weight = net.get_input_embeddings().weight
    output_weight = net.get_output_embeddings().weight
    rope = net.model.rotary_emb
    if (net.config.model_type != "llama" or not net.config.tie_word_embeddings
            or input_weight is not output_weight or input_weight.data_ptr() != output_weight.data_ptr()
            or sum(p.numel() for p in net.parameters()) != parameters
            or rope.rope_type != "default" or rope.inv_freq.dtype != torch.float32
            or any(p.dtype != torch.bfloat16 for p in net.parameters())):
        raise ValueError("Expected native BF16 SmolLM2 with tied storage, default RoPE, and the exact physical size")
    return True


def llama_log_mass(net, spec):
    """Weight-only pre-RMS GQA and SwiGLU moment closure through the tied head."""
    residual = embedding_gaussian(net.get_input_embeddings().weight)
    nodes, weights = quadrature(residual.mean.device)
    for layer in net.model.layers:
        att = add_attention(residual, layer, post_norm=False, self_mass=spec["self_mass"],
                            other_tokens=spec["other_positions"])
        gain = att.rms(layer.post_attention_layernorm)
        view = att.scale(gain)
        gate, up, down = (p.weight.float() for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_moments(gate, up, view, nodes, weights)
        _, residual = ff_metric_and_residual(att, view, gate, up, down, moments, gain)
    final = residual.scale(residual.rms(net.model.norm))
    logits = torch.cat([w.float() @ final.mean + 0.5 * ((w.float() @ final.covariance) * w).sum(-1).clamp_min(0)
                        for w in net.get_output_embeddings().weight.split(8192)])
    if not torch.isfinite(logits).all().item():
        raise ValueError("Nonfinite native Llama readout prior")
    return normalized_log_mass(logits.cpu().tolist())


def write_tied(source, target, state, cfg, generation, keep, removed, metadata):
    index = torch.tensor(keep)
    student = {**state, EMBED: state[EMBED].index_select(0, index)}
    parameter_count = sum(t.numel() for t in student.values())
    if "lm_head.weight" in student or parameter_count != metadata["parameters"]:
        raise ValueError("The physical model must store the tied vocabulary exactly once")
    target.parent.mkdir(parents=True, exist_ok=True)
    mapped = {old: new for new, old in enumerate(keep)}
    with tempfile.TemporaryDirectory(prefix=".export-", dir=target.parent) as temp:
        staged = Path(temp) / target.name
        staged.mkdir()
        dump(staged / "config.json", {**map_controls(cfg, mapped.__getitem__), "vocab_size": len(keep)})
        dump(staged / "generation_config.json", map_controls(generation, mapped.__getitem__))
        shutil.copyfile(source / "tokenizer.json", staged / "merge_graph.json")
        dump(staged / "visibility.json", {"student_to_graph_ids": keep})
        path = staged / "model.safetensors"
        save_file(student, path, metadata={"format": "pt"})
        actual = load_file(path)
        if (actual.keys() != student.keys() or any(value.dtype != actual[name].dtype
                or not torch.equal(value.view(torch.uint8), actual[name].view(torch.uint8))
                for name, value in student.items())):
            raise ValueError("Written body or retained tied rows differ at the byte level")
        fingerprint = file_hash(path)
        dump(staged / "mapping.json", {
            **metadata, "model_sha256": fingerprint, "tokenizer_sha256": file_hash(staged / "merge_graph.json"),
            "visibility_sha256": file_hash(staged / "visibility.json"), "student_to_teacher_ids": keep,
            "removed_teacher_ids": removed, "bitwise_non_vocab_tensors": len(student) - 1,
            "bitwise_tied_rows": len(keep), "persisted_vocab_matrices": 1,
        })
        staged.rename(target)
    return fingerprint


@torch.inference_mode()
def export(plan_path, device):
    plan = source_plan(plan_path)
    source = Path(plan["teacher"]["path"])
    outputs = {arm: Path(path) for arm, path in plan["outputs"].items()}
    if any(target.exists() for target in outputs.values()):
        raise ValueError("A pre-registered arm already exists")
    config, generation, graph, meta = (json.loads((source / name).read_text()) for name in
                                       ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"))
    state = load_file(source / "model.safetensors")
    vocab = graph["model"]["vocab"]
    if (config["vocab_size"], config["hidden_size"], tuple(state[EMBED].shape), len(vocab)) != (
        49152, 960, (49152, 960), 49152
    ) or not config["tie_word_embeddings"] or "lm_head.weight" in state:
        raise ValueError("Expected the exact native tied 49,152-row SmolLM2 base")
    # Interpret legacy string-form pairs while retaining the original tokenizer file.
    rank_model = {**graph["model"], "merges": [pair.split(" ") if isinstance(pair, str) else pair
                                               for pair in graph["model"]["merges"]]}
    ranks, dependencies = merge_index(rank_model)
    atoms = {vocab[c] for c in ByteLevel.alphabet() if c in vocab}
    non_ascii = non_ascii_byte_ids(graph)
    controls = protected_ids(graph, meta, config, generation)
    protected = atoms | non_ascii | controls | (set(vocab.values()) - ranks.keys())
    eligible = {index for index, rank in ranks.items() if rank >= plan["first_rank"] and index not in protected}
    count = plan["removed"]
    if len(eligible) < count or plan["teacher"]["parameters"] - plan["student_parameters"] != count * 960:
        raise ValueError("Insufficient candidates or an inconsistent tied row budget")

    torch.set_float32_matmul_precision("high")
    started = time.perf_counter()
    net = load_checkpoint(source, device)
    check_runtime(net, plan["teacher"]["parameters"])
    began = time.perf_counter()
    analytic_log = llama_log_mass(net, plan)
    prior_seconds = time.perf_counter() - began
    reference = set(sorted(eligible, key=lambda index: (analytic_log[index], index))[:count])
    cap = max(analytic_log[index] for index in reference) + math.log(plan["maximum_analytic_mass_ratio"])
    ids = sorted(index for index in eligible if analytic_log[index] <= cap)
    upper = forced_splits(graph, dependencies, reference, set(ids))
    first, lengths = zip(*(upper[index] for index in ids), strict=True)
    extras = [length - 1 for length in lengths]
    logs = torch.tensor(analytic_log, dtype=torch.float64)
    risk = sum(deletion_risk(logs[ids], logs[list(first)], torch.tensor(extras), -(logs.exp() * logs).sum()))
    static = risk.argsort(stable=True)[:count].tolist()

    sequences, data = calibration_inputs(source / "tokenizer.json", plan["calibration"])
    tokens = sum(map(len, sequences))
    if tokens != plan["calibration"]["total_tokens"]:
        raise ValueError("Wrong number of registered training positions")
    began = time.perf_counter()
    observed, evidence = native_context_risk(net, sequences, ids, first, extras,
                                             plan["calibration"]["head_chunk"], len(vocab), device)
    measured = time.perf_counter() - began
    context = (risk * (observed[0] + observed[1])).argsort(stable=True)[:count].tolist()
    del net
    gc.collect()
    torch.cuda.empty_cache()
    results = {}
    for arm, selection in (("static", static), ("context", context)):
        removed = [ids[index] for index in selection]
        hidden = set(removed)
        keep = sorted(set(vocab.values()) - hidden)
        if hidden & protected or len(hidden) != count:
            raise ValueError("The tied mask violates the fixed budget or byte protections")
        record = {
            "arm": arm, "plan_sha256": file_hash(plan_path),
            "parameters": plan["student_parameters"], "original_parameters": plan["teacher"]["parameters"],
            "protected_native_atomic_byte_ids": len(atoms), "non_ascii_or_unmapped_retained": len(non_ascii),
            "controls_retained": len(controls), "protected_all": len(protected), "calibration_tokens": tokens if arm == "context" else 0,
            "forward_passes": int(arm == "context"), "backward_steps": 0, "removed_rules": 0,
            "analytic_final_mask": mask_statistics(graph, dependencies, hidden, analytic_log),
            "first_piece_kl_followup_entropy_and_mass": observed[:, selection].sum(1).tolist(),
        }
        if arm == "context":
            record["calibration"] = {"documents": data, **evidence}
        sha = write_tied(source, outputs[arm], state, config, generation, keep, removed, record)
        runtime = load_checkpoint(outputs[arm], device)
        check_runtime(runtime, plan["student_parameters"])
        del runtime
        torch.cuda.empty_cache()
        results[arm] = {"model_sha256": sha, "removed_ids": removed, "native_reload_preserved_tied_alias": True}
        print(arm, plan["student_parameters"], sha, flush=True)
    dump(plan_path.parent / "construction.json", {
        "construction_seconds": time.perf_counter() - started, "prior_seconds": prior_seconds,
        "context_seconds": measured, "arms": results, "eligible_before_analytic_cap": len(eligible),
        "eligible_after_analytic_cap": len(ids),
        "shared_removed_graph_ids": len(set(results["static"]["removed_ids"]) & set(results["context"]["removed_ids"])),
    })


def seal(plan_path):
    trial = source_plan(plan_path)
    output = plan_path.parent / "evaluation.json"
    if output.exists():
        raise ValueError("The SmolLM2 independent comparison is already sealed")
    models = {"teacher": trial["teacher"]}
    for arm, path in trial["outputs"].items():
        folder = Path(path)
        mapping = json.loads((folder / "mapping.json").read_text())
        files = {name: file_hash(folder / name) for name in ("config.json", "generation_config.json", "mapping.json",
                                                           "model.safetensors", "merge_graph.json", "visibility.json")}
        if (mapping["plan_sha256"], mapping["model_sha256"], mapping["tokenizer_sha256"], mapping["visibility_sha256"]) != (
            file_hash(plan_path), files["model.safetensors"], files["merge_graph.json"], files["visibility.json"]
        ):
            raise ValueError(f"Frozen tied model artifacts changed: {arm}")
        models[arm] = {"path": path, "files": files, "parameters": trial["student_parameters"]}
    protocol = trial["evaluation"]
    dump(output, {**protocol, "models": models, "checksums": {**protocol["checksums"], str(plan_path): file_hash(plan_path)}})
    print(output, file_hash(output), flush=True)


@torch.inference_mode()
def score(plan_path, arm, device):
    plan = source_plan(plan_path)
    spec = plan["models"][arm]
    folder = Path(spec["path"])
    output = plan_path.parent / f"{arm}.json"
    if output.exists() or any(file_hash(folder / name) != sha for name, sha in spec["files"].items()):
        raise ValueError("This SmolLM2 arm already exists or has different bytes than the freeze")
    net = load_checkpoint(folder, device)
    check_runtime(net, spec["parameters"])
    native = Tokenizer.from_file(str(Path(plan["models"]["teacher"]["path"]) / "tokenizer.json"))
    tok = native if arm == "teacher" else VisibleBPE.from_pretrained(folder)
    batches_scored = {}
    for cohort, meta in plan["corpora"].items():
        texts = normalized_inputs(Path(meta["path"]), plan["byte_limit"])
        raw = native.encode_batch(list(texts.values()), add_special_tokens=False)
        encoded = tok.encode_batch(list(texts.values()), add_special_tokens=False)
        sequences, audit = [], {}
        for (doc, text), ids, original in zip(texts.items(), encoded, raw, strict=True):
            ids = ids.ids
            if not ids or len(ids) + 1 > plan["context"] or tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError(f"The held-out bytes do not fit or roundtrip exactly: {cohort}/{doc}")
            as_graph = ids if arm == "teacher" else [tok.student_to_graph_ids[i] for i in ids]
            raw_bytes = text.encode("utf8")
            audit[doc] = {"bytes": len(raw_bytes), "utf8_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                          "changed": as_graph != original.ids}
            sequences.append(next(wiki_windows(doc, [net.config.eos_token_id, *ids], plan["context"])))
        rows = score_task(net, list(batches(sequences, plan["tokens_per_batch"])), 4096, True)
        if [row["id"] for row in rows] != sorted(texts) or len(rows) != meta["documents"]:
            raise ValueError("The registered held-out document set changed")
        batches_scored[cohort] = [{**row, **audit[row["id"]]} for row in rows]
        print(arm, cohort, len(rows), sum(row["tokens"] for row in rows), flush=True)
    dump(output, {"plan_sha256": file_hash(plan_path), "tied_runtime_alias": True, "cohorts": batches_scored})


def summarize(plan_path):
    plan = source_plan(plan_path)
    output = plan_path.parent
    runs = {arm: json.loads((output / f"{arm}.json").read_text()) for arm in ARMS}
    if any(run["plan_sha256"] != file_hash(plan_path) or not run["tied_runtime_alias"] for run in runs.values()):
        raise ValueError("Mismatched score protocol or untied embedding storage")
    complete, docs = [], []
    for cohort in plan["corpora"]:
        group = {arm: run["cohorts"][cohort] for arm, run in runs.items()}
        for arm, ref in (("static", "teacher"), ("context", "teacher"), ("context", "static")):
            a, b = group[arm], group[ref]
            if any(x["utf8_sha256"] != y["utf8_sha256"] for x, y in zip(a, b, strict=True)):
                raise ValueError("The scoring arms did not use the same exact original bytes")
            bits, diff, low, high = compare(a, b)
            complete.append({"cohort": cohort, "name": arm, "reference": ref, "documents": len(a), "bits_per_byte": bits,
                             "change_percent": diff, "lower": low, "upper": high, "tokens": sum(x["tokens"] for x in a),
                             "reference_tokens": sum(x["tokens"] for x in b), "changed_tokenization": sum(x["changed"] for x in a)})
            print(cohort, arm, ref, diff, low, high, flush=True)
        docs.extend({"cohort": cohort, "name": arm, **row} for arm, rows in group.items() for row in rows)
    save_table(output / "summary.csv", complete)
    save_table(output / "per_document.csv", docs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "seal", "score", "summarize"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.action == "export":
        export(args.plan, args.device)
    elif args.action == "seal":
        seal(args.plan)
    elif args.action == "score":
        if not args.arm:
            parser.error("--arm is required for scoring")
        score(args.plan, args.arm, args.device)
    else:
        summarize(args.plan)
