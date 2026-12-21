"""Transfer the conditional vocabulary-risk ranking to native OLMo 2, with matched static ranking."""

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from olmo2_plane_validation import load_checkpoint
from olmo_bpe_weight_trim import compare, expected_logit_mass, normalized_inputs, source_plan
from prepare_olmo_bpe_context_risk import calibration_inputs, deletion_risk, forced_splits
from prepare_olmo_bpe_semantic_guard import mask_statistics, normalized_log_mass
from prepare_olmo_bpe_visibility import merge_index, non_ascii_byte_ids, protected_ids, slice_weights, write_student
from report_query_frontier import save as save_table
from tokenizers import Tokenizer
from tokenizers.pre_tokenizers import ByteLevel

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_score import batches, score_task, wiki_windows
from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


ARMS = ("teacher", "body", "static", "context")


def check_rope(model):
    rope = model.model.rotary_emb
    if model.config.model_type != "olmo2" or rope.rope_type != "default" or rope.inv_freq.dtype != torch.float32:
        raise ValueError("Expected native OLMo 2 default RoPE with a float32 inverse-frequency table")


def native_context_risk(model, sequences, ids, first, extra, head_chunk, graph_size, device):
    x = torch.tensor(sequences, dtype=torch.long, device=device)
    states = model.model(input_ids=x, use_cache=False).last_hidden_state.flatten(0, 1)
    ids, first, extra = (torch.tensor(vec, device=device) for vec in (ids, first, extra))
    sums = torch.zeros((3, len(ids)), dtype=torch.float64, device=device)
    entropy_sum = padding_sum = 0.
    heads = 0
    for chunk in states.split(head_chunk):
        log_p = model.lm_head(chunk).log_softmax(dim=-1, dtype=torch.float32)
        p = log_p.exp()
        entropy = -(p * log_p).sum(dim=-1, dtype=torch.float64)
        log_i, log_f = log_p.index_select(1, ids).double(), log_p.index_select(1, first).double()
        kl, continuation = deletion_risk(log_i, log_f, extra, entropy[:, None])
        sums += torch.stack((kl.sum(0), continuation.sum(0), log_i.exp().sum(0)))
        entropy_sum += entropy.sum().item()
        padding_sum += p[:, graph_size:].sum(dtype=torch.float64).item()
        heads += 1
    if not torch.isfinite(sums).all().item():
        raise ValueError("Nonfinite contextual risk")
    return sums.cpu() / x.numel(), {"mean_entropy_nats": entropy_sum / x.numel(), "head_chunks": heads,
                                    "unexposed_physical_tail_probability": padding_sum / x.numel()}


@torch.inference_mode()
def export(plan_path, device):
    trial = source_plan(plan_path)
    source = Path(trial["body"]["path"])
    anchor_sha = file_hash(source / "model.safetensors")
    if anchor_sha != trial["body_weights_sha256"]:
        raise ValueError("The verified OLMo 2 body changed")
    outputs = {arm: Path(path) for arm, path in trial["outputs"].items()}
    if any(path.exists() for path in outputs.values()):
        raise ValueError("Use unoccupied destinations for both physical models")
    config, generation, graph, tokenizer_config = (
        json.loads((source / name).read_text()) for name in
        ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")
    )
    start = time.perf_counter()
    vocab = graph["model"]["vocab"]
    graph_size = len(vocab)
    tail = config["vocab_size"] - graph_size
    byte_ids = {vocab[glyph] for glyph in ByteLevel.alphabet()}
    controls = protected_ids(graph, tokenizer_config, config, generation)
    non_ascii = non_ascii_byte_ids(graph)
    protected = byte_ids | controls | non_ascii
    if (graph_size, tail, len(byte_ids), config["model_type"]) != (
        trial["original_graph_vocab"], trial["unexposed_physical_tail_rows"], 256, "olmo2"
    ):
        raise ValueError("Unexpected OLMo 2 padding rows, original vocabulary or atomic byte IDs")
    ranks, dependencies = merge_index(graph["model"])
    eligible = {index for index, rank in ranks.items() if rank >= trial["first_rank"] and index not in protected}
    count = trial["removed_graph_rows"]

    torch.set_float32_matmul_precision("high")
    model = load_checkpoint(source, device)
    check_rope(model)
    began = time.perf_counter()
    log_mass = normalized_log_mass(expected_logit_mass(model, trial))
    moment_seconds = time.perf_counter() - began
    if len(log_mass) != config["vocab_size"]:
        raise ValueError("Expected the whole physical head in the weight-derived prior")
    conditioning_mask = set(sorted(eligible, key=lambda index: (log_mass[index], index))[:count])
    cap = max(log_mass[index] for index in conditioning_mask) + math.log(trial["maximum_analytic_mass_ratio"])
    within = {index for index in eligible if log_mass[index] <= cap}
    splits = forced_splits(graph, dependencies, conditioning_mask, within)
    ids = sorted(within)
    first, lengths = zip(*(splits[index] for index in ids), strict=True)
    extra = [length - 1 for length in lengths]
    analytic = torch.tensor(log_mass, dtype=torch.float64)
    entropy = -(analytic.exp() * analytic).sum()
    kl, future = deletion_risk(analytic[ids], analytic[list(first)], torch.tensor(extra), entropy)
    static_risk = kl + future
    # Fix the static comparison before even reading the training input.
    static_order = static_risk.argsort(stable=True)[:count].tolist()

    sequences, receipts = calibration_inputs(source / "tokenizer.json", trial["calibration"])
    token_count = sum(map(len, sequences))
    if token_count != trial["calibration"]["total_tokens"]:
        raise ValueError("The native OLMo 2 calibration input count changed")
    began = time.perf_counter()
    context, context_info = native_context_risk(model, sequences, ids, first, extra,
                                               trial["calibration"]["head_chunk"], graph_size, device)
    calibration_seconds = time.perf_counter() - began
    selection = {"static": static_order,
                 "context": (static_risk * (context[0] + context[1])).argsort(stable=True)[:count].tolist()}
    del model
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    body = read_weights(source)
    summary = {}
    for name, order in selection.items():
        removed = [ids[i] for i in order]
        hidden = set(removed)
        kept = sorted(set(range(graph_size)) - hidden)
        if len(hidden) != count or hidden & protected:
            raise ValueError(f"Unexpected {name} protected mask or physical budget")
        sliced, original = slice_weights(body, config, kept, trial["student_parameters"])
        record = {
            "arm": name, "plan_sha256": file_hash(plan_path), "anchor_weights_sha256": anchor_sha,
            "original_parameters": original, "parameters": trial["student_parameters"],
            "calibration_tokens": token_count if name == "context" else 0,
            "forward_passes": int(name == "context"), "backward_steps": 0, "removed_rules": 0,
            "unexposed_physical_tail_rows_removed": list(range(graph_size, config["vocab_size"])),
            "non_ascii_or_unmapped_ids_retained": len(non_ascii), "all_atomic_byte_ids_retained": len(byte_ids),
            "control_ids_retained": len(controls), "eligible_ascii_ids": len(eligible), "eligible_under_mass_guard": len(within),
            "analytic_diagnostics": mask_statistics(graph, dependencies, hidden, log_mass[:graph_size]),
        }
        if name == "context":
            record["calibration"] = {**context_info, "seconds": calibration_seconds, "documents": receipts}
        fingerprint = write_student(sliced, source, outputs[name], config, generation, kept, removed, record, start)
        summary[name] = {"removed_ids": removed, "model_sha256": fingerprint,
                         "static_risk_nats": static_risk[order].sum().item(),
                         "conditional_risk_kl_continuation_mass": context[:, order].sum(1).tolist()}
        print(name, trial["student_parameters"], fingerprint, flush=True)
    dump(plan_path.parent / "construction.json", {
        "moment_seconds": moment_seconds, "calibration_seconds_excluding_weight_prior": calibration_seconds,
        "shared_removed": len(set(summary["static"]["removed_ids"]) & set(summary["context"]["removed_ids"])),
        "metric_order": ["first_piece_KL_nats", "extra_piece_entropy_nats", "removed_probability_mass"],
        "arms": summary,
    })


def seal(plan_path):
    trial = source_plan(plan_path)
    output = plan_path.parent / "evaluation.json"
    if output.exists():
        raise ValueError("This direct held-out comparison has already been sealed")
    models = {role: trial[role] for role in ("teacher", "body")}
    for arm, checkpoint in trial["outputs"].items():
        folder = Path(checkpoint)
        receipt = json.loads((folder / "mapping.json").read_text())
        names = ("config.json", "generation_config.json", "mapping.json", "merge_graph.json",
                 "visibility.json", "model.safetensors")
        checked = {name: file_hash(folder / name) for name in names}
        if (receipt["plan_sha256"], receipt["parameters"], receipt["model_sha256"],
                receipt["tokenizer_sha256"], receipt["visibility_sha256"]) != (
            file_hash(plan_path), trial["student_parameters"], checked["model.safetensors"],
            checked["merge_graph.json"], checked["visibility.json"]
        ):
            raise ValueError(f"The {arm} arm does not match the frozen physical comparison")
        models[arm] = {"path": checkpoint, "files": checked, "parameters": receipt["parameters"], "encoding": "visible"}
    checked = trial["evaluation"]["checksums"]
    dump(output, {**trial["evaluation"], "models": models,
                  "checksums": {**checked, str(plan_path): file_hash(plan_path),
                                str(Path(__file__).resolve()): file_hash(Path(__file__))}})
    print(str(output), file_hash(output), flush=True)


@torch.inference_mode()
def score(plan_path, arm, device):
    plan = source_plan(plan_path)
    spec = plan["models"][arm]
    folder = Path(spec["path"])
    output = plan_path.parent / f"{arm}.json"
    if output.exists() or any(file_hash(folder / name) != digest for name, digest in spec["files"].items()):
        raise ValueError("This scoring arm already exists or the sealed model files changed")
    model = load_checkpoint(folder, device)
    check_rope(model)
    if (sum(param.numel() for param in model.parameters()) != spec["parameters"]
            or any(param.dtype != torch.bfloat16 for param in model.parameters())):
        raise ValueError("Wrong physical or runtime parameters")
    native = Tokenizer.from_file(str(Path(plan["models"]["teacher"]["path"]) / "tokenizer.json"))
    tok = VisibleBPE.from_pretrained(folder) if spec["encoding"] == "visible" else native
    cohorts = {}
    for name, corpus in plan["corpora"].items():
        text = normalized_inputs(Path(corpus["path"]), plan["byte_limit"])
        original = native.encode_batch(list(text.values()), add_special_tokens=False)
        encoded = tok.encode_batch(list(text.values()), add_special_tokens=False)
        spans, evidence = [], {}
        for (doc, value), sequence, full in zip(text.items(), encoded, original, strict=True):
            ids = sequence.ids
            if not ids or len(ids) + 1 > plan["context"] or tok.decode(ids, skip_special_tokens=False) != value:
                raise ValueError(f"The text cannot be scored under the same bytes and context: {name}/{doc}")
            mapped = [tok.student_to_graph_ids[i] for i in ids] if spec["encoding"] == "visible" else ids
            spans.append(next(wiki_windows(doc, [model.config.eos_token_id, *ids], plan["context"])))
            evidence[doc] = {"bytes": len(value.encode("utf8")), "native_tokens": len(full.ids), "changed": mapped != full.ids,
                             "utf8_sha256": hashlib.sha256(value.encode("utf8")).hexdigest()}
        rows = score_task(model, list(batches(spans, plan["tokens_per_batch"])), 4096, True)
        if len(rows) != corpus["documents"] or [row["id"] for row in rows] != sorted(text):
            raise ValueError(f"The held-out score did not cover the registered corpus: {name}")
        cohorts[name] = [{**row, **evidence[row["id"]]} for row in rows]
        print(arm, name, len(rows), sum(row["tokens"] for row in rows), flush=True)
    dump(output, {"plan_sha256": file_hash(plan_path), "cohorts": cohorts})


def summarize(plan_path):
    plan = source_plan(plan_path)
    root = plan_path.parent
    runs = {arm: json.loads((root / f"{arm}.json").read_text()) for arm in ARMS}
    if any(run["plan_sha256"] != file_hash(plan_path) for run in runs.values()):
        raise ValueError("The four held-out arms do not share the frozen protocol")
    pairs = (("body", "teacher"), ("static", "teacher"), ("context", "teacher"),
             ("static", "body"), ("context", "body"), ("context", "static"))
    rows, documents = [], []
    for cohort in plan["corpora"]:
        sets = {arm: run["cohorts"][cohort] for arm, run in runs.items()}
        for arm, ref in pairs:
            a, b = (sets[label] for label in (arm, ref))
            if any(x["utf8_sha256"] != y["utf8_sha256"] for x, y in zip(a, b, strict=True)):
                raise ValueError("The paired arms did not score byte-identical text")
            bpb, change, low, high = compare(a, b)
            rows.append({"cohort": cohort, "name": arm, "reference": ref, "documents": len(a), "bits_per_byte": bpb,
                         "change_percent": change, "lower": low, "upper": high, "tokens": sum(x["tokens"] for x in a),
                         "reference_tokens": sum(x["tokens"] for x in b), "changed_tokenization": sum(x["changed"] for x in a)})
            print(cohort, arm, ref, change, low, high, flush=True)
        documents.extend({"cohort": cohort, "name": arm, **row} for arm, values in sets.items() for row in values)
    save_table(root / "summary.csv", rows)
    save_table(root / "per_document.csv", documents)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "seal", "score", "summarize"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    args = parser.parse_args()
    if args.action == "export":
        export(args.plan, args.device)
    elif args.action == "seal":
        seal(args.plan)
    elif args.action == "score":
        if not args.arm:
            parser.error("--arm is required to score one native checkpoint")
        score(args.plan, args.arm, args.device)
    else:
        summarize(args.plan)
