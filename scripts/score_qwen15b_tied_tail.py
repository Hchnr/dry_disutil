"""Test exact reserved-row deduplication against omission at the same Qwen2 budget."""

import argparse
import gc
import json
import math
import shutil
from pathlib import Path

import torch
from compression_nll import fingerprint, load_checkpoint
from report_query_frontier import relative, save as save_csv
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_gqa_value import hash_weight, verified_data
from tokenizers import Tokenizer
from transformers import AutoTokenizer, GenerationConfig

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.qwen_tied_tail import restore_logical_vocabulary

REFERENCE = Path("reports/query_compact/qwen15b_gqa_value/plan.json")
REPORT = Path("reports/query_compact/qwen15b_tied_tail")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_tied_tail")
ARMS = ("logical", "omit")
EMBED = "model.embed_tokens.weight"


def read(path):
    return json.loads(path.read_text())


def freeze(args):
    baseline = read(REFERENCE)
    source = Path(baseline["source"])
    config = read(source / "config.json")
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    native_tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    represented = set(tokenizer.get_vocab().values())
    prefix, original = len(represented), config["vocab_size"]
    specials = set(native_tokenizer.all_special_ids)
    for metadata in (config, read(source / "generation_config.json")):
        for key in ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id"):
            current = metadata.get(key)
            if current is not None:
                specials.update(current if isinstance(current, list) else [current])
    if (config["model_type"] != "qwen2" or not config["tie_word_embeddings"] or original <= prefix
            or represented != set(range(prefix)) or set(native_tokenizer.get_vocab().values()) != represented
            or not specials.issubset(represented)):
        raise ValueError("Expected only a contiguous reserved tail outside the full native tokenizer")
    with safe_open(source / "model.safetensors", framework="pt") as weights:
        reserved = weights.get_slice(EMBED)[prefix:, :]
    bits = reserved.view(torch.int16)
    prototypes, inverse, occurrences = torch.unique(bits, dim=0, return_inverse=True, return_counts=True)
    if prototypes.size(0) >= reserved.size(0) or not prototypes[inverse].equal(bits):
        raise ValueError("Expected genuinely identical BF16 rows in the reserved tail")
    physical = prefix + prototypes.size(0)
    saved = (original - physical) * reserved.size(1)
    code = (f"scripts/{Path(__file__).name}", "scripts/compression_nll.py", "scripts/score_qwen15b_gqa_value.py",
            "scripts/report_query_frontier.py", "src/drydistill/qwen_tied_tail.py", "src/drydistill/eval_data.py",
            "src/drydistill/eval_score.py", "src/drydistill/eval_run.py", "src/drydistill/eval_report.py")
    return {
        "source": str(source), "source_revision": baseline["source_revision"], "source_sha256": baseline["source_sha256"],
        "cohort_plan_sha256": sha256(REFERENCE), "work": str(args.work), "device": args.device,
        "teacher_parameters": baseline["teacher_parameters"], "parameters": baseline["teacher_parameters"] - saved,
        "saved_parameters": saved, "encoded_size": prefix, "logical_size": original, "physical_size": physical,
        "original_reserved_rows": original - prefix, "physical_reserved_prototypes": prototypes.size(0),
        "all_special_ids": sorted(specials), "tail_to_prototype": inverse.tolist(),
        "prototype_multiplicity": occurrences.tolist(), "arms": list(ARMS),
        "rule": "only bit-identical BF16 reserved rows outside the native token ID set",
        "logical": "restore all original input IDs and output logits using exact shared-row indices",
        "omit": "same physical checkpoint, using one output per prototype with no logical expansion",
        "calibration_tokens": 0, "teacher_forward_passes_for_construction": 0, "backward_steps": 0,
        **{key: baseline[key] for key in ("development", "independent", "window", "bootstrap", "paired_ratio_upper")},
        "code_sha256": {name: sha256(name) for name in code},
    }


@torch.inference_mode()
def export(plan, plan_path, target):
    source = Path(plan["source"])
    state = load_file(source / "model.safetensors")
    original = state[EMBED]
    prefix = plan["encoded_size"]
    reserved = original[prefix:]
    inverse = torch.tensor(plan["tail_to_prototype"])
    first = [int(torch.where(inverse == prototype)[0][0]) for prototype in range(plan["physical_reserved_prototypes"])]
    prototypes = reserved[first]
    if original.dtype != torch.bfloat16 or not prototypes[inverse].view(torch.int16).equal(reserved.view(torch.int16)):
        raise ValueError("The physical prototype map cannot reconstruct the source embedding weights")
    state[EMBED] = torch.cat((original[:prefix], prototypes))
    config = {**read(source / "config.json"), "vocab_size": plan["physical_size"]}
    target.mkdir(exist_ok=True)
    save(target / "config.json", config)
    for name in ("tokenizer.json", "generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        shutil.copyfile(source / name, target / name)
    checkpoint = target / "model.safetensors"
    pending = checkpoint.with_suffix(".partial")
    save_file(state, pending, metadata={"format": "pt"})
    pending.replace(checkpoint)
    with safe_open(checkpoint, framework="pt") as physical:
        if sum(math.prod(physical.get_slice(key).get_shape()) for key in physical.keys()) != plan["parameters"]:
            raise ValueError("Wrong physical parameter count")
        if set(physical.keys()) != set(state) or "lm_head.weight" in physical.keys():
            raise ValueError("Unexpected physical tensor or untied vocabulary")
        if any(not state[key].equal(physical.get_tensor(key)) for key in state):
            raise ValueError("Saved weight changed after export")
    norms = reserved.float().norm(dim=1)
    save(target / "mapping.json", {**{key: plan[key] for key in ("encoded_size", "logical_size", "physical_size",
           "tail_to_prototype", "parameters", "prototype_multiplicity")}, "plan_sha256": sha256(plan_path),
         "unchanged_non_vocabulary_tensors": len(state) - 1, "reserved_row_norm_min": float(norms.min()),
         "reserved_row_norm_max": float(norms.max()), "model_sha256": hash_weight(checkpoint)})
    print("Qwen tied-vocabulary export", plan["parameters"], flush=True)


def candidate(target, device, arm):
    model = load_checkpoint(target, device)
    return restore_logical_vocabulary(model, target) if arm == "logical" else model


@torch.inference_mode()
def probe(plan, target, args):
    source = Path(plan["source"])
    teacher = load_checkpoint(source, args.device)
    student = candidate(target, args.device, "logical")
    if (student.get_input_embeddings().weight is not student.lm_head.weight
            or sum(p.numel() for p in student.parameters()) != plan["parameters"]):
        raise ValueError("Native reload lost the physical weight tie or parameter count")
    tail_ids = torch.arange(plan["encoded_size"], plan["logical_size"], device=args.device)
    allowed = torch.arange(17, device=args.device) + 87
    ids = torch.stack((allowed, torch.cat((allowed[:14], tail_ids[[0, 17, -1]]))))
    mask = torch.ones_like(ids)
    expected = teacher(ids, attention_mask=mask, use_cache=False).logits.float()
    actual = student(ids, attention_mask=mask, use_cache=False).logits.float()
    if expected.shape != actual.shape or not torch.equal(teacher.get_input_embeddings()(tail_ids), student.get_input_embeddings()(tail_ids)):
        raise ValueError("Lost original input rows or output columns")
    torch.testing.assert_close(expected, actual, rtol=0, atol=0.125)
    settings = GenerationConfig(max_new_tokens=16, do_sample=False, pad_token_id=151643, eos_token_id=151643)
    a = teacher.generate(ids, attention_mask=mask, generation_config=settings)
    b = student.generate(ids, attention_mask=mask, generation_config=settings)
    save(args.report / "native_probe.json", {"original_tail_input_rows_exact": tail_ids.numel(),
         "logical_logits": actual.size(-1), "max_logit_delta": float((expected - actual).abs().max()),
         "relative_l2_logit_delta": float((expected - actual).norm()/expected.norm()),
         "identical_logits": bool(expected.equal(actual)), "identical_greedy_ids": bool(a.equal(b)),
         "greedy_generated_ids": a.size(-1) - ids.size(-1), "greedy_prompts": ids.size(0)})
    print("Qwen tied-vocabulary native probe", float((expected - actual).abs().max()), bool(a.equal(b)), flush=True)


@torch.inference_mode()
def score(args, plan, stage, target, arms):
    output = args.report / stage
    output.mkdir(exist_ok=True)
    source = Path(plan["source"])
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    specs, protocol = plan[stage], plan["window"]
    folders = {label: {} for label in specs}
    for arm in ("teacher", *arms):
        if arm == "teacher" and stage == "development":
            for label, spec in specs.items():
                path = Path(spec["teacher_cache"])
                if any(sha256(path / name) != digest for name, digest in spec["teacher_files"].items()):
                    raise ValueError("Changed reused official Qwen development scores")
                folders[label][arm] = path
            continue
        model_path = source if arm == "teacher" else target
        model = load_checkpoint(source, args.device) if arm == "teacher" else candidate(target, args.device, arm)
        for label, spec in specs.items():
            task, corpus = spec["task"], verified_data(spec)
            folder = args.work / "raw" / stage / label / arm
            folders[label][arm] = folder
            marker = folder / "collected.json"
            settings = {"context_length": protocol["context"], "tokens_per_batch": protocol["tokens_per_batch"]}
            metadata = {"alias": arm, "checkpoint": str(model_path), "source_hashes": fingerprint(model_path),
                         "parameters": sum(p.numel() for p in model.parameters()), "limit": None,
                         "tokenizer_sha256": plan["source_sha256"]["tokenizer.json"], "data": {task: corpus},
                         "protocol": {"task": task, **settings, "logits_chunk": protocol["logits_chunk"],
                                      "fused_cross_entropy": protocol["fused"], "precision": "bfloat16",
                                      "scorer": sha256("src/drydistill/eval_score.py")}}
            if marker.exists():
                previous, _ = read_run(folder)
                if any(previous[key] != value for key, value in metadata.items()):
                    raise ValueError(f"Changed native cached inputs for {stage}/{label}/{arm}")
                continue
            prepared = task_inputs(Path(spec["data"]), task, tokenizer, settings, settings, None)
            rows = score_task(model, prepared, protocol["logits_chunk"], protocol["fused"])
            if len(rows) != spec["documents"]:
                raise ValueError("Incomplete original paired Qwen corpus")
            folder.mkdir(parents=True, exist_ok=True)
            raw = folder / f"{task}.jsonl"
            save(raw, rows, lines=True)
            save(marker, {**metadata, "tasks": {task: {"items": len(rows), "sha256": sha256(raw)}}})
            print("Qwen tied-vocabulary", stage, label, arm, len(rows), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary, documents, pairs = [], [], []
    for label, modes in folders.items():
        task = specs[label]["task"]
        loaded = {arm: read_run(path) for arm, path in modes.items()}
        ref, original = loaded["teacher"]
        teacher = original[task]
        scores = {}
        for arm, (meta, tasks) in loaded.items():
            rows = scores[arm] = tasks[task]
            count = plan["teacher_parameters" if arm == "teacher" else "parameters"]
            if (meta["parameters"] != count or any(meta[key] != ref[key] for key in ("data", "tokenizer_sha256", "protocol"))
                    or [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in teacher]):
                raise ValueError(f"Unpaired {stage}/{label}/{arm}")
            ppl, delta, lo, hi = relative(rows, teacher)
            summary.append({"cohort": label, "arm": arm, "documents": len(rows), "tokens": sum(r["tokens"] for r in rows),
                            "parameters": count, "ppl": ppl, "relative_percent": delta, "lower": lo, "upper": hi})
        if set(ARMS) == set(arms):
            _, delta, lo, hi = relative(scores["omit"], scores["logical"])
            pairs.append({"cohort": label, "omit_relative_to_logical_percent": delta, "lower": lo, "upper": hi})
        for i, item in enumerate(teacher):
            documents.append({"cohort": label, "id": item["id"], "tokens": item["tokens"],
                              **{f"{arm}_nll": rows[i]["nll"] for arm, rows in scores.items()}})
    save_csv(output / "summary.csv", summary)
    save_csv(output / "per_document.csv", documents)
    if pairs:
        save_csv(output / "paired_same_budget.csv", pairs)
    upper = {arm: max(r["upper"] for r in summary if r["arm"] == arm) for arm in arms}
    cutoff = 100 * (plan["paired_ratio_upper"] - 1)
    passed = [arm for arm in arms if upper[arm] <= cutoff]
    save(output / "decision.json", {"tested": list(arms), "passed": passed, "largest_upper_percent": upper,
         "upper_percent_limit": cutoff, "summary_sha256": sha256(output / "summary.csv"),
         "per_document_sha256": sha256(output / "per_document.csv")})
    print("Qwen tied-vocabulary stage", stage, passed, upper, flush=True)
    return passed


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.report / "plan.json"
    plan = freeze(args)
    if path.exists() and read(path) != plan:
        raise ValueError("Changed already-frozen Qwen tied vocabulary experiment")
    if not path.exists():
        save(path, plan)
    if args.freeze_only:
        return
    source = Path(plan["source"])
    if any(hash_weight(source / name) != digest for name, digest in plan["source_sha256"].items()):
        raise ValueError("The frozen official Qwen source changed")
    target = args.work / "model"
    mapping = target / "mapping.json"
    if not mapping.exists():
        export(plan, path, target)
    receipt = read(mapping)
    if receipt["plan_sha256"] != sha256(path) or hash_weight(target / "model.safetensors") != receipt["model_sha256"]:
        raise ValueError("Changed physically compact exact tail artifact")
    save(args.report / "construction.json", {**receipt, "mapping_sha256": sha256(mapping),
         "config_sha256": sha256(target / "config.json"), "tokenizer_sha256": sha256(target / "tokenizer.json")})
    probe(plan, target, args)
    passed = score(args, plan, "development", target, ARMS)
    if passed:
        score(args, plan, "independent", target, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:6",), default="cuda:6")
    parser.add_argument("--freeze-only", action="store_true")
    run(parser.parse_args())
