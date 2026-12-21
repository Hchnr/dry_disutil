"""Evaluate the preregistered opposite-rank artifact on the original public utility tasks."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.eval_report import paired_accuracy, paired_ppl
from drydistill.eval_score import sequences
from scripts import compression_nll
from scripts import eval_olmo31_channel_dose_reallocation as experiment
from scripts import report_query_quality_gate as gate
from scripts import score_olmo31_fixed_scalar_common as fixed
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_rebalanced_public_base import matching_inputs

READ = experiment.READ
REPORT, WORK = experiment.REPORT / "common", experiment.WORK / "common"
LOCK = REPORT / "protocol.json"
MODEL = experiment.REVERSE
FIXED = experiment.REFERENCE
BASE = "teacher"
TASKS = fixed.scorer.TASKS
WIKI = "wiki_test"
ALL = (*TASKS, WIKI)
PUBLIC = fixed.scorer.previous.PUBLIC
CANONICAL = fixed.scorer.previous.reference.canonical
BASE_PROTOCOL = CANONICAL.REFERENCE
FIXED_PROTOCOL = fixed.PARENT / FIXED / "protocol.json"
FIXED_RESULTS = fixed.fixed.ART / "common" / FIXED


def load_proof(role, path):
    d = READ(path)
    root = Path(d["path"])
    fields = {}
    for f, k in (("config.json", "config_sha256"), ("tokenizer.json", "tokenizer_sha256"),
                 ("model.safetensors", "weights_sha256")):
        if f != "model.safetensors":
            verify(root / f, d[k])
        fields[f] = {"path": str(root / f), "sha256": d[k]}
    if d["parameters"] != 7298011136 or d["native_tensor_count"] != 355:
        raise ValueError(f"Not the full frozen 7.298B checkpoint: {role}")
    return root, fields


def freeze():
    if LOCK.is_file():
        plan = READ(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    base, common = READ(BASE_PROTOCOL), READ(FIXED_PROTOCOL)
    source = experiment.REPORT / f"{MODEL}.json"
    parent = fixed.fixed.REPORT / f"{FIXED}.json"
    verify(experiment.DESIGN, READ(source)["design_sha256"])
    roots, files = {}, {}
    for role, receipt in ((MODEL, source), (FIXED, parent)):
        roots[role], files[role] = load_proof(role, receipt)
    if common["checkpoint_sha256"] != files[FIXED]["model.safetensors"]["sha256"]:
        raise ValueError("Public fixed fusion and this paired reference differ")
    if base["settings"] != common["settings"] or any(base["datasets"][t] != common["datasets"][t] for t in TASKS):
        raise ValueError("Original fixed and public-base tasks are not matched")
    datasets = {name: base["datasets"][name] for name in ALL}
    for p, digest in (base["scorer"] | common["scorer"]).items():
        verify(Path(p), digest)
    paths = [Path(__file__), BASE_PROTOCOL, FIXED_PROTOCOL, source, parent,
             experiment.DESIGN, fixed.PARENT / FIXED / "decision.json"]
    baseline_count = 0
    fixed_pointer = READ(fixed.PARENT / FIXED / "decision.json")
    verify(FIXED_PROTOCOL, fixed_pointer["protocol_sha256"])
    for t in ALL:
        gate.checked_runs(base, PUBLIC, BASE, t)
        verify(Path(datasets[t]["file"]["path"]), datasets[t]["file"]["sha256"])
        paths.extend((PUBLIC / t / BASE / "collected.json", PUBLIC / t / BASE / f"{t}.jsonl"))
        if t in TASKS:
            _, rows = gate.checked_runs(common, FIXED_RESULTS, FIXED, t)
            baseline_count += len(rows)
            raw = FIXED_RESULTS / t / FIXED / f"{t}.jsonl"
            meta = raw.with_name("collected.json")
            verify(raw, fixed_pointer["raw_sha256"][t][FIXED])
            verify(meta, fixed_pointer["raw_sha256"][t]["candidate_metadata"])
            paths.extend((meta, raw))
    if baseline_count != 14256:
        raise ValueError("Expected all 14,256 fixed common-choice rows")
    settings = base["settings"]
    tok_base = Tokenizer.from_file(base["frozen_files"][BASE]["tokenizer.json"]["path"])
    tok_candidate = Tokenizer.from_file(files[MODEL]["tokenizer.json"]["path"])
    tok_fixed = Tokenizer.from_file(files[FIXED]["tokenizer.json"]["path"])
    matches = {
        r: {t: matching_inputs(Path(datasets[t]["file"]["path"]), (tkr, tok_candidate)) for t in TASKS}
        for r, tkr in ((BASE, tok_base), (FIXED, tok_fixed))
    }
    wiki = [list(sequences(CANONICAL.DATA, WIKI, tok, settings["context_length"])) for tok in
            (tok_base, tok_candidate, tok_fixed)]
    if not wiki[0] == wiki[1] == wiki[2]:
        raise ValueError("WikiText-2 requires identical input windows and target token IDs")
    result = {k: base[k] for k in ("scorer", "settings", "gate")} | {
        "pins": {str(p): sha(p) for p in paths}, "datasets": datasets, "frozen_files": files,
        "model_paths": {r: str(p) for r, p in roots.items()}, "matching_inputs": matches,
        "wiki_windows": len(wiki[0]), "wiki_target_tokens": sum(len(x.targets) for x in wiki[0]),
        "scope": "Frozen original 14,256 common tasks and all 60 WikiText-2 test documents at "
                 "the exact native settings. Fixed fusion choices are archive-paired. Score both "
                 "artifacts freshly on WikiText-2 with verified shared inputs and compare to the "
                 "same archived OLMo Base. No new fitting, reranking or model selection.",
    }
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    write_json(LOCK, result)
    print("utility frozen", LOCK, sha(LOCK), flush=True)
    return result


def run(plan, index):
    device = f"cuda:{index}"
    settings = plan["settings"]
    manifest = READ(CANONICAL.DATA / "manifest.json")
    path = Path("/tmp/dry_disutil_20261218") / f"cuda{index}.lease"
    with path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        native_load = compression_nll.load_checkpoint
        for role, tasks in ((MODEL, ALL), (FIXED, (WIKI,))):
            root = Path(plan["model_paths"][role])
            for f, entry in plan["frozen_files"][role].items():
                verify(root / f, entry["sha256"])
            tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
            net = None

            def load(p, target):
                nonlocal net
                if net is None:
                    net = native_load(p, target)
                    if sum(v.numel() for v in net.parameters()) != 7298011136:
                        raise ValueError("Loaded utility model differs from its physical parameter witness")
                return net

            with patch.object(compression_nll, "load_checkpoint", load):
                for task in tasks:
                    args = SimpleNamespace(output=WORK / task, context=settings["context_length"], device=device,
                                           tokens_per_batch=settings["tokens_per_batch"],
                                           logits_chunk=settings["logits_chunk"], olmo_layer_rope=True, fused=True)
                    prepared = compression_nll.task_inputs(CANONICAL.DATA, task, tokenizer,
                        {"context_length": args.context}, {"tokens_per_batch": args.tokens_per_batch}, None)
                    compression_nll.collect(args, task, manifest[task], sha(root / "tokenizer.json"),
                                            prepared, role, root)
                    gate.checked_runs(plan, WORK, role, task)
                    print("public utility verified", role, task, flush=True)
            del net
            torch.cuda.empty_cache()


def report(plan):
    base, common = READ(BASE_PROTOCOL), READ(FIXED_PROTOCOL)
    results, raw = {}, {}
    limits = plan["gate"]
    reps = plan["settings"]["paired_bootstrap"]
    for role in (BASE, FIXED):
        rng = np.random.default_rng(plan["settings"]["seed"])
        values, draws = {}, []
        for task in ALL:
            a, x = gate.checked_runs(plan, WORK, MODEL, task)
            protocol, folder = (base, PUBLIC) if role == BASE else (
                (plan, WORK) if task == WIKI else (common, FIXED_RESULTS))
            b, y = gate.checked_runs(protocol, folder, role, task)
            if a["data"] != b["data"] or a["protocol"] != b["protocol"] or (
                [(r["id"], r.get("label"), r.get("tokens")) for r in x] !=
                [(r["id"], r.get("label"), r.get("tokens")) for r in y]
            ):
                raise ValueError(f"Original choice/likelihood pairing changed in {role}/{task}")
            if task == WIKI:
                nll_x, nll_y = (sum(r["nll"] for r in o) for o in (x, y))
                n = sum(r["tokens"] for r in x)
                if n != plan["wiki_target_tokens"]:
                    raise ValueError("Wiki target token coverage changed")
                lo, hi = np.quantile(100 * (paired_ppl(x, y, reps, rng) - 1), [.025, .975]).tolist()
                values[task] = {"documents": len(x), "target_tokens": n,
                                "candidate_ppl": float(np.exp(nll_x / n)), "reference_ppl": float(np.exp(nll_y / n)),
                                "ppl_relative_change_pct": float(100 * np.expm1((nll_x - nll_y) / n)),
                                "ci95_pct": [lo, hi], "gate": bool(hi <= limits["wiki_test_ppl_upper_relative_percent"])}
            else:
                student, reference = (np.array([r["correct"] for r in o], dtype=np.int8) for o in (x, y))
                samples = paired_accuracy(student, reference, reps, rng)
                scores = student - reference
                lo, hi = np.quantile(samples, [.025, .975]).tolist()
                values[task] = {"items": len(x), "candidate_correct": int(student.sum()),
                                "reference_correct": int(reference.sum()),
                                "delta_pp": float(100 * scores.mean()), "ci95_pp": [lo, hi],
                                "gains": int((scores > 0).sum()), "losses": int((scores < 0).sum()),
                                "prediction_changes": sum(r["pred"] != q["pred"] for r, q in zip(x, y, strict=True)),
                                "matched_prompt_and_choice_ids": plan["matching_inputs"][role][task],
                                "gate": lo >= limits["each_core_task_lower_pp"]}
                draws.append(samples)
            for r, path in ((MODEL, WORK), (role, folder)):
                for name in (f"{task}.jsonl", "collected.json"):
                    cutoff = path / task / r / name
                    raw[str(cutoff)] = sha(cutoff)
        lo, hi = np.quantile(np.stack(draws).mean(0), [.025, .975]).tolist()
        values["macro"] = {"delta_pp": float(np.mean([values[t]["delta_pp"] for t in TASKS])),
                           "ci95_pp": [lo, hi], "gate": lo >= limits["macro_accuracy_lower_pp"]}
        results[role] = values
    result = {"protocol_sha256": sha(LOCK), "raw_pins": raw, "comparisons": results,
              "original_thresholds": limits, "passed_original_gate": all(x["gate"] for x in results[BASE].values())}
    write_json(REPORT / "comparison.json", result)
    print(result["passed_original_gate"], results, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--gpu", type=int, default=7)
    opts = cli.parse_args()
    torch.set_num_threads(4)
    plan = freeze()
    if opts.stage == "run":
        run(plan, opts.gpu)
    elif opts.stage == "report":
        report(plan)
