"""Apply the original WikiText-2 and public choice gate to the fixed factor artifact."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.eval_report import paired_accuracy, paired_ppl
from drydistill.olmo_shared_qk_residual import load_shared_qk_residual
from scripts import bench_olmo31_action_tail5098_native as native
from scripts import compression_nll
from scripts import export_olmo31_shared_qk_residual as factor
from scripts import report_query_quality_gate as gate
from scripts import score_olmo31_tail5098_action_utility as action
from scripts.ifeval_run import sha, verify

REPORT, WORK = factor.REPORT / "common_utility", factor.WORK / "common_utility"
LOCK = REPORT / "protocol.json"
READ, WRITE = factor.READ, factor.WRITE
BASE, DENSE, LOCAL = "teacher", "dense_same_head_math", factor.ROLE
TASKS = ("wiki_test", *action.REUSE.TASKS)
PUBLIC = action.REUSE.PUBLIC
BASE_PROTOCOL = action.REUSE.reference.canonical.REFERENCE
DATA = action.REUSE.reference.canonical.DATA


def _inventory(spec):
    path = Path(spec["path"])
    return {name: {"path": str(path / name), "sha256": h}
            for name, h in (spec["metadata"] | spec["shards"]).items()}


def freeze():
    official = READ(BASE_PROTOCOL)
    receipt = READ(factor.RECEIPT)
    verify(factor.LOCK, receipt["protocol_sha256"])
    specs = {LOCAL: receipt["models"][factor.ROLE], DENSE: READ(native.LOCK)["models"]["dense"]}
    files = {name: _inventory(model) for name, model in specs.items()}
    for name, digest in official["scorer"].items():
        verify(name, digest)
    pins = {str(p): sha(p) for p in (Path(__file__), BASE_PROTOCOL, native.LOCK, factor.LOCK, factor.RECEIPT)}
    for task in TASKS:
        data = official["datasets"][task]["file"]
        verify(data["path"], data["sha256"])
        gate.checked_runs(official, PUBLIC, BASE, task)
        for name in ("collected.json", f"{task}.jsonl"):
            p = PUBLIC / task / BASE / name
            pins[str(p)] = sha(p)
    token = official["frozen_files"][BASE]["tokenizer.json"]["sha256"]
    if any(m["tokenizer.json"]["sha256"] != token for m in files.values()):
        raise ValueError("Frozen student and dense reference must share the original public tokenizer")
    plan = {k: official[k] for k in ("scorer", "settings", "gate")} | {
        "pins": pins, "datasets": {k: official["datasets"][k] for k in TASKS},
        "frozen_files": files, "model_paths": {r: m["path"] for r, m in specs.items()},
        "parameters": {r: m["parameters"] for r, m in specs.items()},
        "scope": "Exact original public common-base PPL and three choice score settings. Include a fresh "
                 "same-conditions WikiText-2 run of the dense same-output-head Math teacher. The two "
                 "complete BF16 factor files are required; no scored data enter construction.",
    }
    WRITE(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan, role, tasks, gpu):
    device = f"cuda:{gpu}"
    root = Path(plan["model_paths"][role])
    folder = native.ARTIFACT.native.native.official.linear.WORK.parent
    lease_path = folder / f"cuda{gpu}.lease"
    for name, proof in plan["frozen_files"][role].items():
        verify(root / name, proof["sha256"])
    settings = plan["settings"]
    manifest = READ(DATA / "manifest.json")
    path = root / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    loader = load_shared_qk_residual if role == LOCAL else compression_nll.load_checkpoint
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        torch.cuda.set_device(gpu)
        torch.backends.cuda.matmul.allow_tf32 = False
        model = None

        def load(path, target):
            nonlocal model
            if model is None:
                model = loader(path, target)
                if sum(p.numel() for p in model.parameters()) != plan["parameters"][role]:
                    raise ValueError("The full BF16 artifact did not load")
            return model

        with patch.object(compression_nll, "load_checkpoint", load):
            for task in tasks:
                args = SimpleNamespace(
                    output=WORK / task, context=settings["context_length"],
                    tokens_per_batch=settings["tokens_per_batch"], device=device,
                    logits_chunk=settings["logits_chunk"], fused=True, olmo_layer_rope=True,
                )
                inputs = compression_nll.task_inputs(
                    DATA, task, tok, {"context_length": args.context},
                    {"tokens_per_batch": args.tokens_per_batch}, None,
                )
                compression_nll.collect(args, task, manifest[task], sha(path), inputs, role, root)


def contrast(plan, candidate, baseline, task, rng):
    cm, c = candidate
    bm, b = baseline
    if (cm["protocol"] != bm["protocol"] or cm["data"] != bm["data"] or
            [(r["id"], r.get("label"), r.get("tokens")) for r in c] !=
            [(r["id"], r.get("label"), r.get("tokens")) for r in b]):
        raise ValueError(f"Non-identical frozen score inputs for {task}")
    reps = plan["settings"]["paired_bootstrap"]
    if task == "wiki_test":
        draws = 100 * (paired_ppl(c, b, reps, rng) - 1)
        count = sum(r["tokens"] for r in b)
        student, teacher = (float(np.exp(sum(r["nll"] for r in seq) / count)) for seq in (c, b))
        return {"documents": len(c), "target_tokens": count, "student_ppl": student, "base_ppl": teacher,
                "relative_change_pct": 100 * (student / teacher - 1),
                "ci95_pct": np.quantile(draws, [.025, .975]).tolist()}, draws
    x, y = (np.array([r["correct"] for r in seq], dtype=int) for seq in (c, b))
    draws = paired_accuracy(x, y, reps, rng)
    return {"items": len(x), "student_pct": float(100 * x.mean()), "base_pct": float(100 * y.mean()),
            "delta_pp": float(100 * (x - y).mean()), "ci95_pp": np.quantile(draws, [.025, .975]).tolist(),
            "gains": int(((x - y) > 0).sum()), "losses": int(((x - y) < 0).sum())}, draws


def report(plan):
    common = READ(BASE_PROTOCOL)
    action_plan = READ(action.LOCK)
    rng = np.random.default_rng(plan["settings"]["seed"])
    records = {}
    for r, cfg, folder, tasks in (
        (BASE, common, PUBLIC, TASKS), (LOCAL, plan, WORK, TASKS),
        (DENSE, plan, WORK, TASKS[:1]), (action.ROLE, action_plan, action.WORK, TASKS[1:]),
    ):
        records[r] = {task: gate.checked_runs(cfg, folder, r, task) for task in tasks}
    outputs = {}
    for ref, rows in records.items():
        if ref == LOCAL:
            continue
        by_task, draws = {}, []
        for task, data in rows.items():
            result, sample = contrast(plan, records[LOCAL][task], data, task, rng)
            by_task[task] = result
            if task != "wiki_test":
                draws.append(sample)
        if draws:
            by_task["macro"] = {
                "delta_pp": float(np.mean([by_task[t]["delta_pp"] for t in TASKS[1:]])),
                "ci95_pp": np.quantile(np.stack(draws).mean(0), [.025, .975]).tolist(),
            }
        outputs[ref] = by_task
    score = outputs[BASE]
    thresholds = plan["gate"]
    flags = {
        "ppl": score["wiki_test"]["ci95_pct"][1] <= thresholds["wiki_test_ppl_upper_relative_percent"],
        "macro": score["macro"]["ci95_pp"][0] >= thresholds["macro_accuracy_lower_pp"],
        "each": all(score[t]["ci95_pp"][0] >= thresholds["each_core_task_lower_pp"] for t in TASKS[1:]),
    }
    WRITE(REPORT / "comparison.json", {"protocol_sha256": sha(LOCK), "comparisons": outputs,
                                      "pass_individual_public_gates": flags,
                                      "passed_all_public_gates": all(flags.values())})
    print(outputs, flags, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    sub.add_parser("report")
    p = sub.add_parser("run")
    p.add_argument("role", choices=(LOCAL, DENSE))
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--tasks", nargs="+", choices=TASKS)
    args = cli.parse_args()
    torch.set_num_threads(4)
    plan = freeze()
    if args.stage == "run":
        run(plan, args.role, args.tasks or (TASKS if args.role == LOCAL else TASKS[:1]), args.gpu)
    elif args.stage == "report":
        report(plan)
    else:
        print(LOCK, sha(LOCK), flush=True)
