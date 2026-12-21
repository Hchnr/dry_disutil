"""Recheck original common tasks and separately audit WikiText-2 for the one swap artifact."""

import argparse
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from drydistill.eval_report import paired_accuracy, paired_ppl, read_run
from scripts import eval_olmo31_protected_qk_output_swap_formal as formal
from scripts.ifeval_run import sha, verify, write_json
from scripts.score_olmo31_donor_utility import gate, interval

swap = formal.swap
base = formal.base
ROLE = formal.ROLE
REPORT = swap.REPORT / "utility"
LOCK = REPORT / "protocol.json"
RUN = formal.RAW / "utility"
WIKI = Path("data/eval")
read = formal.read


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for path, digest in (p["sources"] | p["reference_outputs"]).items():
            verify(Path(path), digest)
        return p
    prior = base.freeze_utility()
    receipt = read(swap.RECEIPT)
    specialty = formal.freeze()
    verify(swap.RECEIPT, specialty["candidates"][ROLE]["receipt_sha256"])
    verify(swap.ART / "config.json", receipt["config_sha256"])
    verify(swap.ART / "tokenizer.json", receipt["tokenizer_sha256"])
    full_report = base.existing.REPORT / "common" / "uniform_reciprocal"
    full = read(full_report / "protocol.json")
    for k in ("datasets", "scorer", "settings", "gate", "reference_outputs"):
        if prior[k] != full[k]:
            raise ValueError("Original public protocol or dense common protocol differs")
    d97 = read(base.BUILD)
    refs = {
        "d97b": {
            "role": base.NAME,
            "protocol": str(base.UTILITY_LOCK),
            "decision": str(base.UTILITY / "decision.json"),
            "result": str(base.RAW / "utility"),
            "weights": d97["weights_sha256"],
        },
        "full_fused": {
            "role": "uniform_reciprocal",
            "protocol": str(full_report / "protocol.json"),
            "decision": str(full_report / "decision.json"),
            "weights": d97["fused_source_sha256"],
            "result": str(
                Path(full["model_paths"]["uniform_reciprocal"]).parent
                / "common_scores"
                / "uniform_reciprocal"
            ),
        },
    }
    extra = {}
    for ref in refs.values():
        p = read(Path(ref["protocol"]))
        d = read(Path(ref["decision"]))
        verify(Path(ref["protocol"]), d["protocol_sha256"])
        if p["checkpoint_sha256"] != ref["weights"] or d["checkpoint_sha256"] != ref["weights"]:
            raise ValueError("A descriptive reference does not bind the registered entity")
        for task in prior["datasets"]:
            folder = Path(ref["result"]) / task / ref["role"]
            for path, digest in (
                (folder / f"{task}.jsonl", d["raw_sha256"][task][ref["role"]]),
                (folder / "collected.json", d["raw_sha256"][task]["candidate_metadata"]),
            ):
                verify(path, digest)
                extra[str(path)] = digest
    wiki = read(WIKI / "manifest.json")["wiki_test"]
    for file, digest in (
        (WIKI / "wiki_test.jsonl", wiki["sha256"]),
        (WIKI / "cache/wiki_test.parquet", wiki["source_sha256"]),
    ):
        verify(file, digest)
    dense = swap.freeze()["weights"]["dense"]
    wiki_models = {
        "full_fused": dense,
        "d97b": {"path": d97["path"], "sha256": d97["weights_sha256"]},
        ROLE: {"path": str(swap.ART), "sha256": receipt["weights_sha256"]},
    }
    for m in wiki_models.values():
        verify(Path(m["path"]) / "tokenizer.json", receipt["tokenizer_sha256"])
    files = (
        Path(__file__),
        Path(base.common.__file__),
        base.UTILITY_LOCK,
        base.BUILD,
        swap.RECEIPT,
        formal.LOCK,
        swap.ART / "config.json",
        swap.ART / "tokenizer.json",
        WIKI / "manifest.json",
        WIKI / "wiki_test.jsonl",
        WIKI / "cache/wiki_test.parquet",
        *(Path(x[k]) for x in refs.values() for k in ("protocol", "decision")),
        *(Path(m["path"]) / "config.json" for m in wiki_models.values()),
    )
    plan = prior | {
        "sources": prior["sources"] | extra | {str(f): sha(f) for f in files},
        "model_paths": {ROLE: str(swap.ART)},
        "count": receipt["parameters"],
        "frozen_files": {
            ROLE: {
                name: {"path": str(swap.ART / name), "sha256": sha(swap.ART / name)}
                for name in ("config.json", "tokenizer.json")
            }
        },
        "checkpoint_sha256": receipt["weights_sha256"],
        "additional_common_comparators": refs,
        "wiki_test": {
            "task": "wiki_test",
            "data": wiki,
            "models": wiki_models,
            "upper_relative_ppl_percent_vs_full_fused": 2.0,
            "scope": "Supplementary original WikiText-2 test, 60 exact articles. Compare to full fused "
            "with plus 2% paired PPL upper bound, to d97b descriptively. Independent of common "
            "utility and specialty verdicts; no model selection or adjustments.",
        },
        "scope": "Exact original 14,256 common items. Same frozen public base and Code3.1 admission reference, "
        "same paired resampling and score. Compare d97b and full fused independently of original gate.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print("locked swap common + WikiText", sha(LOCK), flush=True)
    return plan


def common(device):
    p = freeze()
    with patch.multiple(base.common, freeze=lambda: p, REPORT=REPORT, RESULT=RUN, LOCK=LOCK, ROLE=ROLE):
        base.common.evaluate(base.common.TASKS, device)
        base.common.report()
    results = {}
    for name, ref in p["additional_common_comparators"].items():
        old = read(Path(ref["protocol"]))
        rng = np.random.default_rng(p["settings"]["seed"])
        scores, draws = {}, []
        for task in base.common.TASKS:
            a, x = gate.checked_runs(p, RUN, ROLE, task)
            b, y = gate.checked_runs(old, Path(ref["result"]), ref["role"], task)
            if a["protocol"] != b["protocol"] or [(r["id"], r["label"]) for r in x] != [
                (r["id"], r["label"]) for r in y
            ]:
                raise ValueError(f"Different exact original questions or scores in {name}/{task}")
            s, t = (np.array([r["correct"] for r in rows], dtype=np.int8) for rows in (x, y))
            v = paired_accuracy(s, t, p["settings"]["paired_bootstrap"], rng)
            item = interval(v, p["gate"]["each_core_task_lower_pp"], float(100 * (s - t).mean()))
            del item["gate"]
            scores[task] = item | {
                "swap_correct": int(s.sum()),
                "reference_correct": int(t.sum()),
                "count": len(s),
            }
            draws.append(v)
        macro = interval(
            np.stack(draws).mean(0),
            p["gate"]["macro_accuracy_lower_pp"],
            float(np.mean([r["delta_pp"] for r in scores.values()])),
        )
        del macro["gate"]
        results[name] = scores | {"macro": macro}
    write_json(
        REPORT / "additional_comparisons.json",
        {
            "protocol_sha256": sha(LOCK),
            "decision_sha256": sha(REPORT / "decision.json"),
            "scope": "Descriptive, against exact earlier physical artifacts.",
            "results": results,
        },
    )
    print("common direct pairing", results, flush=True)


def wiki(device):
    p = freeze()
    details = p["wiki_test"]
    spec = details["models"]
    for m in spec.values():
        verify(Path(m["path"]) / "model.safetensors", m["sha256"])
    task = details["task"]
    out = RUN / task
    cfg = p["settings"]
    subprocess.run(
        [
            sys.executable,
            "scripts/compression_nll.py",
            "--task",
            task,
            "--data",
            str(WIKI),
            "--device",
            device,
            "--context",
            str(cfg["context_length"]),
            "--tokens-per-batch",
            str(cfg["tokens_per_batch"]),
            "--logits-chunk",
            str(cfg["logits_chunk"]),
            "--output",
            str(out),
            "--olmo-layer-rope",
            "--fused",
            "--models",
            *(f"{k}={m['path']}" for k, m in spec.items()),
        ],
        check=True,
    )
    arrays = {}
    meta = {}
    for k in spec:
        args, rows = read_run(out / k)
        if args["data"][task] != details["data"] or args["checkpoint"] != spec[k]["path"]:
            raise ValueError("Mismatch in exact WikiText model or corpus")
        if args["tokenizer_sha256"] != p["frozen_files"][ROLE]["tokenizer.json"]["sha256"]:
            raise ValueError("WikiText token streams are incomparable")
        meta[k], arrays[k] = args, rows[task]
    items = {}
    for k, rows in arrays.items():
        if meta[k]["protocol"] != meta[ROLE]["protocol"] or [(r["id"], r["tokens"]) for r in rows] != [
            (r["id"], r["tokens"]) for r in arrays[ROLE]
        ]:
            raise ValueError("Unpaired WikiText documents or token counts")
        n = sum(r["tokens"] for r in rows)
        nll = sum(r["nll"] for r in rows) / n
        items[k] = {
            "articles": len(rows),
            "tokens": n,
            "nll": nll,
            "ppl": math.exp(nll),
            "raw_sha256": sha(out / k / f"{task}.jsonl"),
            "run_sha256": sha(out / k / "collected.json"),
        }
    comparisons = {}
    for k in ("full_fused", "d97b"):
        rng = np.random.default_rng(cfg["seed"])
        d = 100 * (paired_ppl(arrays[ROLE], arrays[k], cfg["paired_bootstrap"], rng) - 1)
        comparisons[k] = {
            "relative_ppl_percent": 100 * (items[ROLE]["ppl"] / items[k]["ppl"] - 1),
            "paired_95_relative_percent": np.quantile(d, [0.025, 0.975]).tolist(),
        }
    passed = (
        comparisons["full_fused"]["paired_95_relative_percent"][1]
        <= details["upper_relative_ppl_percent_vs_full_fused"]
    )
    write_json(
        REPORT / "wiki_test.json",
        {
            "protocol_sha256": sha(LOCK),
            "scope": details["scope"],
            "models": items,
            "comparisons": comparisons,
            "supplementary_wiki_gate_passed": passed,
        },
    )
    print("WikiText paired", passed, comparisons, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "common", "wiki"))
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        {"common": common, "wiki": wiki}[args.stage](args.device)
