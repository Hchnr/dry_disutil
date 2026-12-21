"""Evaluate the frozen 2,048-position activation control on both full tasks."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation import FORMAL
from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_topology_formal as original
from scripts import score_olmo31_activation_ffn128 as activation
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

REPORT = activation.REPORT / "formal"
LOCK = REPORT / "protocol.json"
RUN = activation.WORK / "formal"
RECEIPT = activation.REPORT / "construction.json"
ROLE = activation.ALIAS


def freeze():
    previous = original.freeze()
    prior_scores = read_json(original.REPORT / "scores.json")
    verify(original.LOCK, prior_scores["protocol_sha256"])
    built = read_json(RECEIPT)
    verify(activation.REPORT / "protocol.json", built["protocol_sha256"])
    if Path(built["model"]) != activation.MODEL or built["parameters"] != previous["parameters"]:
        raise ValueError("The activation checkpoint does not match the frozen physical budget")
    for key, file in (("config", "config.json"), ("tokenizer", "tokenizer.json")):
        verify(activation.MODEL / file, built[f"{key}_sha256"])
    _, prompt_sha, cases = original.prompt_batches(previous["settings"], previous["expected_ids"])
    tok = Tokenizer.from_file(str(activation.MODEL / "tokenizer.json"))
    if (prompt_sha != previous["prompt_sha256"]
            or any(tok.encode(text, add_special_tokens=False).ids != ids for _, ids, _, text in cases)):
        raise ValueError("The activation checkpoint changes official prompt tokens")
    controls = {}
    for name in ("code31_transfer", "code31_rescore"):
        path = original.RUN / f"{name}.json"
        verify(path, prior_scores["students"][name]["rows_sha256"])
        controls[name] = {"path": str(path), "sha256": sha(path)}
    proof = {
        "sources": {str(p): sha(p) for p in (Path(__file__), Path(original.__file__), original.LOCK,
                                            original.REPORT / "scores.json", RECEIPT,
                                            activation.REPORT / "protocol.json")},
        "parameters": previous["parameters"], "expected_ids": previous["expected_ids"],
        "settings": previous["settings"], "bootstrap": previous["bootstrap"],
        "prompt_sha256": prompt_sha, "previous_candidates": controls,
        "controls": {"code31": previous["controls"]["code31"]},
        "candidates": {ROLE: {"receipt_sha256": sha(RECEIPT), "weights_sha256": built["model_sha256"],
                              "config_sha256": built["config_sha256"]}},
        "scope": "Full original diagnostics of the previously locked physical activation-energy control. "
                 "Keep the original project primary and completed-math sensitivity analysis.",
    }
    return activation.transfer.budget.energy.previous.seal(LOCK, proof)


def run(device):
    lock = freeze()
    # Bind the preregistered run to the exact shared inference and scoring implementation.
    with patch.multiple(original, RUN=RUN, LOCK=LOCK, freeze=lambda: lock):
        original.run(ROLE, device)


def report():
    frozen = freeze()
    records = {}
    files = frozen["controls"]["code31"]
    for file, digest in files.items():
        verify(Path(file), digest)
    raw = next(Path(file) for file in files if file.endswith("formal.jsonl"))
    records["code31"] = [json.loads(line) for line in raw.read_text().splitlines()]
    for role, ref in frozen["previous_candidates"].items():
        path = Path(ref["path"])
        verify(path, ref["sha256"])
        records[role] = read_json(path)["rows"]
    output = RUN / f"{ROLE}.json"
    scored = read_json(output)
    verify(LOCK, scored["protocol_sha256"])
    verify(RECEIPT, scored["checkpoint_sha256"])
    records[ROLE] = scored["rows"]
    names = list(records)
    ids = frozen["expected_ids"]
    expected = {(task, i) for task in FORMAL for i in ids[task]}
    matched = []
    for name, rows in records.items():
        lookup = {(r["task"], r["id"]): r for r in rows}
        if len(rows) != len(expected) or set(lookup) != expected:
            raise ValueError(f"Unexpected prompts for {name}")
        matched.append(lookup)
    summary = {}
    for complete in (False, True):
        metrics = {
            task: np.asarray([[r[task, i]["correct"]
                              and (task != "gsm8k" or not complete or r[task, i]["finish"] != "length")
                               for i in ids[task]] for r in matched], dtype=float)
            for task in FORMAL
        }
        means, draws = bootstrap(metrics, *frozen["bootstrap"])
        contrasts = {role: {m: paired(row[-1] - row[i], draws[m][-1] - draws[m][i]) for m, row in means.items()}
                     for i, role in enumerate(names[:-1])}
        summary["completed" if complete else "raw"] = {
            "counts": {m: dict(zip(names, map(int, v.sum(1)), strict=True)) for m, v in metrics.items()},
            "activation_minus_control": contrasts,
        }
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "rows_sha256": sha(output),
                                       "verification": scored["verification"], "scores": summary})
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "run":
        run(args.device)
    else:
        report()
