"""Check the untouched Math-delta-only entity on both full project specialty tasks."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation import FORMAL
from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_donor_only as donor
from scripts import eval_olmo31_topology_formal as original
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

REPORT = donor.REPORT / "formal"
LOCK = REPORT / "protocol.json"
RUN = donor.RUN / "formal"
ROLE = donor.NAME


def freeze():
    previous = original.freeze()
    donor.freeze()
    built = read_json(donor.RECEIPT)
    verify(donor.LOCK, built["protocol_sha256"])
    if built["parameters"] != 7_298_011_136 or Path(built["path"]) != donor.ART / ROLE:
        raise ValueError("This diagnostic is defined for the registered stock-size donor checkpoint")
    target = Path(built["path"])
    verify(target / "config.json", built["native_config_sha256"])
    verify(target / "tokenizer.json", built["tokenizer_sha256"])
    _, prompt_sha, cases = original.prompt_batches(previous["settings"], previous["expected_ids"])
    tok = Tokenizer.from_file(str(target / "tokenizer.json"))
    if prompt_sha != previous["prompt_sha256"] or any(
        ids != tok.encode(text, add_special_tokens=False).ids for _, ids, _, text in cases
    ):
        raise ValueError("The donor tokenizer changes the official prompt sequence")
    proof = {
        "sources": {str(p): sha(p) for p in (Path(__file__), donor.LOCK, donor.RECEIPT, donor.REPORT / "scores.json",
                                            original.LOCK, Path(original.__file__))},
        "controls": {role: previous["controls"][role] for role in ("code31", "math")},
        "candidates": {ROLE: {"receipt_sha256": sha(donor.RECEIPT), "weights_sha256": built["weights_sha256"],
                              "config_sha256": built["native_config_sha256"]}},
        "parameters": built["parameters"], "settings": previous["settings"], "expected_ids": previous["expected_ids"],
        "prompt_sha256": prompt_sha, "bootstrap": previous["bootstrap"],
        "scope": "Full original project diagnostic of an already constructed stock-size checkpoint. "
                 "The earlier reused 60-prompt diagnostic did not establish superiority and is retained. "
                 "Primary uses raw GSM8K and executable HumanEval equally, against the maximum paired teacher draw.",
    }
    return donor.sweep.topology.budget.energy.previous.seal(LOCK, proof)


def run(device):
    locked = freeze()
    with patch.multiple(original, RUN=RUN, LOCK=LOCK, freeze=lambda: locked), patch.object(original.transfer, "ART", donor.ART):
        original.run(ROLE, device)


def report():
    plan = freeze()
    results = {}
    for role, refs in plan["controls"].items():
        for path, digest in refs.items():
            verify(Path(path), digest)
        raw = next(Path(path) for path in refs if path.endswith("formal.jsonl"))
        results[role] = [json.loads(line) for line in raw.read_text().splitlines()]
    path = RUN / f"{ROLE}.json"
    raw = read_json(path)
    verify(LOCK, raw["protocol_sha256"])
    verify(donor.RECEIPT, raw["checkpoint_sha256"])
    results[ROLE] = raw["rows"]
    expected = {(task, i) for task, ids in plan["expected_ids"].items() for i in ids}
    indexed = {}
    for role, rows in results.items():
        indexed[role] = {(r["task"], r["id"]): r for r in rows}
        if set(indexed[role]) != expected or len(rows) != len(expected):
            raise ValueError(f"Unexpected prompt coverage for {role}")
    roles = list(indexed)
    scores = {}
    for mode in ("raw", "completed"):
        measures = {
            task: np.array([[r[task, i]["correct"] and (task != "gsm8k" or mode == "raw"
                             or r[task, i]["finish"] != "length") for i in plan["expected_ids"][task]]
                            for r in indexed.values()], dtype=float)
            for task in FORMAL
        }
        point, draws = bootstrap(measures, *plan["bootstrap"])
        scores[mode] = {"counts": {k: dict(zip(roles, map(int, v.sum(1)), strict=True)) for k, v in measures.items()},
                        "vs_teacher": {role: {k: paired(v[-1] - v[i], draws[k][-1] - draws[k][i])
                                              for k, v in point.items()} for i, role in enumerate(roles[:-1])},
                        "vs_strongest": {k: paired(v[-1] - v[:-1].max(), draws[k][-1] - draws[k][:-1].max(axis=0))
                                         for k, v in point.items()}}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "rows_sha256": sha(path),
                                       "preflight": raw["verification"], "scores": scores})
    print(scores, flush=True)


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
