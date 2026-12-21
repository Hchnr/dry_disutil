"""Retest predictive OLMo with both graph stages and matched dense optimization."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from bench_olmo_vocab_tail_parent_graph import LOCK as DECODE_LOCK
from bench_olmo_vocab_tail_parent_graph import OUT as DECODE_ROOT
from bench_olmo_vocab_tail_parent_graph import RESULT as DECODE_RESULT
from bench_olmo_vocab_tail_parent_graph import SOURCE as FUSED_LOCK
from bench_olmo_vocab_tail_parent_graph import cases
from eval_olmo_vocab_tail_parent_metric import LOCK as RESPONSE_LOCK
from eval_olmo_vocab_tail_sides import read, seal, verify

from drydistill.eval_data import sha256
from drydistill.olmo_vocab_parent import load_parent_vocab
from drydistill.olmo_vocab_parent_runtime import SingleTokenParentResidualInput
from scripts import bench_olmo_vocab_tail_embedded_prefill as harness

ROOT = DECODE_ROOT.with_name("matched_prefill")
LOCK, RESULT = ROOT / "protocol.json", ROOT / "result.json"


def freeze():
    decode, prior = read(DECODE_LOCK), read(DECODE_RESULT)
    if prior["protocol_sha256"] != sha256(DECODE_LOCK) or not all(row["qualified"] for row in prior["cases"].values()):
        raise ValueError("Expected accepted own-weight native versus decode graph checks")
    pool = read(RESPONSE_LOCK)
    pins = (
        Path(__file__), Path(harness.__file__), DECODE_LOCK, DECODE_RESULT, RESPONSE_LOCK, FUSED_LOCK, harness.LOCK,
        Path("src/drydistill/olmo3_embedded_prefill_graph.py"),
        Path("src/drydistill/olmo_vocab_parent_runtime.py"),
    )
    entries = cases(pool, (decode, read(FUSED_LOCK), read(harness.LOCK)))
    ROOT.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {
        "teacher": decode["weights"]["teacher"],
        "student": decode["weights"]["parent"],
        "steps_including_first": decode["steps"] + 1,
        "bootstrap": decode["bootstrap"], "warmup": 2,
        "cases": entries, "orders": [list(order) for order in harness.ORDERS],
        "pins": {str(v): sha256(v) for v in pins},
        "method": "Compare native-to-graph prefill for each weight. Decode always uses the accepted native-mask "
                  "entire continuation graph. Match opt-in two-graph arms on one device and new actual documents "
                  "with at least one predictive token in each forced suffix. Replay from a distinct seed.",
        "precision": "Require identical BF16 logits, first and subsequent IDs, prefill and continuation cache for "
                     "every original, foreign and reentered free trajectory.",
        "latency_gate": "Each matched full-request 95% upper bound at most +5% relative to dense.",
    })


def locked():
    plan = read(LOCK)
    for path, checksum in plan["pins"].items():
        verify(Path(path), checksum)
    return plan


def run(device):
    with patch.multiple(
        harness, LOCK=LOCK, OUT=RESULT, freeze=locked,
        load_vocab_tail=load_parent_vocab, SingleTokenSubspaceInput=SingleTokenParentResidualInput,
    ):
        harness.run(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(torch.device(args.device))
