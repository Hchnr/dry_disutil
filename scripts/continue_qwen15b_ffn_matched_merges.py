"""Run the unchanged strict and original gates with the matched-merge fresh receipt."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_ffn_matched_merges as continuation
from drydistill.eval_data import sha256
from drydistill.eval_run import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "utility"))
    action = parser.parse_args().action
    trial = continuation.trial
    formal = continuation.formal
    report, strict, fresh = continuation.REPORT, continuation.STRICT, continuation.OUT
    original_prepare = formal.prepare
    sources = (Path(__file__), Path(continuation.__file__), fresh / "decision.json",
               fresh / "protocol.json", fresh / "summary.csv")
    receipt = {"source_sha256": {str(path): sha256(path) for path in sources},
               "scope": "Forward only the frozen matched-merge fresh receipt to the existing strict entry point. "
                        "The earlier invocation stopped while reading an unrelated path before freezing or scoring any strict document. "
                        "Candidate, data, evaluator, precision and gates are the same."}
    receipt_path = strict / "fresh_receipt_binding.json"
    strict.mkdir(exist_ok=True)
    if receipt_path.exists():
        if trial.read(receipt_path) != receipt:
            raise ValueError("The fixed matched-merge strict receipt binding changed")
    else:
        save(receipt_path, receipt)

    def prepare():
        plan, recent, archive = original_prepare()
        plan["source_sha256"][str(receipt_path)] = sha256(receipt_path)
        return plan, recent, archive

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    with patch.object(trial, "anchor", trial.qualified, create=True):
        with patch.object(formal.screen, "OUT", fresh), patch.multiple(formal, trial=trial, REPORT=report, OUT=strict):
            with patch.multiple(formal.gates.evaluator, ARM=trial.ARM, FOUR=trial.qualified.REPORT,
                                REPORT=report, OUT=strict, BASE=continuation.BASE, prepare=prepare, native=formal.model):
                formal.gates.evaluator.run(SimpleNamespace(action=action, work=trial.WORK, report=report, device=trial.DEVICE))


if __name__ == "__main__":
    main()
