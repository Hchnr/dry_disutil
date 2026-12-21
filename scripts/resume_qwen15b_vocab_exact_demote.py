"""Resume the locked demotion protocol with the official full C4 input context."""

from pathlib import Path
from unittest.mock import patch

import torch

import score_qwen15b_vocab_exact_demote as scoring
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from score_qwen15b_vocab_subspace import read


def run():
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    gate = scoring.registration()
    path = scoring.OUT / "protocol.json"
    plan, cases = scoring.restore(read(path), gate)
    original = scoring.factorial.packed_history.WINDOWS
    save(scoring.OUT / "full_c4_input_replay.json", {
        "source_sha256": sha256(Path(__file__)), "same_frozen_protocol_sha256": sha256(path),
        "scope": "The generic historical role adapter interpreted c4_ordinary as 512-token language windows. "
                 "Use the official archived 2048-token C4 input boundary used to freeze this exact cohort. "
                 "No candidate weights, texts, official causal labels, full-vocabulary score or gate changed. "
                 "The first attempt wrote no score file."
    })
    with patch.object(scoring.factorial.packed_history, "WINDOWS", lambda role: 2048 if role == "c4_ordinary" else original(role)):
        scoring.run(plan, cases)


if __name__ == "__main__":
    run()
