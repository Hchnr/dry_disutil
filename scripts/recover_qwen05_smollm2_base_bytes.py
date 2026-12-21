"""Move the Qwen visible base-byte check after the immutable plan's ID fill."""
import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_qwen05_smollm2_tokenizer_mapping as trial
from scripts.ifeval_run import sha, verify


def run(index):
    p = trial.read(trial.LOCK)
    original = trial.WORK / "original_runner.py"
    fixed = Path(trial.__file__)
    original_digest = None
    for name, digest in p["sources"].items():
        if Path(name).resolve() == fixed.resolve():
            verify(original, digest)
            original_digest = digest
        else:
            verify(Path(name), digest)
    if original_digest is None:
        raise ValueError("The archived runner must appear in the primary lock")
    trial.seal(trial.ROOT / "runtime_basefill.json",
               {"protocol_sha256": sha(trial.LOCK), "original_runner_sha256": original_digest,
                "corrected_source_sha256": sha(fixed), "wrapper_sha256": sha(Path(__file__)), "first_run_exec": 6408,
                "correction": "Check all 256 original Qwen base-byte IDs after the already frozen sorted native-ID fill. "
                              "The SmolLM2 exact byte intersection lacks 21 of those singleton-byte IDs. "
                              "Models, fit-free mapping equations, data, arms and scoring are unchanged. "
                              "The first run ended before any model export or scoring."})
    with patch.object(trial, "freeze", return_value=p):
        trial.run(index)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--gpu", type=int, default=5)
    cfg = args.parse_args()
    torch.set_num_threads(4)
    run(cfg.gpu)
