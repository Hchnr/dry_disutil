"""Verify the fixed anchor on the already pinned, non-scoring native canaries."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_teacher_skew_independent as trial
from scripts import recover_olmo31_answer_boundary_preflight as native
from scripts.ifeval_run import sha, write_json

LOCK = trial.REPORT / "fixed_masked_native_recovery.json"
Decoder = trial.math.Decoder


def prepare():
    suite = trial.checked()
    cases = trial.READ(trial.CODE_DIR / "protocol.json")
    expected = {
        "evaluation_protocol_sha256": sha(trial.LOCK), "math_protocol_sha256": sha(trial.MATH_DIR / "protocol.json"),
        "registry_sha256": sha(trial.MATH_DIR / "checkpoints.json"), "source_sha256": sha(Path(__file__)),
        "previous_native_probe_code_sha256": sha(Path(native.__file__)),
        "non_scoring_canaries": cases["smoke_inputs"], "maximum_near_tie_gap": 0.125,
        "role": "fixed_masked", "case_count": suite["math"],
        "rule": "The original first-row shortened probe aborted before generating any scored Math result. "
                "Reproduce the mismatch and require the established same-cache gap check. Require a matching "
                "probe among the already frozen non-scoring canaries. All 128 scoring prompts, native "
                "Flash decode, EOS, model artifact, and budgets remain unchanged.",
    }
    if LOCK.exists():
        if trial.READ(LOCK) != expected:
            raise ValueError("The native recovery source changed")
    else:
        write_json(LOCK, expected)
    return expected


class RecoveredDecoder(Decoder):
    def verify(self, prompt):
        ref = Decoder.verify(self, prompt)
        if all(ref["top1"]):
            return ref
        recovery = trial.READ(LOCK)
        disagreement = native.disagreement(self, prompt)
        if not disagreement or any(max(r["flash_gap"], r["sdpa_gap"]) > recovery["maximum_near_tie_gap"]
                                   for r in disagreement):
            raise ValueError(f"The original diagnostic exceeded the locked near-tie band: {disagreement}")
        probes = []
        for ids in recovery["non_scoring_canaries"]:
            proof = Decoder.verify(self, ids)
            probes.append(proof)
            if all(proof["top1"]):
                return {"top1": proof["top1"], "original_probe": ref, "near_ties": disagreement,
                        "non_scoring_probes": probes, "recovery_sha256": sha(LOCK)}
            if any(max(r["flash_gap"], r["sdpa_gap"]) > recovery["maximum_near_tie_gap"]
                   for r in native.disagreement(self, ids)):
                raise ValueError("Non-scoring canary disagreed beyond the locked near-tie band")
        raise ValueError("No non-scoring native canary matched the stock top choice")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", type=int)
    args = parser.parse_args()
    prepare()
    with patch.object(trial.math, "Decoder", RecoveredDecoder):
        trial.execute("math", "fixed_masked", args.device)
