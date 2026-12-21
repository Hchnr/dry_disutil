"""Run the frozen FFN-funded Q/K transfer on the existing HumanEval packets."""

import argparse
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_tail5098_public_humaneval as official
from scripts import eval_olmo31_tail5098_public_humaneval_readout as extra_role
from scripts import olmo31_ffn_funded_qk as transfer
from scripts.ifeval_run import sha, verify

ROLE = transfer.ROLE
REPORT, WORK = transfer.REPORT / "public_humaneval", transfer.WORK / "public_humaneval"
LOCK = REPORT / "protocol.json"


def freeze(primary):
    if LOCK.exists():
        plan = official.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(path, digest)
        return plan
    original = official.READ(transfer.LOCK)
    construction = official.READ(transfer.CHECKPOINT)
    verify(transfer.LOCK, construction["protocol_sha256"])
    parent, candidate = primary["models"][official.ACTION], construction["models"][ROLE]
    if (original["action"] != parent or candidate["parameters"] != parent["parameters"]
            or candidate["metadata"]["tokenizer.json"] != parent["metadata"]["tokenizer.json"]
            or construction["construction_tokens"] != 0
            or not construction["exact_unmodified_original_tensor_bytes"]
            or not construction["cold_standalone_bf16_load"]):
        raise ValueError("FFN-funded role does not match the frozen action parent, budget or tokenizer")
    official.check_head(candidate, primary["models"][official.PRISTINE], primary["head_sha256_required"])
    inputs = (Path(__file__), official.LOCK, Path(extra_role.__file__), transfer.LOCK, transfer.CHECKPOINT)
    bound = primary | {"pins": {str(p): sha(p) for p in inputs}, "role": ROLE,
                       "models": primary["models"] | {ROLE: candidate},
                       "scope": "One weight-only role evaluated on the released fixed official subset. "
                                "Retain all original packet IDs, pad, EOS, generation and execution settings."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    official.WRITE(LOCK, bound)
    print("frozen FFN-funded code transfer", sha(LOCK), flush=True)
    return bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "compare"))
    parser.add_argument("--gpu", type=int, choices=(6, 7), default=7)
    args = parser.parse_args()
    primary = official.freeze()
    plan = freeze(primary)
    if args.mode == "run":
        with patch.multiple(official, LOCK=LOCK, WORK=WORK):
            official.run(plan, (ROLE,), args.gpu)
    elif args.mode == "compare":
        with patch.multiple(extra_role, LOCK=LOCK, WORK=WORK, REPORT=REPORT, ROLE=ROLE):
            extra_role.compare(primary, plan)


if __name__ == "__main__":
    main()
