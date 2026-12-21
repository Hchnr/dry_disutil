"""Supply the missing context-manager import to the frozen midpoint builder."""

from contextlib import ExitStack
from pathlib import Path

from scripts import olmo_code_if_stopping_guard as frozen
from scripts.ifeval_run import sha, write_json


if __name__ == "__main__":
    frozen.checked()
    proof = frozen.REPORT / "midpoint_runtime_fix.json"
    evidence = {"plan_sha256":sha(frozen.PLAN), "original_source_sha256":sha(Path(frozen.__file__)),
                "wrapper_sha256":sha(Path(__file__)),
                "scope":"The frozen midpoint stopped at its first use of ExitStack because the import was missing. Supply the standard-library import only. No source weights, numerical rules or evaluation data change."}
    if proof.exists() and frozen.read(proof)!=evidence:
        raise ValueError("Frozen runtime fix changed")
    if not proof.exists():
        write_json(proof,evidence)
    frozen.ExitStack=ExitStack
    frozen.midpoint()
