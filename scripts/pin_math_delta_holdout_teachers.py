"""Reuse byte-pinned teachers already evaluated on the identical frozen holdout."""

from pathlib import Path

from scripts import math_delta_path_protocol as protocol
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json


def pin():
    frozen, settings, _ = protocol.plan()
    sources = Path("results/ifeval_fusion/math_full_sequence_dpo/external64_24")
    seal_file = REPORTS / "math_full_sequence_dpo_external_lock.json"
    scores = REPORTS / "math_full_sequence_dpo_external_scores.json"
    seal, summary = read_json(seal_file), read_json(scores)
    verify(seal_file, summary["seal_sha256"])
    verify(protocol.LOCK, seal["preexisting_external_lock_sha256"])
    if settings != seal["generation_settings"]:
        raise ValueError("The prior teachers used a different scoring setup")
    ids = {(r["row"]["task"], r["row"]["id"]) for r in frozen["cohort"]["holdout"]}
    for role, teacher in (("code", "olmo-code"), ("math31", "olmo-math31")):
        source = sources / (teacher + ".json")
        receipt = summary["receipts"][teacher]
        verify(source, receipt["sha256"])
        recorded = read_json(source)
        verify(protocol.receipt(role), recorded["checkpoint_sha256"])
        verify(seal_file, recorded["external_protocol_sha256"])
        verify(protocol.LOCK, recorded["preexisting_external_lock_sha256"])
        if (recorded["checkpoint_sha256"] != receipt["checkpoint_sha256"]
                or recorded["parameters"] != 7_298_011_136 or len(recorded["rows"]) != len(ids)
                or {(r["task"], r["id"]) for r in recorded["rows"]} != ids
                or recorded["sentinels"] != receipt["sentinels"]):
            raise ValueError(f"Different held-out evaluation for {teacher}")
        stable = {"lock_sha256": sha(protocol.LOCK), "checkpoint_sha256": recorded["checkpoint_sha256"],
                  "rows": recorded["rows"], "preflight": recorded["sentinels"],
                  "reused_exact_source": {"path": str(source), "sha256": sha(source), "external_lock_sha256": sha(seal_file)}}
        output = protocol.data_path("holdout", role)
        if output.exists() and read_json(output) != stable:
            raise ValueError("An existing teacher result differs from the pinned original")
        if not output.exists():
            write_json(output, stable)
        print(role, "pinned", sha(source), flush=True)


if __name__ == "__main__":
    pin()
