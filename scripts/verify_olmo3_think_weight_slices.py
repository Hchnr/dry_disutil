"""Verify the original remote Think sample against completed, SHA-checked local shards."""

import hashlib
from pathlib import Path

from scripts import audit_olmo3_think_weight_slices as audit
from scripts.ifeval_run import sha, verify, write_json


def main():
    base = audit.run
    plan = audit.freeze(base.freeze())
    evidence_path = base.REPORT / "weight_slice_results.json"
    previous = base.read(evidence_path)
    verify(audit.LOCK, previous["protocol_sha256"])
    shards = previous["range_receipts"]["think"]
    checks = {}
    readbacks = {}
    for key, digest in plan["think"]["shards"].items():
        path = base.THINK / key
        if not path.is_file():
            continue
        verify(path, digest)
        checks[key] = digest
        with path.open("rb") as source:
            for name, info in shards.items():
                if info["shard"] != key:
                    continue
                source.seek(info["byte_offset"])
                raw = source.read(info["bytes"])
                words = audit.np.frombuffer(raw, dtype="<u2").astype(audit.np.uint32) << 16
                got = hashlib.sha256(words.view(audit.np.float32).astype("<f4").tobytes()).hexdigest()
                if got != info["float32_slice_sha256"]:
                    raise ValueError(f"Whole-shard verified weights did not reproduce original sample: {name}")
                readbacks[name] = got
    if not readbacks:
        raise ValueError("None of the original sample's Think weight shards has completed verification")
    name = "weight_slice_local_readback.json" if len(checks) == len(plan["think"]["shards"]) else "weight_slice_partial_readback.json"
    path = Path(base.REPORT) / name
    write_json(path, {"protocol_sha256": sha(audit.LOCK), "remote_receipt_sha256": sha(evidence_path),
                      "full_checkpoint": len(checks) == len(plan["think"]["shards"]),
                      "shard_sha256": checks, "matching_original_range_samples": readbacks})
    print(path, len(readbacks), len(shards), sha(path), flush=True)


if __name__ == "__main__":
    main()
