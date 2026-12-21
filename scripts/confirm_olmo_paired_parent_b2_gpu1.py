"""Run the immutable B2 confirmation on the separately allocated H100 GPU1."""

import argparse
from pathlib import Path
from unittest.mock import patch

import confirm_olmo_paired_parent_b2_low_interference as original
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = original.current.ROOT / "matched_b2_pg19_confirmation_gpu1"
LOCK = REPORT / "protocol.json"
LEASE = Path("/tmp/dry_disutil_20261218/cuda1.lease")
DEVICE = 1
DEVICE_UUID = "GPU-ad8f952c-dca6-1372-7085-9305e62af0ca"
SOURCE_SHA = "dd0aa9c11eee9701ffd204156e78b43c6b97aa9d138f18c21d2c64c50a9a221f"


def freeze():
    original.prior.verify(original.LOCK, SOURCE_SHA)
    plan = original.freeze()
    files = (Path(__file__), Path(original.__file__), original.LOCK, original.VALIDATION,
             original.REPORT / "attempt_01/readiness.json", original.REPORT / "attempt_02/readiness.json")
    sources = plan["sources_sha256"] | {str(p): sha256(p) for p in files}
    variant = plan | {"gpu": DEVICE, "device_uuid": DEVICE_UUID, "source_protocol_sha256": SOURCE_SHA,
                      "sources_sha256": sources,
                      "scope": "Only the physical GPU and its lease change. Same H100 80GB class, model hashes, "
                               "two natural rows, paired schedule, latency estimator, readiness and exact output gates."}
    if LOCK.exists():
        if original.prior.read(LOCK) != variant:
            raise ValueError("The GPU1 variant no longer matches the original timing protocol and its frozen inputs")
        return variant
    REPORT.mkdir(parents=True, exist_ok=True)
    save(LOCK, variant)
    return variant


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "attempt"))
    parser.add_argument("--output", type=Path, default=REPORT / "attempt_01")
    args = parser.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "attempt":
        with patch.multiple(original, GPU=DEVICE, LEASE=LEASE, LOCK=LOCK, VALIDATION=REPORT / "source_validation.json"):
            card = original.snapshot()
            if card["uuid"] != DEVICE_UUID or card["name"] != "NVIDIA H100 80GB HBM3":
                raise ValueError("The designated GPU is not the frozen H100")
            original.attempt(plan, args.output)
