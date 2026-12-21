"""Check the existing exact compact prefill restoration at high slot occupancy."""

from pathlib import Path

import bench_olmo3_ragged_slot_delivery as benchmark

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save


def with_restoration(args):
    freeze = benchmark.freeze
    stream = benchmark.stream
    parity_pending = True

    def protocol(*a, **kw):
        plan = freeze(*a, **kw)
        plan["scope"] += " In both student arms use the existing exact compact Q/K prefill restoration."
        for source in (Path(__file__), Path("src/drydistill/compact_projection_prefill.py")):
            plan["sha256"][str(source)] = sha256(source)
        save(args.output / "protocol.json", plan)
        return plan

    def measured(service, requests, inputs, capture, *, audit=False):
        nonlocal parity_pending
        if not service.decoder.packed:
            return stream(service, requests, inputs, capture, audit=audit)
        if not hasattr(service, "prefill_rows"):
            service.prefill_rows = CompactPrefillRows(service.model)
        if audit and parity_pending:
            reference, expected = stream(service, requests, inputs, capture, audit=True)
        with service.prefill_rows.active():
            result, actual = stream(service, requests, inputs, capture, audit=audit)
        if audit and parity_pending:
            if reference["output_ids"] != result["output_ids"] or len(expected) != len(actual):
                raise ValueError("Prefill restoration changed greedy delivery")
            for (label, a), (other, b) in zip(expected, actual, strict=True):
                if label != other or not benchmark.bitwise(a, b):
                    raise ValueError(f"Prefill restoration changed BF16 delivery at {label}")
            pin = args.output / "prefill_restore_parity.json"
            save(pin, {"same_logits": sum(a.numel() for _, a in actual), "same_delivered": result["delivered"]})
            parity_pending = False
        return result, actual

    benchmark.freeze = protocol
    benchmark.stream = measured
    try:
        benchmark.run(args)
    finally:
        benchmark.freeze = freeze
        benchmark.stream = stream


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(benchmark.DATA), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--requests", type=int, default=16)
    with_restoration(parser.parse_args())
