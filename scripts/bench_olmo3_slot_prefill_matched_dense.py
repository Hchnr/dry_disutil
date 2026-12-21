"""Use an independently verified fused RMS/RoPE prefill in the full dense control."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import bench_olmo3_ragged_slot_delivery as benchmark
import bench_olmo3_slot_prefill_fusion as fusion

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary


class DenseCacheAudit(fusion.SlotCacheAudit):
    """Present the full dense Flash arena in the same logical layout as the packed audit."""

    def __init__(self, service, *args, **kwargs):
        super().__init__(service, *args, **kwargs)
        self.time_last = [
            SimpleNamespace(keys=state.keys.transpose(1, 2), values=state.values.permute(0, 2, 3, 1),
                            capacity=state.capacity)
            for state in service.decoder.states
        ]

    def snapshot(self, kind, slot, index, length):
        decoder = self.service.decoder
        native = decoder.states
        decoder.states = self.time_last
        try:
            super().snapshot(kind, slot, index, length)
        finally:
            decoder.states = native


def run(args):
    freeze, stream = benchmark.freeze, benchmark.stream

    def protocol(*a, **kw):
        plan = freeze(*a, **kw)
        plan["scope"] += (" Both full-weight dense teacher arms additionally use the analogous exact fused "
                          "RMS/RoPE prefill boundary. Require native-vs-fused teacher output and full "
                          "prefilled/completed cache bitwise equivalence.")
        for path in (Path(__file__), Path("src/drydistill/olmo3_dense_slot_rotary.py")):
            plan["sha256"][str(path)] = sha256(path)
        save(args.output / "protocol.json", plan)
        return plan

    def measured(service, requests, inputs, capture, *, audit=False):
        if service.decoder.packed:
            return stream(service, requests, inputs, capture, audit=audit)
        if not hasattr(service, "dense_fusion"):
            service.dense_fusion = DenseOlmo3SlotPrefillRotary(service.model)
            native_cache = {}
            native = DenseCacheAudit(service, requests, inputs, native_cache, verify=False)
            same = DenseCacheAudit(service, requests, inputs, native_cache, verify=True)
            with native.active():
                expected, logits = stream(service, requests, inputs, capture, audit=True)
            with service.dense_fusion.active(), same.active():
                actual, out = stream(service, requests, inputs, capture, audit=True)
            if expected["output_ids"] != actual["output_ids"] or len(logits) != len(out):
                raise ValueError("The dense prefill optimization changed delivered IDs")
            if native_cache or native.counts != same.counts:
                raise ValueError("The dense cache audit changed coverage")
            count = 0
            for (label, a), (other, b) in zip(logits, out, strict=True):
                if label != other or not benchmark.bitwise(a, b):
                    raise ValueError(f"The dense prefill optimization changed BF16 logits at {label}")
                count += b.numel()
            save(args.output / "dense_parity.json", {"logits": count, "ids": actual["delivered"],
                 "completion_reasons": Counter(actual["finish_reasons"]), "cache": same.counts})
        old_count = service.dense_fusion.calls
        with service.dense_fusion.active():
            result, proof = stream(service, requests, inputs, capture, audit=audit)
        result["fused_dense_attention_calls"] = service.dense_fusion.calls - old_count
        if result["fused_dense_attention_calls"] != len(requests) * len(service.model.model.layers):
            raise ValueError("The dense prefill did not use its full exact route")
        return result, proof

    benchmark.freeze, benchmark.stream = protocol, measured
    try:
        fusion.run(args)
        outcome_path = args.output / "outcome.json"
        outcome = json.loads(outcome_path.read_text())
        outcome["pins"]["dense_parity.json"] = sha256(args.output / "dense_parity.json")
        save(outcome_path, outcome)
    finally:
        benchmark.freeze, benchmark.stream = freeze, stream


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(benchmark.DATA), required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--requests", type=int, default=16)
    run(parser.parse_args())
