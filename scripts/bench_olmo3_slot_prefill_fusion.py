"""Compare exact compact slot prefill fusion at the frozen short-budget break-even."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import bench_olmo3_ragged_slot_delivery as benchmark

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_slot_prefill_rotary import CompactOlmo3SlotPrefillRotary

REPORT = Path("reports/query_compact/olmo3_ragged_slot_delivery")


class SameDecode(benchmark.HeadMajorDecoder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, skip_empty=True)


class SlotCacheAudit:
    """Compare prefilled and completed packed cache state before another request can write it."""

    def __init__(self, service, requests, inputs, saved, *, verify):
        self.service = service
        self.requests = requests
        self.inputs = inputs
        self.saved = saved
        self.verify = verify
        self.rows = [None] * benchmark.BATCH
        self.next_request = 0
        self.counts = {k: {"rows": 0, "K": 0, "V": 0} for k in ("prefilled", "completed")}
        self.prefill = service.prefill
        self.step = service.step
        stops = service.model.config.eos_token_id
        self.stops = {stops} if isinstance(stops, int) else set(stops)

    def snapshot(self, kind, slot, index, length):
        states = self.service.decoder.states
        label = kind, index
        previous = self.saved.pop(label) if self.verify else []
        counts = self.counts[kind]
        counts["rows"] += 1
        for i, state in enumerate(states):
            live = min(length, state.capacity)
            keys = state.keys[slot, :, :live].cpu().contiguous()
            values = state.values[slot, :, :, :live].cpu().contiguous()
            if self.verify:
                prior_length, expected_key, expected_value = previous[i]
                if (prior_length != length or not benchmark.bitwise(expected_key, keys)
                        or not benchmark.bitwise(expected_value, values)):
                    raise ValueError(f"{kind} compact bits changed in request {index}, layer {i}")
            else:
                previous.append((length, keys, values))
            counts["K"] += keys.numel()
            counts["V"] += values.numel()
        if not self.verify:
            self.saved[label] = previous

    def deliver(self, slot, index, count, length, token):
        if token not in self.stops and count < self.requests[index]["limit"]:
            self.rows[slot] = index, count
            return
        self.snapshot("completed", slot, index, length)
        self.rows[slot] = None

    def audit_prefill(self, ids, slot):
        index = self.next_request
        if self.rows[slot] is not None or not ids.equal(self.inputs[index]):
            raise ValueError("The prefill differs from the frozen queue or reused an active row")
        result = self.prefill(ids, slot)
        length = ids.shape[-1]
        self.snapshot("prefilled", slot, index, length)
        self.deliver(slot, index, 1, length, result.argmax(-1).item())
        self.next_request += 1
        return result

    def audit_step(self, tokens, positions, graph):
        result = self.step(tokens, positions, graph)
        ids = result.argmax(-1).tolist()
        for slot, active in enumerate(self.rows):
            if active is not None:
                index, count = active
                if positions[slot] != len(self.requests[index]["prompt"]) + count - 1:
                    raise ValueError("Unexpected native cache position")
                self.deliver(slot, index, count + 1, positions[slot] + 1, ids[slot])
        return result

    @contextmanager
    def active(self):
        self.service.prefill, self.service.step = self.audit_prefill, self.audit_step
        try:
            yield
        finally:
            self.service.prefill, self.service.step = self.prefill, self.step
        if any(row["rows"] != len(self.requests) for row in self.counts.values()):
            raise ValueError("Every slot must be audited after prefill and at completion")


def run(args):
    freeze, stream = benchmark.freeze, benchmark.stream
    decoder = benchmark.HeadMajorDecoder
    saved_cache, parity = {}, {}

    def protocol(*a, **kw):
        plan = freeze(*a, **kw)
        original_plan = REPORT / f"{args.domain}_restore" / "protocol.json"
        if plan["requests"] != json.loads(original_plan.read_text())["requests"]:
            raise ValueError("Expected the established short-budget queue")
        plan["scope"] += (" Both student arms use the same skip-empty CUDA decode graph route. "
                          "The original student uses the qualified paired compact-row restore with native RMS and "
                          "rotary. The experimental student uses exact fused compact restore, RMS and rotary.")
        for path in (Path(__file__), original_plan, args.profile / "profile.json",
                     Path("src/drydistill/olmo3_slot_prefill_rotary.py"),
                     Path("src/drydistill/olmo3_b2_prefill_rotary_signed_zero.py"),
                     Path("src/drydistill/olmo3_b2_prefill_short_terms.py"),
                     Path("src/drydistill/olmo3_b2_rms_scalar_write.py")):
            plan["sha256"][str(path)] = sha256(path)
        save(args.output / "protocol.json", plan)
        return plan

    def measured(service, requests, inputs, capture, *, audit=False):
        if not service.decoder.packed:
            return stream(service, requests, inputs, capture, audit=audit)
        if not hasattr(service, "prefill_variant"):
            service.prefill_variant = (CompactPrefillRows(service.model), CompactOlmo3SlotPrefillRotary(service.model))
        experimental = capture[0] is service.decoder.graph
        runtime = service.prefill_variant[experimental]
        before = service.prefill_variant[1].calls
        observer = SlotCacheAudit(service, requests, inputs, saved_cache, verify=experimental) if audit else None
        with runtime.active(), observer.active() if observer is not None else nullcontext():
            row, proof = stream(service, requests, inputs, capture, audit=audit)
        fused_calls = service.prefill_variant[1].calls - before
        if fused_calls != (len(requests) * len(service.model.model.layers) if experimental else 0):
            raise ValueError(f"Runtime dispatch changed the frozen scope: {fused_calls} fused attention calls")
        row["fused_prefill_attention_calls"] = fused_calls
        if observer is not None:
            parity["fused" if experimental else "original"] = observer.counts
            if experimental:
                if saved_cache or parity["fused"] != parity["original"]:
                    raise ValueError("The student cache proof did not visit the same data")
                save(args.output / "cache_parity.json", parity)
        return row, proof

    benchmark.freeze = protocol
    benchmark.stream = measured
    benchmark.HeadMajorDecoder = SameDecode
    try:
        benchmark.run(args)
        outcome_path = args.output / "outcome.json"
        outcome = json.loads(outcome_path.read_text())
        outcome["pins"]["cache_parity.json"] = sha256(args.output / "cache_parity.json")
        save(outcome_path, outcome)
    finally:
        benchmark.freeze = freeze
        benchmark.stream = stream
        benchmark.HeadMajorDecoder = decoder

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(benchmark.DATA), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--requests", type=int, default=16)
    run(parser.parse_args())
