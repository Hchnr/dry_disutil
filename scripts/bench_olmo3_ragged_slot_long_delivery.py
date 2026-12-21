"""Double the frozen per-row delivery limits and compare completed rows' packed KV bits."""

import argparse
import json
from pathlib import Path

import bench_olmo3_ragged_slot_delivery as benchmark
import bench_olmo3_ragged_slot_restore as restoration

from drydistill.eval_data import sha256
from drydistill.eval_run import save


def verify_long_delivery(args):
    freeze = benchmark.freeze
    stream = benchmark.stream
    limits = benchmark.LIMITS
    baseline_cache = {}
    receipt = []

    def protocol(*a, **kw):
        plan = freeze(*a, **kw)
        plan["sha256"][str(Path(__file__))] = sha256(Path(__file__))
        plan["scope"] += (" Double each original per-row output budget while holding the input documents, "
                          "prefix lengths, slot count, and scheduling fixed. Compare all live BF16 K/V of every "
                          "completed student row before its slot can be reused.")
        save(args.output / "protocol.json", plan)
        return plan

    def audited_stream(service, requests, inputs, capture, *, audit=False):
        if not audit or not service.decoder.packed:
            return stream(service, requests, inputs, capture, audit=audit)
        receipt.append({"rows": 0, "key_values": 0, "value_values": 0, "full_cache_matches_reference": bool(receipt)})
        grade = receipt[-1]
        prefill, step = service.prefill, service.step
        rows = [None] * benchmark.BATCH
        next_request = 0
        stopping = service.model.config.eos_token_id
        stop = {stopping} if isinstance(stopping, int) else set(stopping)

        def deliver(slot, index, count, live, token):
            if token not in stop and count < requests[index]["limit"]:
                rows[slot] = (index, count)
                return
            cache = [] if not grade["full_cache_matches_reference"] else baseline_cache[index]
            for i, layer in enumerate(service.decoder.states):
                valid = min(live, layer.capacity)
                key = layer.keys[slot, :, :valid].cpu().contiguous()
                value = layer.values[slot, :, :, :valid].cpu().contiguous()
                if grade["full_cache_matches_reference"]:
                    length, before_key, before_value = cache[i]
                    if length != live or not benchmark.bitwise(before_key, key) or not benchmark.bitwise(before_value, value):
                        raise ValueError(f"Effective cached BF16 bits changed on request {index}, layer {i}")
                else:
                    cache.append((live, key, value))
                grade["key_values"] += key.numel()
                grade["value_values"] += value.numel()
            if not grade["full_cache_matches_reference"]:
                baseline_cache[index] = cache
            rows[slot] = None
            grade["rows"] += 1

        def prefill_audited(token_ids, slot):
            nonlocal next_request
            if rows[slot] is not None or not token_ids.equal(inputs[next_request]):
                raise ValueError("Unexpected prefill order or occupied slot")
            result = prefill(token_ids, slot)
            deliver(slot, next_request, 1, token_ids.shape[-1], result.argmax(-1).item())
            next_request += 1
            return result

        def step_audited(tokens, positions, graph):
            result = step(tokens, positions, graph)
            proposed = result.argmax(-1).tolist()
            for slot, active in enumerate(rows):
                if active is not None:
                    index, count = active
                    if positions[slot] != len(requests[index]["prompt"]) + count - 1:
                        raise ValueError("Completed-row audit disagrees with the active KV position")
                    deliver(slot, index, count + 1, positions[slot] + 1, proposed[slot])
            return result

        service.prefill, service.step = prefill_audited, step_audited
        try:
            result, proof = stream(service, requests, inputs, capture, audit=True)
        finally:
            service.prefill, service.step = prefill, step
        if grade["rows"] != len(requests):
            raise ValueError(f"Expected one complete valid KV audit on every request: {grade}")
        if len(receipt) == 3:
            baseline_cache.clear()
            save(args.output / "completed_cache_parity.json", {
                "stages": ["original_prefill_original_decode", "restored_prefill_original_decode",
                           "restored_prefill_skip_empty_decode"], "results": receipt,
            })
        return result, proof

    benchmark.freeze = protocol
    benchmark.stream = audited_stream
    benchmark.LIMITS = tuple(n * 2 for n in limits)
    try:
        restoration.with_restoration(args)
        outcome_path = args.output / "outcome.json"
        outcome = json.loads(outcome_path.read_text())
        for name in ("completed_cache_parity.json", "prefill_restore_parity.json"):
            outcome["pins"][name] = sha256(args.output / name)
        save(outcome_path, outcome)
    finally:
        benchmark.freeze = freeze
        benchmark.stream = stream
        benchmark.LIMITS = limits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(benchmark.DATA), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--requests", type=int, default=16)
    verify_long_delivery(parser.parse_args())
