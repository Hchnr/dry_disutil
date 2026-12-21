"""Qualify bounded exact compact prefill on independently frozen mixed workloads."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_olmo3_ragged_slot_delivery as benchmark
import bench_olmo3_slot_prefill_fusion as fusion
import bench_olmo3_slot_projection_dispatch as registry
import torch
from bench_olmo3_slot_prefill_matched_dense import DenseCacheAudit
from tokenizers import Tokenizer

from drydistill import olmo3_slot_prefill_rotary as epilogue
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_dense_slot_rotary import DenseOlmo3SlotPrefillRotary
from drydistill.olmo3_slot_projection_dispatch import SlotProjectionDispatch
from drydistill.olmo_rope import olmo_layer_rope

DATA = {
    "pg19": Path("data/pg19_long/wiki_pg19_validation.jsonl"),
    "c4": Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl"),
}
LENGTHS = {
    "pg19": (5981, 713, 4211, 1597, 5033, 1163, 2969, 1837),
    "c4": (1427, 263, 1199, 563, 1723, 397, 1031, 829),
}
LIMITS = (19, 37, 53, 71, 23, 61, 29, 43)
CAPACITY_BYTES = 64 * 1024 * 1024
REPORT = Path("reports/query_compact/olmo3_slot_projection_dispatch")
BLOCK = 64


def windows(ids):
    return (tuple(ids[i:i + BLOCK]) for i in range(len(ids) - BLOCK + 1))


def sources(args):
    return (Path(__file__), DATA[args.domain], args.binary, benchmark.TEACHER / "tokenizer.json",
            benchmark.STUDENT / "tokenizer.json", benchmark.STUDENT / "mapping.json",
            benchmark.TEACHER / "source.json", REPORT / f"{args.domain}/protocol.json",
            Path("src/drydistill/olmo3_bounded_slot_projection.py"),
            Path("src/drydistill/olmo3_slot_projection_dispatch.py"),
            Path("scripts/olmo3_slot_parallel_projection.cu"), Path(registry.__file__),
            Path(benchmark.__file__), Path(fusion.__file__), Path("src/drydistill/olmo3_slot_prefill_rotary.py"),
            Path("src/drydistill/olmo3_dense_slot_rotary.py"), Path("src/drydistill/head_major_decode.py"),
            Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/packed_attention_kernels.py"))


def choose(args):
    previous = json.loads((REPORT / f"{args.domain}/protocol.json").read_text())["requests"]
    prior_documents = {row["id"] for row in previous}
    seen = {piece for row in previous for piece in windows([*row["prompt"], *row["continuation"]])}
    tokenizer_path = benchmark.TEACHER / "tokenizer.json"
    if sha256(tokenizer_path) != sha256(benchmark.STUDENT / "tokenizer.json"):
        raise ValueError("Student and teacher must retain the approved tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = [json.loads(line) for line in DATA[args.domain].read_text().splitlines() if line]
    rows.sort(key=lambda row: hashlib.sha256(f"bounded-slot-v1/{args.domain}/{row['id']}".encode()).digest())
    pool = [(row["id"], tokenizer.encode(row["text"], add_special_tokens=False).ids)
            for row in rows if row["id"] not in prior_documents]
    assigned = {}
    for n in sorted(LENGTHS[args.domain], reverse=True):
        selected = []
        for _ in range(4):
            for i, (identity, ids) in enumerate(pool):
                end = n + benchmark.TARGET
                if len(ids) < end:
                    continue
                pieces = set(windows(ids[:end]))
                if pieces & seen:
                    continue
                seen.update(pieces)
                selected.append({"id": identity, "prompt": ids[:n], "continuation": ids[n:end]})
                pool.pop(i)
                break
            else:
                raise ValueError(f"No disjoint document at {n} tokens")
        assigned[n] = selected
    qualification = [row for n in LENGTHS[args.domain] for row in assigned[n][:2]]
    requests = [dict(assigned[n][2 + wave], limit=LIMITS[(i + 3 * wave) % benchmark.BATCH])
                for wave in range(2) for i, n in enumerate(LENGTHS[args.domain])]
    if len({r["id"] for r in [*qualification, *requests]}) != 32:
        raise ValueError("Each shape must have separate selection, projection check and serving documents")
    return qualification, requests, sorted(prior_documents)


def freeze(args):
    qualification, requests, prior = choose(args)
    args.output.mkdir(parents=True, exist_ok=False)
    plan = {"domain": args.domain, "qualification": qualification, "requests": requests,
            "prior_runtime_documents_excluded": prior, "token_window_disjoint": BLOCK,
            "batch": benchmark.BATCH, "device": f"cuda:{args.gpu}", "workspace_limit_bytes": CAPACITY_BYTES,
            "capacity": ((max(LENGTHS[args.domain]) + max(LIMITS) + 63) // 64) * 64,
            "timing_orders": [benchmark.ARMS[i % 4:] + benchmark.ARMS[:i % 4] for i in range(args.rounds)],
            "sha256": {str(path): sha256(path) for path in sources(args)},
            "scope": "Shape qualification and the real serving queue are disjoint. Both are disjoint from the "
                     "previous timed prompt documents and every prior/selected exact 64-token window. "
                     "Student keeps the same projection reduction and uses only tile-aligned M slabs within 64 MiB. "
                     "Dense control is independently audited against its native prefill route on this serving queue."}
    save(args.output / "protocol.json", plan)
    return plan


@torch.inference_mode()
def qualify(args):
    torch.cuda.set_device(args.gpu)
    torch.use_deterministic_algorithms(True)
    device = torch.device(f"cuda:{args.gpu}")
    plan = freeze(args)
    inputs = [torch.tensor([row["prompt"]], device=device) for row in plan["qualification"]]
    model = benchmark.load_checkpoint(benchmark.STUDENT, device)
    with olmo_layer_rope(model), patch.object(
        registry, "SlotProjectionKernel", partial(BoundedSlotProjectionKernel, workspace_bytes=CAPACITY_BYTES)
    ):
        registry.prepare(args, model, epilogue.CompactOlmo3SlotPrefillRotary(model), plan["qualification"], inputs)
    save(args.output / "qualification.json", {"sha256": {
        name: sha256(args.output / name) for name in ("protocol.json", "registration.json", "registry.json")
    }})


def ready(args):
    receipt = json.loads((args.registry / "qualification.json").read_text())
    if any(sha256(args.registry / name) != digest for name, digest in receipt["sha256"].items()):
        raise ValueError("The bounded qualification receipts changed")
    protocol = json.loads((args.registry / "protocol.json").read_text())
    if (protocol["device"] != f"cuda:{args.gpu}" or protocol["domain"] != args.domain
            or protocol["workspace_limit_bytes"] != CAPACITY_BYTES
            or any(sha256(path) != digest for path, digest in protocol["sha256"].items())):
        raise ValueError("The previously qualified GPU, data, or code changed")
    return protocol, json.loads((args.registry / "registry.json").read_text())


def attach(args, plan, catalog, service):
    kernel = BoundedSlotProjectionKernel(args.binary, service.model.device, CAPACITY_BYTES)
    weights = registry.projection_weights(service.compact_prefill)
    admitted = {int(n): {name: registry.ProjectionPlan(**policy) for name, policy in entries.items()}
                for n, entries in catalog["plans"].items()}
    phases = {(weights[name].data_ptr(), n): policy
              for n, entries in admitted.items() for name, policy in entries.items()}
    pieces = Counter()
    full = bounded = 0
    for n, entries in admitted.items():
        for name, policy in entries.items():
            width = weights[name].shape[0]
            slab = kernel.slab_rows(n, width, policy)
            pieces[(n + slab - 1) // slab] += 1
            full = max(full, n * ((width + 7) // 8 * 8) * policy.parts * 4)
            bounded = max(bounded, kernel.workspace_elements(n, width, policy) * 4)
    kernel.reserve(bounded // 4)
    expected = sum(len(admitted[len(row["prompt"])]) for row in plan["requests"])
    save(args.output / "dispatch.json", {"registered": len(phases), "calls_per_request_queue": expected,
                                         "registered_shapes_by_slab_count": pieces,
                                         "bounded_workspace_bytes": bounded,
                                         "unbounded_workspace_bytes": full,
                                         "buffered_weights_bytes": 0})
    return SlotProjectionDispatch(kernel, phases), expected


def check_dense(args, stream, service, requests, inputs, capture):
    service.dense_fusion = DenseOlmo3SlotPrefillRotary(service.model)
    saved = {}
    old = DenseCacheAudit(service, requests, inputs, saved, verify=False)
    new = DenseCacheAudit(service, requests, inputs, saved, verify=True)
    with old.active():
        expected, baseline = stream(service, requests, inputs, capture, audit=True)
    with service.dense_fusion.active(), new.active():
        actual, adapted = stream(service, requests, inputs, capture, audit=True)
    if expected["output_ids"] != actual["output_ids"] or len(baseline) != len(adapted) or saved:
        raise ValueError("The new dense teacher workload changed its native delivery or cache coverage")
    logits = 0
    for (label, a), (other, b) in zip(baseline, adapted, strict=True):
        if label != other or not benchmark.bitwise(a, b):
            raise ValueError(f"The new dense teacher workload changed a native BF16 logit at {label}")
        logits += a.numel()
    save(args.output / "dense_parity.json", {"logits": logits, "ids": actual["delivered"], "cache": new.counts,
                                            "completion_reasons": Counter(actual["finish_reasons"])})
    return actual["output_ids"]


def run(args):
    plan, catalog = ready(args)
    freeze, stream, decoder = benchmark.freeze, benchmark.stream, benchmark.HeadMajorDecoder
    saved_student, proof_counts = {}, {}

    def protocol(domain, out, rounds, device, requests):
        if domain != plan["domain"] or str(device) != plan["device"] or requests != len(plan["requests"]):
            raise ValueError("The serving run must reuse the frozen independent queue")
        out.mkdir(parents=True, exist_ok=False)
        bound = dict(plan)
        bound["timing_orders"] = [benchmark.ARMS[i % 4:] + benchmark.ARMS[:i % 4] for i in range(rounds)]
        bound["qualification_sha256"] = sha256(args.registry / "qualification.json")
        save(out / "protocol.json", bound)
        return bound

    def measured(service, requests, inputs, capture, *, audit=False):
        if not service.decoder.packed:
            if not hasattr(service, "dense_fusion"):
                service.dense_ids = check_dense(args, stream, service, requests, inputs, capture)
            before = service.dense_fusion.calls
            with service.dense_fusion.active():
                value, proof = stream(service, requests, inputs, capture, audit=audit)
            if (value["output_ids"] != service.dense_ids
                    or service.dense_fusion.calls - before != 32 * len(requests)):
                raise ValueError("The timed dense run left the exact prefill route")
            return value, proof
        if not hasattr(service, "compact_prefill"):
            service.compact_prefill = epilogue.CompactOlmo3SlotPrefillRotary(service.model)
            service.dispatch, service.expected = attach(args, plan, catalog, service)
        candidate = capture[0] is service.decoder.graph
        observation = fusion.SlotCacheAudit(service, requests, inputs, saved_student, verify=candidate) if audit else None
        prior = service.dispatch.used
        dispatch = patch.object(epilogue, "F", SimpleNamespace(linear=service.dispatch.linear))
        with (service.compact_prefill.active(), dispatch if candidate else nullcontext(),
              observation.active() if observation is not None else nullcontext()):
            result, proof = stream(service, requests, inputs, capture, audit=audit)
        result["exact_replacement_calls"] = service.dispatch.used - prior
        if result["exact_replacement_calls"] != (service.expected if candidate else 0):
            raise ValueError("The serving run left the fixed registered Q/K path")
        if observation:
            proof_counts["bounded" if candidate else "reference"] = observation.counts
            if candidate:
                if saved_student or proof_counts["bounded"] != proof_counts["reference"]:
                    raise ValueError("The serving cache audit depth changed")
                save(args.output / "cache_parity.json", proof_counts)
        return result, proof

    benchmark.freeze, benchmark.stream, benchmark.HeadMajorDecoder = protocol, measured, fusion.SameDecode
    try:
        benchmark.run(args)
        outcome = args.output / "outcome.json"
        receipt = json.loads(outcome.read_text())
        for name in ("dense_parity.json", "cache_parity.json", "dispatch.json"):
            receipt["pins"][name] = sha256(args.output / name)
        save(outcome, receipt)
    finally:
        benchmark.freeze, benchmark.stream, benchmark.HeadMajorDecoder = freeze, stream, decoder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--domain", choices=tuple(DATA), required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--qualify", action="store_true")
    parser.add_argument("--registry", type=Path)
    args = parser.parse_args()
    args.requests = 16
    if args.qualify:
        qualify(args)
    else:
        if args.registry is None:
            parser.error("Provide a separate --qualify output with --registry")
        run(args)
