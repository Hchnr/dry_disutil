"""Check the opt-in loader against native OLMo inputs, outputs, caches, and graph streams."""

import argparse
import fcntl
import json
from contextlib import ExitStack
from pathlib import Path

import bench_olmo_b2_odd_k_shared_request as old
import torch

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_odd_k_runtime import bits_equal, load_paired_parent_vocab_with_odd_k
from drydistill.olmo_rope import olmo_layer_rope

ROOT = old.ROOT.parent / "deployment_loader"
LOCK = ROOT / "protocol.json"
LEASE = Path("/tmp/dry_disutil_20261218/cuda6.lease")
PACKAGE = "/tmp/dry_disutil_20261218/olmo_odd_k_segments/deployment_bundle/manifest.json"


def freeze(manifest):
    source = old.freeze(Path(PACKAGE).parents[1] / "segment_replay.so")
    identity = source["models"]["rank384_real_attention"]
    cases = {}
    for cohort, length in (("c4", 640), ("pg19", 1280)):
        case = source["cases"][cohort]
        cases[cohort] = {"length": length, "requests": [r | {"ids": r["ids"][:length + 31]} for r in case["requests"]]}
    paths = (Path(__file__), Path("src/drydistill/olmo_odd_k_runtime.py"), old.LOCK, manifest)
    proof = {"sha256": {str(p): sha256(p) for p in paths}, "identity": identity, "cases": cases,
             "device": "cuda:6", "graph_layer_zero_based": 31,
             "scope": "No timing. Same physical checkpoint through normal native SDPA, two shape-specific CUDA "
                      "paths; compare every BF16 logit and effective KV hash for fixed/free 32-position traces. "
                      "Forward hooks audit actual registered projection entry and decode fallback. The fixed layer "
                      "32 is also captured on an explicitly prepared nondefault stream and compared against native, "
                      "while a new unprepared stream must fall back. Graph tests are projection-level only."}
    ROOT.mkdir(exist_ok=True)
    if LOCK.exists() and json.loads(LOCK.read_text()) != proof:
        raise ValueError("The explicit runtime proof has changed")
    save(LOCK, proof)
    return proof


def observe_full(model, runtime, case, device):
    prior = old.long.old.prior
    cpu, suffix = old.long.current.tensor_inputs(case, 2, device)
    ids = prior.common.upload(cpu, device)
    stream = torch.cuda.current_stream(device)
    notes = {}
    for stage, forced in (("fixed", suffix), ("free", None)):
        certificate = runtime._streams.pop(stream)
        try:
            native = prior.native_trace(model, ids, forced)
        finally:
            runtime._streams[stream] = certificate
        calls = set()
        explicitly_native = set()

        def mark(layer, projection, args):
            projection_shape = tuple(args[0].shape)
            use = runtime._resolve(layer, projection, args[0])
            if use is None and projection_shape[1] == 1:
                explicitly_native.add(layer)
            if use is not None:
                calls.add(layer)

        with ExitStack() as scope:
            for layer, (projection, _, _) in runtime._weights.items():
                def inspect(module, args, layer=layer):
                    mark(layer, module, args)

                scope.callback(projection.register_forward_pre_hook(inspect).remove)
            optimized = prior.native_trace(model, ids, forced)
        notes[stage] = {"proof": old.matched.parity_trace(native, optimized),
                        "registered_prefill_layers": sorted(i + 1 for i in calls),
                        "registered_decode_fallback_layers": sorted(i + 1 for i in explicitly_native)}
    return notes


def observe_graph(runtime, layer, device):
    side = torch.cuda.Stream(device=device)
    caller = torch.cuda.current_stream(device)
    side.wait_stream(caller)
    checks = {}
    with torch.cuda.stream(side):
        projection, _, _ = runtime._weights[layer]
        hidden = torch.randn((2, 640, 4096), dtype=torch.bfloat16, device=device)
        checks["unprepared_stream_is_native"] = runtime._resolve(layer, projection, hidden) is None
        native = projection(hidden)
        notes = runtime.prepare_stream(graph=True)
        checks["graph_certification"] = notes
        for length in (640, 1280):
            if length == 1280:
                hidden = torch.randn((2, length, 4096), dtype=torch.bfloat16, device=device)
                saved = runtime._streams.pop(side)
                try:
                    native = projection(hidden)
                finally:
                    runtime._streams[side] = saved
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                applied = runtime._resolve(layer, projection, hidden) is not None
                output = projection(hidden)
            graph.replay()
            torch.cuda.synchronize(device)
            checks[str(length)] = {"registered_graph_applied": applied, "entire_normalized_input_exact": bits_equal(output, native)}
    caller.wait_stream(side)
    return checks


@torch.inference_mode()
def run(manifest, plan):
    with LEASE.open("r+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "result.json"
        if path.exists():
            raise FileExistsError(path)
        device = torch.device(plan["device"])
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        model = load_paired_parent_vocab_with_odd_k(plan["identity"]["path"], device, manifest=manifest)
        runtime = model.odd_k_runtime
        if runtime is None:
            raise RuntimeError(model.odd_k_status)
        report = {"protocol_sha256": sha256(LOCK), "model_status": model.odd_k_status,
                  "loader_certification": runtime.certification.copy(), "real_sequences": {}}
        save(path, report)
        print("real loader ready", model.odd_k_status, flush=True)
        with olmo_layer_rope(model):
            for cohort, case in plan["cases"].items():
                details = observe_full(model, runtime, case, device)
                report["real_sequences"][cohort] = details
                print(cohort, {x: (q["proof"]["exact"], len(q["registered_prefill_layers"]))
                               for x, q in details.items()}, flush=True)
                save(path, report)
        report["graph"] = observe_graph(runtime, plan["graph_layer_zero_based"], device)
        print("graph", {k: v for k, v in report["graph"].items() if k != "graph_certification"}, flush=True)
        save(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--manifest", type=Path, default=PACKAGE)
    args = parser.parse_args()
    protocol = freeze(args.manifest)
    print("loader protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(args.manifest, protocol)
