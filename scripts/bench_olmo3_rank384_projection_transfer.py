"""Qualify native split-K projection replay on the rank-384 checkpoint, then measure held prompts."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import partial
from itertools import permutations
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import bench_olmo3_bounded_slot_projection as bounded
import bench_olmo3_ragged_slot_delivery as serving
import bench_olmo3_rank384_unique_prefill as protocol
import bench_olmo3_slot_projection_dispatch as registry
import bench_olmo_paired_parent_real_attention as matched
import numpy as np
import pynvml
import torch
from bench_olmo_vocab_tail_embedded_prefill import parity_trace, trace

from drydistill import olmo3_slot_prefill_rotary as geometry
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo3_bounded_slot_projection import BoundedSlotProjectionKernel
from drydistill.olmo3_rank8_slot_prefill import Rank8SlotPrefillRotary
from drydistill.olmo3_slot_projection_dispatch import ProjectionPlan, SlotProjectionDispatch
from drydistill.olmo3_slot_shared_rms_rope import SharedRMSRoPE, SharedSlotPrefillRotary
from drydistill.olmo_rope import olmo_layer_rope

CAP = 64 * 2**20
ARMS = ("teacher_cta", "student_rank8", "student_dispatch")


def inputs(args):
    parent = protocol.read(args.parent / "protocol.json")
    witness = protocol.read(args.parent / "outcome.json")
    if not witness["exact"] or sha256(args.parent / "protocol.json") != witness["protocol_sha256"]:
        raise ValueError("Expected the prior original-qualified independent serving protocol")
    n = max(map(int, parent["cases"]))
    doc = parent["cases"][str(n)]
    prior = protocol.cold.REFERENCE / args.domain / "protocol.json"
    history = protocol.read(prior)["documents"]
    proposal = max(history.values(), key=lambda value: len(value["prompt"]))
    if (proposal["id"] in {r["id"] for r in parent["cases"].values()}
            or not set(bounded.windows(proposal["prompt"][:n])).isdisjoint(bounded.windows(doc["prompt"]))
            or len(proposal["prompt"]) < n):
        raise ValueError("Projection selection must use an independent ordinary document")
    qualify = {"id": proposal["id"], "prompt": proposal["prompt"][:n]}
    paths = (Path(__file__), Path(registry.__file__), args.parent / "protocol.json", args.parent / "outcome.json",
             args.parent / str(n) / "outcome.json", prior, args.binary, args.rms_binary,
             Path("src/drydistill/olmo3_bounded_slot_projection.py"),
             Path("src/drydistill/olmo3_rank8_slot_prefill.py"))
    return {"domain": args.domain, "gpu": args.gpu, "rows": n, "qualification": qualify, "held": doc,
            "models": parent["models"], "workspace_bytes": CAP, "orders": [list(x) for x in permutations(ARMS)] * 2,
            "sha256": {str(p): sha256(p) for p in paths},
            "scope": "Native dispatch and split-K order qualification with one independent premise and seeded "
                     "wide-exponent BF16. Measure a distinct held true input at the same length with native "
                     "full logits and cache proof. Fit no weights; reuse at most 64 MiB scratch."}


def checked_weight(role, info, device):
    if any(sha256(Path(info["path"]) / f) != h for f, h in info["sha256"].items()):
        raise ValueError("Physical qualification changed")
    return matched.Weight(role, info, device)


def qualify(args, plan, device, rms, check):
    weight = checked_weight(matched.CANDIDATE, plan["models"]["student"], device)
    runtime = Rank8SlotPrefillRotary(weight.model, rms)
    weights = registry.projection_weights(runtime)
    lookup = {w.data_ptr(): label for label, w in weights.items()}
    ids = torch.tensor([plan["qualification"]["prompt"]], device=device)
    service = SimpleNamespace(prefill=lambda x, _: weight.model(x, use_cache=True, logits_to_keep=1))
    kernel = BoundedSlotProjectionKernel(args.binary, device, CAP)
    rng = torch.Generator(device=device).manual_seed(registry.SEED)
    artificial = torch.randn((1, plan["rows"], 4096), device=device, generator=rng, dtype=torch.bfloat16)
    artificial *= torch.exp2(torch.randint(-6, 7, (1, plan["rows"], 1), device=device, generator=rng).float())
    with olmo_layer_rope(weight.model):
        frames, dispatch = registry.collect(service, runtime, ids, lookup, profile=True)
        values, choices = {}, {}
        for name, (hidden, reference) in frames.items():
            check()
            selected, candidates = registry.choose(kernel, hidden, reference, artificial, weights[name], dispatch[name])
            values[name] = {"native": dispatch[name], "comparisons": candidates, "elements": reference.numel()}
            if selected is not None:
                choices[name] = asdict(selected)
    location = args.output / "qualification.json"
    save(location, {"plans": choices, "measurements": values, "protocol_sha256": sha256(args.output / "protocol.json"),
                    "workspace_bytes": 0 if kernel.workspace is None else kernel.workspace.nbytes})
    print(args.domain, plan["rows"], len(choices), "own reductions qualified", flush=True)


@contextmanager
def active(runtime, dispatch):
    with runtime.active(), patch.object(geometry, "F", SimpleNamespace(linear=dispatch.linear)):
        yield


def run(args, plan, device, rms, check):
    path = args.output / "qualification.json"
    receipt = protocol.read(path)
    if receipt["protocol_sha256"] != sha256(args.output / "protocol.json"):
        raise ValueError("Native projection qualification used a different protocol")
    choices = receipt["plans"]
    if not choices:
        save(args.output / "outcome.json", {"qualified_count": 0, "qualification_sha256": sha256(path)})
        return
    models = {"teacher": checked_weight("teacher", plan["models"]["teacher"], device),
              "student": checked_weight(matched.CANDIDATE, plan["models"]["student"], device)}
    cpu = torch.tensor([plan["held"]["prompt"]], dtype=torch.long, pin_memory=True)
    cpu_seed = torch.ones(cpu.shape, dtype=torch.long, pin_memory=True)
    seed = matched.prior.common.upload(cpu_seed, device)
    held = matched.prior.common.upload(cpu, device)
    suffix = torch.tensor(plan["held"]["continuation"], device=device).reshape(protocol.STEPS - 1, 1, 1)
    with ExitStack() as scope:
        for weight in models.values():
            scope.enter_context(olmo_layer_rope(weight.model))
        bases = {role: matched.Graph(w, cpu, cpu_seed) for role, w in models.items()}
        dense = SharedSlotPrefillRotary(models["teacher"].model, rms, dense=True)
        compact = Rank8SlotPrefillRotary(models["student"].model, rms)
        weights = registry.projection_weights(compact)
        kernel = BoundedSlotProjectionKernel(args.binary, device, CAP)
        chosen = {name: ProjectionPlan(**item) for name, item in choices.items()}
        n = plan["rows"]
        kernel.reserve(max(kernel.workspace_elements(n, weights[k].shape[0], p) for k, p in chosen.items()))
        dispatch = SlotProjectionDispatch(kernel, {(weights[k].data_ptr(), n): p for k, p in chosen.items()})
        variants = {"teacher_cta": protocol.Variant(bases["teacher"], seed, dense.active),
                    "student_rank8": protocol.Variant(bases["student"], seed, compact.active),
                    "student_dispatch": protocol.Variant(bases["student"], seed, partial(active, compact, dispatch))}
        if dispatch.used != 3 * len(choices):
            raise ValueError("The measured graph failed to capture every registered projection")
        proofs = {}
        for role, weight in models.items():
            proofs[role] = {}
            for kind, forced in (("fixed", suffix), ("free", None)):
                weight.install(False)
                source = matched.prior.native_trace(weight.model, held, forced)
                weight.install(True)
                for name in (a for a in ARMS if a.startswith(role)):
                    got = trace(weight.model, variants[name].prefill, bases[role].decode, cpu, forced)
                    proof = parity_trace(source, got)
                    proofs[role].setdefault(name, {})[kind] = proof
                    save(args.output / "parity.json", proofs)
                    if not matched.proof_ok(proof, 1, n):
                        raise ValueError(f"The held original native output or K/V differs for {name}/{kind}")
        print(args.domain, n, "held exact native requests", flush=True)
        for a in ARMS:
            variants[a].measure(cpu, suffix)
        rows = []
        for order in plan["orders"]:
            records = {}
            for name in order:
                check()
                r = variants[name].measure(cpu, suffix)
                check()
                if r["ids"] != proofs[name.split("_")[0]][name]["fixed"]["old_ids"]:
                    raise ValueError("A timed request changed held native delivery")
                records[name] = r
            rows.append({"order": order, "arms": records})
            save(args.output / "rounds.json", rows)
    rng = np.random.default_rng(serving.SEED)
    result = {}
    for key in protocol.METRICS:
        v = {a: [r["arms"][a][key] for r in rows] for a in ARMS}
        result[key] = {"median": {a: median(x) for a, x in v.items()},
                       "paired": {f"{a}_vs_{b}": serving.ratio_ci(
                           [100 * (x / y - 1) for x, y in zip(v[a], v[b], strict=True)], rng)
                           for a, b in (("student_dispatch", "student_rank8"), ("student_dispatch", "teacher_cta"),
                                        ("student_rank8", "teacher_cta")) if min(v[b]) > 0}}
    save(args.output / "result.json", result)
    save(args.output / "outcome.json", {"exact": True, "qualified_count": len(choices),
                                       "workspace_bytes": kernel.workspace.nbytes,
                                       "pins": {k: sha256(args.output / k) for k in ("protocol.json", "qualification.json",
                                                                                     "parity.json", "rounds.json", "result.json")}})


@torch.inference_mode()
def main(args):
    plan = inputs(args)
    path = args.output / "protocol.json"
    if path.exists():
        if protocol.read(path) != plan:
            raise ValueError("The frozen dispatch protocol changed")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        save(path, plan)
    if args.plan_only:
        return
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.empty(1, device=device)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    owner = [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]

    def exclusive():
        if len(owner) != 1 or [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)] != owner:
            raise RuntimeError("The local probe and serving timing require an exclusive compute PID")

    try:
        exclusive()
        rms = SharedRMSRoPE(args.rms_binary, device, cooperative=True)
        (qualify if args.qualify else run)(args, plan, device, rms, exclusive)
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=("pg19", "c4"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    for name in ("parent", "output", "binary", "rms-binary"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--qualify", action="store_true")
    main(parser.parse_args())
