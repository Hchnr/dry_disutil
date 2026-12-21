"""Qualify the existing exact Q/K dispatcher on fixed native Math3.1 requests."""

import argparse
import fcntl
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from drydistill import query_compact as compact
from drydistill.olmo3_slot_projection_dispatch import (
    ProjectionPlan,
    SlotProjectionDispatch,
    SlotProjectionKernel,
)
from scripts import bench_olmo3_slot_projection_dispatch as registry
from scripts import bench_olmo31_action_tail5098_native as native
from scripts.ifeval_run import sha, verify, write_json

REPORT = native.REPORT / "exact_slot_projection"
LOCK = REPORT / "protocol.json"
QUAL = REPORT / "registration.json"
TIMES = REPORT / "timing.json"
BINARY = Path("/tmp/dry_disutil_20261218/olmo3_slot_projection_build/slot_projection_pitched.so")
BINARY_SHA = "1e4d0a2f46fcbfc0a668045d9c2d00a36c14e003dc8331a9a8e57b2f44a15f35"
PRIOR = Path("reports/query_compact/olmo3_slot_projection_dispatch/pg19_qualification/protocol.json")
ROLES = ("action_5098", "dense")
REPEATS = 8
READ = native.READ


def freeze():
    primary = native.freeze()
    verify(BINARY, BINARY_SHA)
    if READ(PRIOR)["sha256"][str(BINARY)] != BINARY_SHA:
        raise ValueError("The original exact Hopper binary changed")
    paths = (
        Path(__file__),
        Path(registry.__file__),
        Path(native.__file__),
        native.LOCK,
        PRIOR,
        BINARY,
        Path("src/drydistill/query_compact.py"),
        Path("src/drydistill/olmo3_slot_projection_dispatch.py"),
        Path("scripts/olmo3_slot_parallel_projection.cu"),
    )
    p = {
        "pins": {str(f): sha(f) for f in paths},
        "cases": ["pg19_short", "c4_short", "pg19_long", "c4_long"],
        "roles": list(ROLES),
        "local_minimum_speedup_fraction": registry.MIN_SPEEDUP,
        "rounds_per_case_per_mode": REPEATS,
        "scope": (
            "Same B1 Flash prefill and decode graph as original deployment. Only Q/K linear calls during "
            "prefill may dispatch known exact Hopper reduction shapes. For each length, check real PG19 "
            "activation and seeded exponent probe, require local eager improvement at least 5%, and "
            "independently test the same action or dense matrices on C4 activations. No dispatched decode "
            "changes. Verify every full output logit, actual output ID and every valid prefill and final "
            "K/V element in fixed and free modes before timing. Qualify each model independently with "
            "the same predeclared rules."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and READ(LOCK) != p:
        raise ValueError("The frozen slot projection experiment changed")
    if not LOCK.exists():
        write_json(LOCK, p)
    return p, primary


def projections(decoder):
    return {
        f"slot_qk_{i + 1:02d}_{side}": getattr(layer.self_attn, side.lower() + "_proj")
        for i, layer in enumerate(decoder.model.model.layers)
        for side in ("Q", "K")
    }


def effective_weights(modules):
    return {
        label: layer.weight[:-1] if getattr(layer, "diagonal", False) else layer.weight
        for label, layer in modules.items()
    }


@contextmanager
def intercept(modules, linear):
    if all(isinstance(block, compact.CompactProjection) for block in modules.values()):
        with patch.object(compact, "F", SimpleNamespace(linear=linear)):
            yield
    elif all(isinstance(block, torch.nn.Linear) and block.bias is None for block in modules.values()):
        with ExitStack() as context:
            for block in modules.values():

                def call(hidden, weight=block.weight):
                    return linear(hidden, weight)

                context.enter_context(patch.object(block, "forward", call))
            yield
    else:
        raise ValueError("Unexpected mixture of dense and compact Q/K projection classes")


def collect(decoder, modules, weights, ids, *, profile=False):
    frames = {}
    names = {w.data_ptr(): label for label, w in weights.items()}

    def linear(hidden, weight):
        name = names[weight.data_ptr()]
        with torch.profiler.record_function(name) if profile else nullcontext():
            output = F.linear(hidden, weight)
        frames[name] = hidden, output
        return output

    traces = {}
    with intercept(modules, linear):
        if profile:
            with TemporaryDirectory(prefix="action-slot-") as place:
                with torch.profiler.profile(
                    activities=(torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA)
                ) as trace:
                    decoder.prefill([ids], [0])
                    torch.cuda.synchronize(decoder.device)
                f = Path(place) / "trace.json"
                trace.export_chrome_trace(str(f))
                traces = registry.kernels_from_trace(f)
        else:
            decoder.prefill([ids], [0])
    if set(frames) != set(modules) or (profile and set(traces) != set(modules)):
        raise ValueError(
            "Native prefill did not emit the complete expected 64 Q/K projection instrumentation"
        )
    return frames, traces


@torch.inference_mode()
def qualify(primary):
    proof = {}
    for role in ROLES:
        decoder, _ = native.load(primary, role, torch.device("cuda:7"))
        modules = projections(decoder)
        weights = effective_weights(modules)
        kernel = SlotProjectionKernel(BINARY, decoder.device)
        generator = torch.Generator(device=decoder.device).manual_seed(registry.SEED)
        counts, by_width = {}, {}
        for band in native.LENGTHS:
            ids = primary["cases"][f"pg19_{band}"]["prompt"]
            held = primary["cases"][f"c4_{band}"]["prompt"]
            rows = len(ids)
            decoder.prefill([ids], [0])
            frames, launch = collect(decoder, modules, weights, ids, profile=True)
            seeded = torch.randn(
                (1, rows, 4096), device=decoder.device, dtype=torch.bfloat16, generator=generator
            )
            exponent = torch.randint(-6, 7, (1, rows, 1), device=decoder.device, generator=generator)
            seeded.mul_(torch.exp2(exponent.float()).to(torch.bfloat16))
            chosen, details = {}, {}
            for name, (hidden, ref) in frames.items():
                best, attempts = registry.choose(kernel, hidden, ref, seeded, weights[name], launch[name])
                if best is not None:
                    chosen[name] = best
                details[name] = {"native_kernels": launch[name], "attempts": attempts}
            del frames, seeded
            check_frames, _ = collect(decoder, modules, weights, held)
            accepted = {}
            for name, plan in chosen.items():
                hidden, reference = check_frames[name]
                different = registry.check(kernel.project(hidden, weights[name], plan), reference)
                details[name]["independent_c4_different_bits"] = different
                if different == 0:
                    accepted[name] = asdict(plan)
            by_width[str(rows)] = {"accepted": accepted, "projections": details}
            counts[str(rows)] = len(accepted)
            del check_frames
            print("Qualified exact dispatch sites", role, rows, len(accepted), flush=True)
        proof[role] = {"accepted_per_width": counts, "by_width": by_width}
        del decoder, modules, weights, kernel
        torch.cuda.empty_cache()
    write_json(QUAL, {"protocol_sha256": sha(LOCK), "roles": proof})
    print(QUAL, sha(QUAL), flush=True)


def install(decoder, qualified):
    modules = projections(decoder)
    weights = effective_weights(modules)
    kernels = SlotProjectionKernel(BINARY, decoder.device)
    mapping = {
        (weights[label].data_ptr(), int(width)): ProjectionPlan(**p)
        for width, packet in qualified["by_width"].items()
        for label, p in packet["accepted"].items()
    }
    needed = max(
        (
            policy.parts * n * ((weights[label].shape[0] + 7) // 8 * 8)
            for n_str, packet in qualified["by_width"].items()
            for label in packet["accepted"]
            for n in (int(n_str),)
            for policy in (mapping[weights[label].data_ptr(), n],)
        ),
        default=0,
    )
    if needed:
        kernels.reserve(needed)
    return modules, SlotProjectionDispatch(kernels, mapping), needed * 4


@contextmanager
def optimized(decoder, arm):
    modules, dispatch, _ = arm
    prefill = decoder.prefill

    def replacement(prompts, slots):
        covered = dispatch.used
        rows = len(prompts[0])
        expected = sum(length == rows for _, length in dispatch.phases)
        with intercept(modules, dispatch.linear):
            logits = prefill(prompts, slots)
        if dispatch.used - covered != expected:
            raise ValueError("Qualified Q/K projection site did not actually dispatch")
        return logits

    with patch.object(decoder, "prefill", replacement):
        yield


def trace(decoder, case, mode, before=None):
    prefix, forced = case["prompt"], case["fixed_continuation"]
    first = decoder.prefill([prefix], [0])
    logits = [first.clone()]
    ids = [first.argmax(-1).item()]
    staged = cache_pair(decoder, len(prefix), None if before is None else before["prefill"])
    for i in range(native.STEPS - 1):
        if mode == "greedy" and ids[-1] in native.STOPS:
            break
        token = forced[i] if mode == "fixed" else ids[-1]
        ids.extend(decoder.step([token], [len(prefix) + i]))
        logits.append(decoder.decode_logits[:1].clone())
    final = cache_pair(decoder, len(prefix) + len(ids) - 1, None if before is None else before["final"])
    scores = torch.cat(logits)
    if before is not None and (ids != before["ids"] or registry.check(scores, before["logits"]) != 0):
        raise ValueError("Optimized same-weight trajectory or its full BF16 logits diverged")
    return {"prefill": staged, "final": final, "ids": ids, "logits": scores}


def cache_pair(decoder, stop, before):
    views = [layer[:, 0, :stop] for layer in decoder.cache]
    if before is None:
        return [view.clone() for view in views]
    if any(
        not torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(views, before, strict=True)
    ):
        raise ValueError("A valid K/V element changed across exact projection paths")
    return sum(a.numel() for a in views)


def statistics(raw):
    rng = np.random.default_rng(167700)
    samples = rng.integers(REPEATS, size=(10000, REPEATS))
    result = {}
    keys = ("ttft_ms", "tpot_ms", "request_ms", "request_tokens_per_second", "request_incremental_peak_bytes")
    for mode, cases in raw["records"].items():
        result[mode] = {}
        for name, rounds in cases.items():
            summary = {role: {} for role in rounds[0]}
            for role in summary:
                summary[role] = {k: float(median(row[role][k] for row in rounds)) for k in keys}
            paired = {}
            for new, old in (
                ("action_5098_opt", "action_5098_native"),
                ("dense_opt", "dense_native"),
                ("action_5098_opt", "dense_opt"),
                ("action_5098_opt", "dense_native"),
            ):
                if new not in summary or old not in summary:
                    continue
                paired[f"{new}_vs_{old}"] = {}
                for key in keys[:-1]:
                    a, b = (np.asarray([row[role][key] for row in rounds]) for role in (old, new))
                    draw = 100 * (np.median(b[samples], axis=1) / np.median(a[samples], axis=1) - 1)
                    paired[f"{new}_vs_{old}"][key] = {
                        "delta_pct": 100 * (float(np.median(b)) / float(np.median(a)) - 1),
                        "paired_ci95_pct": np.quantile(draw, (0.025, 0.975)).tolist(),
                    }
            result[mode][name] = {"medians": summary, "paired": paired}
    return result


@torch.inference_mode()
def run(primary):
    receipt = READ(QUAL)
    verify(LOCK, receipt["protocol_sha256"])
    roles = receipt["roles"]
    if not any(roles["action_5098"]["accepted_per_width"].values()):
        write_json(
            TIMES,
            {
                "protocol_sha256": sha(LOCK),
                "registry_sha256": sha(QUAL),
                "status": "no_action_projection_passed_exact_local_admission",
                "coverage": {r: v["accepted_per_width"] for r, v in roles.items()},
            },
        )
        print("No action projection passed the original exact timing gate", flush=True)
        return
    decoders, arms, memory = {}, {}, {}
    device = torch.device("cuda:7")
    for role in ROLES:
        decoders[role], memory[role] = native.load(primary, role, device)
        arms[role] = install(decoders[role], roles[role])
    raw = {
        "protocol_sha256": sha(LOCK),
        "registration_sha256": sha(QUAL),
        "memory": memory,
        "workspace_bytes": {r: args[-1] for r, args in arms.items()},
        "verification": {},
        "records": {},
    }
    for mode in native.MODES:
        raw["records"][mode], raw["verification"][mode] = {}, {}
        for name, case in primary["cases"].items():
            n = str(len(case["prompt"]))
            labels, evidence = [], {}
            for role in ROLES:
                decoder = decoders[role]
                labels.append((role, False))
                expected = trace(decoder, case, mode)
                if roles[role]["accepted_per_width"][n]:
                    labels.append((role, True))
                    with optimized(decoder, arms[role]):
                        observed = trace(decoder, case, mode, before=expected)
                    evidence[role] = {
                        "full_logits_bits_equal": observed["logits"].numel(),
                        "actual_ids_equal": len(observed["ids"]),
                        "prefill_valid_kv_elements_equal": observed["prefill"],
                        "final_valid_kv_elements_equal": observed["final"],
                        "actual_qualified_calls_per_request": roles[role]["accepted_per_width"][n],
                    }
                del expected
            raw["verification"][mode][name] = evidence
            rows = []
            for i in range(REPEATS):
                j = i % len(labels)
                order = labels[j:] + labels[:j]
                if (i // len(labels)) % 2:
                    order = order[::-1]
                result = {}
                for role, opt in order:
                    decoder = decoders[role]
                    with optimized(decoder, arms[role]) if opt else nullcontext():
                        value = native.timed(decoder, case, mode)
                    result[role + ("_opt" if opt else "_native")] = value
                rows.append(result)
            raw["records"][mode][name] = rows
            label = {r: median(row[r]["request_ms"] for row in rows) for r in rows[0]}
            print("Exact timed", mode, name, label, flush=True)
            write_json(TIMES, raw)
    raw["results"] = statistics(raw)
    write_json(TIMES, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualify", "run"))
    args = parser.parse_args()
    frozen, primary = freeze()
    print(LOCK, sha(LOCK), flush=True)
    device = torch.device("cuda:7")
    lease = native.ARTIFACT.native.native.official.linear.WORK.parent / "cuda7.lease"
    with lease.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if args.stage == "qualify":
            native.verified_receipts(primary | {"models": {r: primary["models"][r] for r in ROLES}})
            qualify(primary)
        else:
            run(primary)
