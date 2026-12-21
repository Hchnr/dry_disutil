"""Test a bounded set of exact 32B projection replacements at the full native entry."""

import argparse
import fcntl
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from time import monotonic
from unittest.mock import patch

import export_olmo32b_quartet_standalone as release
import numpy as np
import torch
from probe_olmo32b_serial_projection import NATIVE, Kernel
from probe_olmo_b2_odd_k_segments import profile
from score_sharded_olmo_qk import source_index
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.eval_report import interval
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

BASE = release.LANGUAGE / "resident_streaming"
LOCAL = BASE / "serial_projection"
REPORT = BASE / "serial_prefill_native"
BINARY = release.ROOT / "quartet_ffn_protection/serial_projection/serial_projection.so"
TRACE_DIR = BINARY.parent / "multigpu"
REPEATS = 12
EXACT_STEPS = 6


def read(path):
    return json.loads(path.read_text())


def freeze(devices):
    source = read(LOCAL / "result.json")
    local = read(LOCAL / "protocol.json")
    if (not source["complete"] or source["protocol_sha256"] != sha256(LOCAL / "protocol.json")
            or local["kernel_sha256"] != sha256(BINARY)):
        raise ValueError("All local arithmetic probes must be sealed before the native experiment")
    picked = [row for row in source["observations"] if "timing" in row]
    config = read(BASE / "protocol.json")
    if len(picked) != 11:
        raise ValueError("Keep precisely the arithmetically qualified projection shapes")
    names = source_index(release.DEFAULT_PACKAGE)
    for row in picked:
        name = row["name"]
        parts = name.split(".")
        if (name not in names or len(parts) != 6 or parts[:2] != ["model", "layers"]
                or parts[3] != "self_attn" or parts[4] not in ("q_proj", "k_proj") or parts[-1] != "weight"):
            raise ValueError(f"Unexpected prequalified projection in the physical index: {name}")
    start = {
        "input_receipt": sha256(BASE / "protocol.json"),
        "package_sha256": sha256(release.DEFAULT_PACKAGE / "standalone.json"),
        "local_validations": sha256(LOCAL / "result.json"),
        "binary_sha256": sha256(BINARY),
        "code_sha256": sha256(Path(__file__)),
        "placements": [str(d) for d in devices],
        "split": 32,
        "requests": [{key: case[key] for key in ("name", "documents", "length")} for case in config["requests"]],
        "prefill_only": True,
        "exact_steps": EXACT_STEPS,
        "ttft_paired_rounds": REPEATS,
        "scope": "Only candidates with zero local mismatches in the original depth-5120 protocol. "
                 "On the actual placement re-confirm native CTA/kernel/split and zero BF16 projection error. "
                 "Reject failed candidates. Test paired whole-prefill time only after real native greedy and "
                 "valid post-decode cache parity. The two roles use the same checkpoint, no teacher timing.",
    }
    initial = REPORT / "initial_lookup_protocol.json"
    if initial.exists():
        start["initial_no_scoring_lock_sha256"] = sha256(initial)
        start["initial_failure"] = "The projection-name lookup failed before measuring or qualifying any request."
    unguarded = REPORT / "unguarded_multidevice_protocol.json"
    if unguarded.exists():
        start["unguarded_no_scoring_lock_sha256"] = sha256(unguarded)
        start["unguarded_failure"] = "The dispatch probe passed; the first whole-request check did not finish."
    REPORT.mkdir(exist_ok=True)
    TRACE_DIR.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and read(lock) != start:
        raise ValueError("Native 32B serial-prefill experiment changed")
    if not lock.exists():
        save(lock, start)
    return config["requests"], picked


def runtime_forward(projection, kernel, spec):
    original = projection.forward
    shape, tile, parts = spec

    def run(x):
        weight = projection.weight
        if (tuple(x.shape) != shape or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or x.device != weight.device or torch.is_grad_enabled()):
            return original(x)
        # The ctypes CUDA launch needs the same current device as the input stream.
        with torch.cuda.device(x.device):
            thin = kernel.projection(x, weight[:-1] if projection.diagonal else weight, tile, parts)
        count = projection.keep.numel()
        dense = thin.new_zeros((*thin.shape[:-1], projection.out_features))
        dense.index_copy_(-1, projection.keep, thin[..., :count])
        if projection.rank:
            energy = thin[..., count:].float().square().sum(-1)
            if projection.diagonal:
                energy = energy + x.float().square() @ weight[-1].float().square()
            dense[..., projection.energy_slot] = energy.sqrt().to(thin.dtype)
        return dense

    return run


@contextmanager
def enabled(entries, kernel):
    with ExitStack() as stack:
        for module, spec in entries:
            stack.enter_context(patch.object(module, "forward", runtime_forward(module, kernel, spec)))
        yield


def configure(model, prompt, picks, kernel):
    audit, entries = [], []
    for job in picks:
        projection = model.get_submodule(job["name"].removesuffix(".weight"))
        weight = projection.weight
        device = weight.device
        thin = weight[:-1] if projection.diagonal else weight
        with torch.cuda.device(device):
            hidden = model.get_input_embeddings()(prompt).to(device).contiguous()
            if list(hidden.shape) != job["shape"] or thin.size(0) != job["width"]:
                raise ValueError("The native placement changed the selected operator shape")
            direct = F.linear(hidden, thin)
            events = [e for e in profile(hidden, thin, TRACE_DIR) if e.get("args", {}).get("grid")]
            found = [(e, NATIVE.search(e["name"])) for e in events]
            matched = [(e, pattern) for e, pattern in found if pattern]
            row = {"name": job["name"], "device": str(device), "native_kernels":
                   [{"name": e["name"], "grid": e["args"]["grid"]} for e in events]}
            if len(matched) == 1:
                node, match = matched[0]
                tile, parts = int(match.group(1)), node["args"]["grid"][2]
                bits = kernel.projection(hidden, thin, tile, parts)
                error = int((bits.view(torch.int16) != direct.view(torch.int16)).sum())
                row.update(mismatches=error, attempted_coordinates=bits.numel(), tile=tile, split=parts)
                if error == 0:
                    entries.append((projection, (tuple(hidden.shape), tile, parts)))
            audit.append(row)
    return entries, audit


def sync(devices):
    for device in devices:
        torch.cuda.synchronize(device)


@torch.inference_mode()
def native_request(net, prompt, entries, kernel, use_runtime, steps, devices):
    sync(devices)
    started = monotonic()
    with enabled(entries, kernel) if use_runtime else ExitStack():
        state = net(input_ids=prompt, use_cache=True, logits_to_keep=1)
    cached = state.past_key_values
    chosen = state.logits[:, -1].argmax(-1, keepdim=True)
    first = chosen.flatten().tolist()
    latency = (monotonic() - started) * 1000
    outputs = [first]
    logits = [state.logits]
    for _ in range(1, steps):
        state = net(input_ids=chosen, past_key_values=cached, use_cache=True, logits_to_keep=1)
        chosen = state.logits[:, -1].argmax(-1, keepdim=True)
        cached = state.past_key_values
        outputs.append(chosen.flatten().tolist())
        logits.append(state.logits)
    return latency, outputs, logits, cached


def exact(reference, test):
    if reference[1] != test[1]:
        raise ValueError("The staged exact-prefill route changed an actual generated ID")
    n = 0
    for a, b in zip(reference[2], test[2], strict=True):
        if a.dtype != torch.bfloat16 or not a.view(torch.uint8).equal(b.view(torch.uint8)):
            raise ValueError("The staged exact-prefill route changed complete BF16 logits")
        n += a.numel()
    k = 0
    a, b = (role[3] for role in (reference, test))
    if a.get_seq_length() != b.get_seq_length() or len(a.layers) != 64:
        raise ValueError("Unexpected native cache length during the exactness gate")
    for i, (left, right) in enumerate(zip(a.layers, b.layers, strict=True)):
        for attr in ("keys", "values"):
            x, y = getattr(left, attr), getattr(right, attr)
            if x.shape != y.shape or x.dtype != y.dtype or not x.contiguous().view(torch.uint8).equal(
                y.contiguous().view(torch.uint8)
            ):
                raise ValueError(f"Serial prefill changed verified {attr}, layer {i + 1}")
            k += x.numel()
    return {"bitwise_full_logit_values": n, "effective_KV_elements": k, "layers": len(a.layers),
            "valid_cache_length": a.get_seq_length(), "actual_ids": reference[1]}


@torch.inference_mode()
def run(devices):
    cases, defined = freeze(devices)
    model = release.load_standalone(release.DEFAULT_PACKAGE, [str(d) for d in devices], split_at=32)
    kernel = Kernel(BINARY)
    output = {}
    rng = np.random.default_rng(20261220)
    with olmo_layer_rope(model):
        for case in cases:
            name = case["name"]
            ids = torch.tensor(case["ids"], device=devices[0])
            choices = [p for p in defined if p["case"] == name]
            selections, dispatch = configure(model, ids, choices, kernel)
            save(REPORT / f"{name}_dispatch.json", {"registered_count": len(selections), "dispatch": dispatch})
            if not selections:
                raise ValueError("No prequalified projection shape transferred to the native model")
            print("Serial native dispatch", name, len(selections), flush=True)
            base = native_request(model, ids, selections, kernel, False, EXACT_STEPS, devices)
            print("Serial native reference returned", name, flush=True)
            test = native_request(model, ids, selections, kernel, True, EXACT_STEPS, devices)
            gate = exact(base, test)
            gate.update(registered_count=len(selections))
            save(REPORT / f"{name}_exactness.json", gate)
            first = gate["actual_ids"][0]
            del base, test
            print("Serial native exact prefill", name, len(selections), gate["bitwise_full_logit_values"], flush=True)
            samples = []
            for i in range(REPEATS + 2):
                roles = ("reference", "serial") if i % 2 == 0 else ("serial", "reference")
                result = {}
                for role in roles:
                    ttft, generated, _, _ = native_request(model, ids, selections, kernel, role == "serial", 1, devices)
                    if generated[0] != first:
                        raise ValueError("Timed prefill changed the audited first native token")
                    result[role] = ttft
                if i >= 2:
                    samples.append(result)
                    save(REPORT / f"{name}_ttft_raw.json", samples)
            values = np.array([100 * (r["serial"] / r["reference"] - 1) for r in samples])
            draws = np.median(values[rng.integers(len(values), size=(10_000, len(values)))], axis=1)
            output[name] = {"exact": gate, "native_median_ms": median(r["reference"] for r in samples),
                            "serial_median_ms": median(r["serial"] for r in samples),
                            "ttft_relative_pct": float(np.median(values)), "ci95_pct": interval(draws)}
            save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "paired": output})
            print("Serial native first token", name, output[name], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices", nargs=2, type=int, default=(3, 5))
    args = cli.parse_args()
    if len(set(args.devices)) != 2:
        raise ValueError("The native proof needs two distinct resident CUDA devices")
    devices = [torch.device(f"cuda:{i}") for i in args.devices]
    with ExitStack() as leases:
        for index in sorted(args.devices):
            lease = leases.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(devices[0])
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(devices)
