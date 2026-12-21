"""Restore the stock Code delta on execution-relevant activations."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
from time import monotonic

import torch
from compression_nll import load_checkpoint
from query_layered_frontier import write_student
from safetensors import safe_open
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from scripts import olmo31_execution_delta_restore as experiment
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

FIT_LOCK = experiment.REPORT / "fit_protocol.json"
FIT = experiment.REPORT / "fit.json"


def protocol():
    plan = experiment.freeze()
    code = experiment.checked_rows("train", "code31")
    donor = experiment.checked_rows("train", "donor_only")
    cases = {r["row"]["id"]: r for r in plan["train"]}
    if set(code) != set(cases) or set(donor) != set(cases):
        raise ValueError("Paired development coverage changed")
    lost, shared = [], []
    for key, item in cases.items():
        before, after = code[key], donor[key]
        if not before["correct"] or before["finish"] == "length":
            continue
        ids, alternative = before["generated"], after["generated"]
        first = next((i for i, (a, b) in enumerate(zip(ids, alternative)) if a != b), min(len(ids), len(alternative)))
        if not after["correct"] and ids == alternative:
            raise RuntimeError("Identical emitted programs received different execution verdicts")
        begin = max(0, len(ids) - plan["branch_width"]) if after["correct"] else min(first, len(ids) - 1)
        group = shared if after["correct"] else lost
        group.append({"id": key, "input": item["ids"], "continuation": ids, "begin": begin,
                      "end": min(len(ids), begin + plan["branch_width"]), "group": "code",
                      "was_lost": not after["correct"], "donor_verdict": after.get("verdict")})
    archive = experiment.donor.sweep.TRAJECTORIES
    history = read_json(archive)
    math = []
    for item in [r | {"continuation": r["good"]["continuation"]} for r in history["pairs"]] + [
        r for r in history["guards"] if r["domain"] == "math"
    ]:
        ids = item["continuation"]
        math.append({"id": item["id"], "input": item["input"], "continuation": ids,
                     "begin": max(0, len(ids) - plan["math_tail"]), "end": len(ids), "group": "math"})
    if len(math) != 12 or cases.keys() & {r["id"] for r in math}:
        raise ValueError("The original successful mathematical paths changed")
    files = (Path(__file__), archive, experiment.LOCK, experiment.raw("train", "code31"),
             experiment.raw("train", "donor_only"), experiment.receipt("donor_only"), experiment.receipt("code31"))
    proof = {"sources": {str(p): sha(p) for p in files}, "study_sha256": sha(experiment.LOCK),
             "screen": {"prompts": len(cases), "code_real_pass": sum(r["correct"] for r in code.values()),
                        "donor_real_pass": sum(r["correct"] for r in donor.values()), "lost_programs": len(lost),
                        "code_generated": sum(r["total_new"] for r in code.values()),
                        "donor_generated": sum(r["total_new"] for r in donor.values()),
                        "prompt_tokens_per_model": sum(len(r["ids"]) for r in cases.values())},
             "protected": lost[:plan["max_lost"]] + shared[:plan["max_shared"]] + math,
             "constructible": len(lost) >= plan["min_lost"], "uniform": "Adjacent common BF16 endpoints and "
                       "precommitted per-layer random transition order for matching actual squared displacement."}
    return experiment.donor.sweep.topology.budget.energy.previous.seal(FIT_LOCK, proof)


def basis(rows, rank):
    eigenvalues, vectors = torch.linalg.eigh(rows @ rows.T)
    valid = (eigenvalues > eigenvalues[-1] * 1e-6).nonzero().flatten()[-rank:]
    if not valid.numel():
        raise ValueError("Empty protection subspace")
    return torch.linalg.qr((rows.T @ vectors[:, valid]) * eigenvalues[valid].rsqrt(), mode="reduced").Q


def states_at(model, traces, layers, device):
    saved = {i: {"math": [], "code": []} for i in layers}
    pos = None
    tag = "math"
    with ExitStack() as hooks, olmo_layer_rope(model):
        for i in layers:
            def record(module, args, layer=i):
                h = args[0][0, pos].float()
                saved[layer][tag].append((F.normalize(h, dim=1) / h.shape[0]**0.5).cpu())

            hooks.callback(model.model.layers[i].mlp.down_proj.register_forward_pre_hook(record).remove)
        for row in traces:
            tag = row["group"]
            prefix = row["input"]
            pos = torch.arange(len(prefix)-1+row["begin"], len(prefix)-1+row["end"], device=device)
            model.model(input_ids=torch.tensor([prefix + row["continuation"][:-1]], device=device), use_cache=False)
    return saved


def square(tensor):
    return float(tensor.float().square().sum(dtype=torch.float64))


def matched(before, direction, target, seed):
    def endpoint(scale):
        return (before.float() + scale * direction).to(before.dtype)

    lo, hi = 0.0, 1.0
    if square(endpoint(hi).float() - before.float()) < target:
        raise ValueError("Rollback exceeds available donor energy")
    for _ in range(22):
        mid = (lo + hi) / 2
        if square(endpoint(mid).float() - before.float()) <= target:
            lo = mid
        else:
            hi = mid
    left, right = endpoint(lo), endpoint(hi)
    residual = target - square(left.float() - before.float())
    gaps = (left != right).flatten().nonzero().flatten()
    count = 0
    if gaps.numel():
        ref = before.flatten()[gaps].double()
        gains = (right.flatten()[gaps].double() - ref).square() - (left.flatten()[gaps].double() - ref).square()
        if bool((gains < 0).any()):
            raise ValueError("Invalid monotonic BF16 rollback")
        gen = torch.Generator(device=before.device).manual_seed(seed)
        order = torch.randperm(gaps.numel(), device=before.device, generator=gen)
        prefixes = torch.cat((gains.new_zeros(1), gains[order].cumsum(0)))
        count = int((prefixes - residual).abs().argmin())
        chosen = gaps[order[:count]]
        left.flatten()[chosen] = right.flatten()[chosen]
    actual = square(left.float() - before.float())
    if abs(actual - target) > max(target * 0.0025, 1e-10):
        raise ValueError(f"Different actual BF16 rollback energy: {actual} versus {target}")
    return left, {"lower_scale": lo, "higher_scale": hi, "rounding_events": count, "actual_energy": actual}


@torch.inference_mode()
def construct(device):
    plan = experiment.freeze()
    fit = protocol()
    if not fit["constructible"]:
        print("insufficient true execution losses", fit["screen"], flush=True)
        return
    donor = experiment.folder("donor_only")
    verify(donor / "model.safetensors", read_json(experiment.receipt("donor_only"))["weights_sha256"])
    experiment.donor.sweep.topology.verify_source("code31", experiment.donor.sweep.topology.freeze())
    torch.cuda.set_device(device)
    start = monotonic()
    net = load_checkpoint(donor, device)
    layers = plan["layers_zero_based"]
    states = states_at(net, fit["protected"], layers, device)
    dense, original = read_weights(donor), read_weights(experiment.folder("code31"))
    candidates = {role: dense.copy() for role in ("restore", "uniform")}
    audit = {}
    for i in layers:
        name = experiment.donor.sweep.MATRIX.format(i)
        before = dense[name].to(device)
        direction = original[name].to(device).float() - before.float()
        code = torch.cat(states[i]["code"]).to(device)
        math = torch.cat(states[i]["math"]).to(device)
        m = basis(math, plan["math_rank"])
        c = basis(code - (code @ m) @ m.T, plan["code_rank"])
        restored = (before.float() + plan["restore_coefficient"] * ((direction @ c) @ c.T)).to(before.dtype)
        r = restored.float() - before.float()
        base_cost = square(r)
        uniform, info = matched(before, direction, base_cost, 20261219 + i)
        u = uniform.float() - before.float()
        audit[str(i)] = {"code_rank": c.shape[1], "math_rank": m.shape[1], "restore_energy": base_cost,
                         "uniform": info, "math_span_overlap": square(m.T @ c),
                         "code_response": {"initial": square(code @ direction.T),
                                           "restore_left": square(code @ (direction-r).T),
                                           "uniform_left": square(code @ (direction-u).T)},
                         "math_change": {"restore": square(math @ r.T), "uniform": square(math @ u.T)}}
        candidates["restore"][name] = restored.cpu()
        candidates["uniform"][name] = uniform.cpu()
        print("layer", i, base_cost, info["actual_energy"], flush=True)
    traces = fit["protected"]
    write_json(FIT, {"study_sha256": sha(experiment.LOCK), "fit_protocol_sha256": sha(FIT_LOCK),
                     "body_forwards": len(traces), "backward": 0, "screen": fit["screen"],
                     "replayed_positions": sum(len(r["input"]) + len(r["continuation"]) - 1 for r in traces),
                     "by_layer": audit, "solve_seconds_including_load": monotonic()-start,
                     "peak_device_bytes": torch.cuda.max_memory_allocated(device)})
    for role, tensors in candidates.items():
        count = sum(t.numel() for t in tensors.values())
        if count != plan["parameters"] or len(tensors) != 355:
            raise ValueError("Wrong stock architecture")
        target = experiment.folder(role)
        digest = write_student(tensors, read_json(donor / "config.json"), donor, target)
        copyfile(donor / "chat_template.jinja", target / "chat_template.jinja")
        with safe_open(target / "model.safetensors", framework="pt", device="cpu") as f:
            if any(not torch.equal(v.view(torch.int16), f.get_tensor(k).view(torch.int16)) for k, v in tensors.items()):
                raise ValueError("Exact BF16 checkpoint round trip failed")
        write_json(experiment.receipt(role), {"protocol_sha256": sha(experiment.LOCK), "fit_sha256": sha(FIT),
                   "weights_sha256": digest, "parameters": count, "tokenizer_sha256": sha(target / "tokenizer.json"),
                   "config_sha256": sha(target / "config.json")})
        print("exported", role, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:4")
    construct(parser.parse_args().device)
