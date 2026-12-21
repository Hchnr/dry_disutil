"""Refit shared value decoders against the actual summed GQA group output."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import export_olmo32b_quartet_standalone as release
import olmo32b_group_value_metric as base
import torch
from safetensors.torch import load_file, save_file
from score_olmo32b_gqa_frontier import compare
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

REPORT = base.REPORT / "joint_output"
ROLE = "joint_output_refit"
STEPS = 12
RIDGE = 0.03


def freeze(devices):
    source = base.REPORT / "protocol.json"
    parent = release.read(source)
    plan = {"parent_protocol_sha256": sha256(source), "devices": [str(d) for d in devices],
            "source_hashes": {str(p): sha256(p) for p in (Path(__file__), Path(base.__file__))},
            "role": ROLE, "ridge_vs_operator_mean": RIDGE, "max_conjugate_gradient_steps": STEPS,
            "calibration": parent["calibration"], "student_parameters": parent["student_parameters"],
            "method": "Fixed 128-to-112 value subspace from the attended-output surrogate. Solve its decoder "
                      "in the real grouped output metric, including every h,k covariance and every output "
                      "cross product. Start at the original oblique projector and use a ridge to that same "
                      "projector. One bounded conjugate-gradient solve per KV group, no network gradients. "
                      "Only the previously fixed local layers are modified, at identical saved dimensions.",
            "decision": "Use the original absolute teacher-relative development and holdout gates. Always report "
                        "paired development versus the parent experiment's fixed-width surrogate when available. "
                        "Construction and optimization do not use those scores."}
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("The joint group-value protocol changed")
    if not lock.exists():
        save(lock, plan)
    return parent, plan


def fit_decoder(cross_cov, output_gram, encode, decode):
    """Solve the exact grouped quadratic in a fixed orthonormal encoder subspace."""
    width = cross_cov.shape[-1]
    identity = torch.eye(width, dtype=cross_cov.dtype, device=cross_cov.device).expand(cross_cov.shape[0], -1, -1)
    basis = torch.linalg.qr(encode.mT).Q
    start = basis.mT @ encode.mT @ decode.mT
    covariance_trace = cross_cov.diagonal(dim1=-2, dim2=-1).sum(-1)
    output_trace = output_gram.diagonal(dim1=-2, dim2=-1).sum(-1)
    average_curvature = (covariance_trace * output_trace).sum((1, 2)).clamp_min(1e-12) / width**2
    ridge = RIDGE * average_curvature[:, None, None]

    def apply(x):
        return ((cross_cov @ x[:, None, None]) @ output_gram).sum((1, 2))

    def system(b):
        return basis.mT @ apply(basis @ b) + ridge * b

    def dot(a, b):
        return (a * b).sum((-1, -2), keepdim=True)

    right = basis.mT @ apply(identity) + ridge * start
    solution = start.clone()
    residual = right - system(start)
    direction = residual.clone()
    power = dot(residual, residual)
    tolerance = 1e-18 * dot(right, right).clamp_min(1e-30)
    for _ in range(STEPS):
        applied = system(direction)
        active = power > tolerance
        alpha = torch.where(active, power / dot(direction, applied).clamp_min(1e-30), 0)
        solution += alpha * direction
        residual -= alpha * applied
        next_power = dot(residual, residual)
        direction = residual + torch.where(active, next_power / power.clamp_min(1e-30), 0) * direction
        power = next_power
    old_resid = identity - basis @ start
    new_resid = identity - basis @ solution
    old_score = dot(old_resid, apply(old_resid))
    new_score = dot(new_resid, apply(new_resid))
    if not (torch.isfinite(solution).all() and (new_score <= old_score + 1e-9 * old_score.abs()).all()):
        raise ValueError("The fixed CG solve did not reduce its exact grouped output residual")
    return basis.mT, solution.mT, (new_score / old_score.clamp_min(1e-30)).flatten()


def collect_heads_cross(model, plan, device):
    width, heads, replicas = base.HEAD_DIM, base.VALUE_HEADS, base.QUERIES_PER_VALUE
    moments = {i: torch.zeros((heads, replicas, replicas, width, width), dtype=torch.float64)
               for i in plan["local_zero_based_layers"]}

    def hook(index, _module, args):
        x = args[0].reshape(-1, heads, replicas, width).permute(1, 2, 3, 0).float().contiguous()
        moments[index].add_((x[:, :, None] @ x[:, None].mT).cpu().double())

    with ExitStack() as hooks:
        for i in moments:
            projection = model.model.layers[i].self_attn.o_proj
            hooks.callback(projection.register_forward_pre_hook(partial(hook, i)).remove)
        for ids in plan["calibration"]["frozen_input_tokens"]:
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    return moments


def export(model, plan, moments):
    tensors, diagnostics = {}, {}
    width, heads, replicas = base.HEAD_DIM, base.VALUE_HEADS, base.QUERIES_PER_VALUE
    for i, cross in moments.items():
        attn = model.model.layers[i].self_attn
        V = attn.v_proj.weight.view(heads, width, -1).double()
        O = attn.o_proj.weight.view(-1, heads, replicas, width).permute(1, 2, 0, 3).double()
        covariance = cross.to(V.device)
        metric = O[:, None].mT @ O[:, :, None]
        local = torch.arange(replicas, device=V.device)
        encode, decode = base.output_map(covariance[:, local, local].mean(1), metric[:, local, local].sum(1))
        encode, decode, ratio = fit_decoder(covariance, metric, encode, decode)
        v, o = base.normalized_fold(encode, decode, V, O)
        prefix = f"model.layers.{i}.self_attn."
        tensors[prefix + "v_proj.weight"] = v.reshape(-1, V.shape[-1]).bfloat16().cpu().contiguous()
        tensors[prefix + "o_proj.weight"] = o.permute(2, 0, 1, 3).reshape(O.shape[-2], -1).bfloat16().cpu().contiguous()
        diagnostics[str(i)] = ratio.cpu().tolist()
    weights = base.OUT / f"{ROLE}.safetensors"
    save_file(tensors, weights, metadata={"format": "pt"})
    fresh = load_file(weights)
    if tensors.keys() != fresh.keys() or any(not t.isfinite().all() or not t.view(torch.uint16).equal(
            fresh[k].view(torch.uint16)) for k, t in tensors.items()):
        raise ValueError("The grouped optimum did not materialize as frozen BF16 matrices")
    receipt = {"path": str(weights), "sha256": sha256(weights), "tensors": len(tensors),
               "student_parameters": plan["student_parameters"], "dtype": "bfloat16"}
    save(REPORT / "construction.json", {"receipt": receipt, "per_layer_group_output_error_ratio": diagnostics})
    return receipt


@torch.inference_mode()
def run(devices):
    plan, frozen = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, [str(d) for d in devices], split_at=32)
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    with olmo_layer_rope(model):
        started = monotonic()
        moments = collect_heads_cross(model, plan, devices[0])
        product = export(model, plan, moments)
        del moments
        save(REPORT / "construction_seconds.json", {"calibrate_and_write": monotonic() - started})
        with patch.object(base, "REPORT", REPORT), base.installed(model, plan, product):
            dev = base.evaluate(model, tokenizer, plan, ROLE, "development")
            save(REPORT / "development_gate.json", dev)
            admitted = all(q["passes_2pct"] for q in dev.values())
            hold = base.evaluate(model, tokenizer, plan, ROLE, "holdout") if admitted else None
    paired = {}
    for name in dev:
        surrogate = base.REPORT / "attended_output_metric" / "development" / f"{name}.jsonl"
        if surrogate.exists():
            paired[name] = compare(surrogate, REPORT / ROLE / "development" / f"{name}.jsonl")
    save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "dev": dev,
                                  "holdout": hold, "paired_vs_separable_surrogate": paired,
                                  "passes_language_gate": hold is not None and all(v["passes_2pct"] for v in hold.values()),
                                  "expected_parameters": frozen["student_parameters"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Use two distinct CUDA devices")
    devices = [torch.device(f"cuda:{index}") for index in args.devices]
    if args.freeze_only:
        freeze(devices)
    else:
        with ExitStack() as locks:
            for index in sorted(args.devices):
                lease = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(devices)
