"""Jointly refit a shared GQA encoder and native head-specific O decoders."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_adjoint_budget as reference
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

base, ranks, release = reference.base, reference.ranks, reference.release
REPORT = base.REPORT / "cross_head_subspace_envelope_120"
OUT = base.OUT / "cross_head_subspace_envelope_120"
ROLES = ("head_specific_decoder", "joint_shared_encoder")
RIDGE = 0.04
RETRACTION_STEPS = 3
RADII = (0.15, 0.075, 0.0375)


def freeze(devices):
    parent = base.REPORT / "protocol.json"
    source = ranks.report_path(120)
    historical = release.read(source / "construction.json")["roles"]["postnorm_allocated"]
    dev = release.read(source / "result.json")["roles"]["postnorm_allocated"]["development"]
    control_scores = {name: str(source / "postnorm_allocated" / "development" / f"{name}.jsonl") for name in dev}
    if any(base.sha256(Path(path)) != dev[name]["scores_sha256"] for name, path in control_scores.items()):
        raise ValueError("Archived same-budget control scores changed")
    plan = {"devices": list(map(str, devices)), "split": 32, "roles": list(ROLES),
            "sources_sha256": {str(p): base.sha256(p) for p in (Path(__file__), Path(ranks.__file__),
                Path(reference.__file__), parent, source / "construction.json", source / "result.json",
                release.DEFAULT_PACKAGE / "standalone.json")}, "widths": historical["widths"],
            "parameters": historical["student_parameters"], "control_value_sha256": historical["sha256"],
            "control_scores": control_scores, "gram_prior": RIDGE, "retraction_steps": RETRACTION_STEPS,
            "fixed_retraction_radii": list(RADII),
            "fit": "Four forwards on the same 2048 input tokens at the admitted 4.045% parent. Measure "
                   "actual weighted 640x640 covariance across the five queries sharing each compressed "
                   "group. Start with the orthonormal row space of the original post-RMS encoder. "
                   "Independently represent five native O decoders in the joint projected covariance. "
                   "First solve the exact ridge optimum for fixed encoder. Then compute the envelope "
                   "gradient of this same optimum and make up to three fixed-radius Grassmann retractions, "
                   "only accepting a strictly lower calibration objective. No complete teacher, labels, "
                   "end-to-end gradient, or development-based selection.",
            "control": "Same physical widths, observed covariances, ridge, decoder, and fold; only "
                       "the joint role can change the shared encoder. Both compare to the original "
                       "same-width parent archived development with unchanged teacher and heldout gates."}
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("The fixed-width cross-head subspace protocol changed")
    if not lock.exists():
        base.save(lock, plan)
    return release.read(parent), plan


def collect(model, reference_plan, widths, device):
    compressed = {i: [g for g, width in enumerate(row) if width < base.HEAD_DIM]
                  for i, row in widths.items() if min(row) < base.HEAD_DIM}
    dimension = base.HEAD_DIM * base.QUERIES_PER_VALUE
    moments = {i: torch.zeros((len(groups), dimension, dimension), dtype=torch.float64)
               for i, groups in compressed.items()}

    def capture(i, module, args, raw):
        hidden = args[0].reshape(-1, base.VALUE_HEADS, dimension).float()[:, compressed[i]]
        eps = model.model.layers[i].post_attention_layernorm.variance_epsilon
        radius = (raw.float().flatten(0, 1).square().mean(-1) + eps).rsqrt()
        x = (hidden * radius[:, None, None]).transpose(0, 1).contiguous()
        moments[i] += (x.mT @ x).double().cpu()

    with ExitStack() as hooks:
        for i in moments:
            projection = model.model.layers[i].self_attn.o_proj
            hooks.callback(projection.register_forward_hook(partial(capture, i)).remove)
        for j, ids in enumerate(reference_plan["calibration"]["frozen_input_tokens"]):
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
            print("Joint shared-head covariance", j + 1, len(ids), flush=True)
    return {i: dict(zip(compressed[i], rows, strict=True)) for i, rows in moments.items()}


def make_solver(covariance, metric, projection_heads):
    dimension = covariance.shape[0]
    identity = torch.eye(dimension, device=covariance.device, dtype=covariance.dtype)
    ridge = covariance.diagonal().mean().clamp_min(1e-12) * RIDGE

    def solve(q, gradient=False):
        bank = torch.block_diag(*([q] * projection_heads))
        adjusted = bank.mT @ covariance
        gram = adjusted @ bank
        gram.diagonal().add_(ridge)
        coeff = torch.cholesky_solve(adjusted + ridge * bank.mT, torch.linalg.cholesky((gram + gram.mT) * 0.5))
        residual = bank @ coeff - identity
        centered = coeff - bank.mT
        output_gradient = covariance @ residual @ metric
        residual_loss = torch.sum(residual * output_gradient)
        cost = residual_loss + ridge * torch.sum(centered * (centered @ metric))
        tangent = None
        if gradient:
            partial_gate = (output_gradient @ coeff.mT - ridge * (metric @ centered.mT)) * 2
            blocks = partial_gate.view(projection_heads, q.shape[0], projection_heads, q.shape[1])
            head_ids = torch.arange(projection_heads, device=q.device)
            gradient_q = blocks[head_ids, :, head_ids].sum(0)
            tangent = gradient_q - q @ (q.mT @ gradient_q)
        return coeff, cost, residual_loss, tangent

    return solve


def optimize(covariance, output, norm_weight, initial):
    heads, width, hidden = output.permute(0, 2, 1).shape
    exact = output.permute(0, 2, 1).reshape(heads * width, hidden).contiguous()
    weighted = exact * norm_weight
    solver = make_solver(covariance, weighted @ weighted.mT, heads)
    q = torch.linalg.qr(initial.mT).Q
    fixed_coeff, initial_cost, initial_loss, _ = solver(q)
    original_q = q
    history = [float(initial_cost)]
    for _ in range(RETRACTION_STEPS):
        _, best, _, tangent = solver(q, gradient=True)
        length = torch.linalg.matrix_norm(tangent, ord=2).clamp_min(1e-30)
        for radius in RADII:
            step = torch.linalg.qr(q - tangent * (radius / length)).Q
            _, cost, _, _ = solver(step)
            if cost < best:
                q, best = step, cost
                break
        history.append(float(best))
    fit_coeff, final_cost, final_loss, _ = solver(q)
    if not torch.isfinite(fit_coeff).all() or final_cost > initial_cost + 1e-10 * initial_cost.abs():
        raise ValueError("The exact local objective did not stay monotone after retraction")
    offset = float((q @ q.mT - original_q @ original_q.mT).norm() / original_q.shape[-1]**0.5)
    evidence = {"objective_after_each_step": history, "relative_projector_change": offset,
                "fixed_encoder_local_loss": float(initial_loss), "joint_local_loss": float(final_loss)}
    return {ROLES[0]: (original_q, fixed_coeff @ exact), ROLES[1]: (q, fit_coeff @ exact)}, evidence


def build(model, plan, moments):
    widths = {int(i): row for i, row in plan["widths"].items()}
    data = {role: {} for role in ROLES}
    info = {}
    for i, row in widths.items():
        layer, value, output = ranks.original_vo(model, i)
        gain = layer.post_attention_layernorm.weight.double()
        parts = {role: ([], []) for role in ROLES}
        for g, rank in enumerate(row):
            if rank == base.HEAD_DIM:
                for vector, mapping in parts.values():
                    vector.append(value[g].bfloat16().cpu())
                    mapping.append(output[g].transpose(0, 1).reshape(output.shape[2], -1).bfloat16().cpu())
                continue
            c = moments[i][g].to(value.device)
            h = base.QUERIES_PER_VALUE
            d = base.HEAD_DIM
            separate = torch.stack([c[j*d:(j+1)*d, j*d:(j+1)*d] for j in range(h)]).mean(0)
            weighted = output[g] * gain[None, :, None]
            e, _, _ = ranks.basis_and_risk(separate[None, None], (weighted.mT @ weighted).sum(0)[None])
            factors, info[f"{i}/{g}"] = optimize(c, output[g], gain, e[0, :rank])
            for role, (q, coefficients) in factors.items():
                v = q.mT @ value[g]
                o = coefficients.reshape(h, rank, -1)
                scale = (o.square().sum(dim=(0, 2)).sqrt().clamp_min(1e-12) /
                         v.norm(dim=-1).clamp_min(1e-12)).sqrt()
                parts[role][0].append((v * scale[:, None]).bfloat16().cpu())
                parts[role][1].append((o / scale[None, :, None]).reshape(h * rank, -1).mT.bfloat16().cpu())
        prefix = f"model.layers.{i}.self_attn."
        for role, (v_blocks, o_blocks) in parts.items():
            data[role][prefix + "v_proj.weight"] = torch.cat(v_blocks, dim=0).contiguous()
            data[role][prefix + "o_proj.weight"] = torch.cat(o_blocks, dim=1).contiguous()
    receipts = {}
    for role, weights in data.items():
        file = OUT / f"{role}.safetensors"
        save_file(weights, file, metadata={"format": "pt"})
        with safe_open(file, framework="pt", device="cpu") as read:
            if not all(torch.isfinite(t).all() and t.view(torch.uint16).equal(read.get_tensor(k).view(torch.uint16))
                       for k, t in weights.items()):
                raise ValueError("The independently stored physical projection factors changed bytes")
        receipts[role] = {"path": str(file), "widths": widths, "sha256": base.sha256(file),
                          "tensors": len(weights), "student_parameters": plan["parameters"]}
    return receipts, info


@torch.inference_mode()
def run(devices):
    parent, plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    with reference.olmo_layer_rope(model):
        started = monotonic()
        moments = collect(model, parent, {int(i): row for i, row in plan["widths"].items()}, devices[0])
        receipts, info = build(model, plan, moments)
        del moments
        base.save(REPORT / "construction.json", {"roles": receipts, "group_diagnostics": info,
                                                "seconds": monotonic() - started})
        result = {}
        for role, weights in receipts.items():
            with ranks.installed(model, weights), patch.object(base, "REPORT", REPORT):
                dev = base.evaluate(model, tokenizer, parent, role, "development")
                admitted = all(item["passes_2pct"] for item in dev.values())
                hold = base.evaluate(model, tokenizer, parent, role, "holdout") if admitted else None
            paired = {k: reference.compare(Path(plan["control_scores"][k]), REPORT / role / "development" / f"{k}.jsonl")
                      for k in dev}
            result[role] = {"development": dev, "holdout": hold, "versus_same_parameters": paired,
                            "passes_language_gate": hold is not None and all(x["passes_2pct"] for x in hold.values())}
            base.save(REPORT / "result.json", {"roles": result, "protocol_sha256": base.sha256(REPORT / "protocol.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Select two distinct devices")
    torch.set_num_threads(6)
    with ExitStack() as leases:
        for i in sorted(args.devices):
            lock = leases.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
