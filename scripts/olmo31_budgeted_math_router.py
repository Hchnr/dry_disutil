"""Replace 128 FFN channels by teacher residuals and equally counted internal routing weights."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_budgeted_teacher_router as base

io, trial, native = base.io, base.trial, base.native
REPORT = base.REPORT.parent / "budgeted_math_router"
WORK = base.WORK.parent / "olmo31_budgeted_math_router"
LOCK = REPORT / "protocol.json"
RANK, LAYERS, SEED = base.RANK, base.LAYERS, base.SEED


def normalize(x):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()


class MathResidualOutput(nn.Module):
    def __init__(self, weight, right, matrices, mode="routed"):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.right = nn.Parameter(right, requires_grad=False)
        # Plane 0 is the Math output factor; plane 1 is the transposed routing probe bank.
        self.experts = nn.Parameter(matrices, requires_grad=False)
        self.mode = mode
        self.audit = None

    def forward(self, x):
        y = F.linear(x, self.weight)
        if self.mode == "pruned":
            return y
        source = F.linear(F.linear(x, self.right), self.experts[0]).float()
        if self.mode == "constant":
            z = source * 0.5
        else:
            route = torch.sigmoid(3 * F.linear(normalize(x), self.experts[1].T).float().mean(-1, keepdim=True))
            if self.audit is not None:
                self.audit.append(route[..., 0].detach())
            z = route * source
        return (y.float() + z).to(y.dtype)


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(Path(path), digest)
        return plan
    exp = base.freeze()
    pins = {Path(__file__), Path(base.__file__), base.LOCK, *map(Path, exp["pins"])}
    plan = exp | {
        "pins": {str(path): io.sha(path) for path in sorted(pins)},
        "source_geometry": (
            "The original Code3.1 O tensor is bitwise the receiving anchor in all four layers. Runtime "
            "checks this equality. Code endpoint is the original O projection, and Math endpoint adds "
            "the recovered rank-32 Math3.1-minus-anchor residual. No artificial second Code difference."
        ),
        "representation": (
            "exact same budget per layer: remove ranks channels in SwiGLU gate/up/down. Store h*r Math "
            "left, h*r Math right and h*r routing probes. In experts plane 0 is the Math left factor and "
            "plane 1 is the transposed rank-by-hidden routing probes. Decoder load must use MathResidualOutput."
        ),
        "fit": (
            "Feasible randomized thin rank-32 basis of the entire nonzero Math attention O difference at "
            "four late layers with one power iteration, via the small Gram eigenproblem. Route ridge "
            "targets native domain of sixteen full true successful teacher author histories, all out of later "
            "author checks. One normalized O input at each of sixteen outcome phases. Two equal disjoint "
            "author folds yield 32 separate ridge logits. The single route is sigmoid(3 times their mean), "
            "constant is one half, width-only is zero. No external routing feature or learned bias."
        ),
        "admission": (
            "No loss of original ten correct author paths and held baseline successes; >=1 actual "
            "specialist-supported gain in each held author domain. Matched physical constant mode must "
            "also preserve all original correct guard outcomes before an untouched independent run."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def capture_routes(model, plan, device):
    marker = {}
    handles = []
    for i in LAYERS:
        def watch(_m, args, i=i):
            marker[i] = args[0]

        handles.append(model.model.layers[i].self_attn.o_proj.register_forward_pre_hook(watch))

    components = {i: {d: [] for d in plan["author_fit"]} for i in LAYERS}
    totals = {}
    try:
        with olmo_layer_rope(model):
            for d, authors in plan["author_fit"].items():
                poscount = 0
                for row in authors:
                    n, m = len(row["input_ids"]), len(row["teacher_tokens"])
                    ids = row["input_ids"] + row["teacher_tokens"]
                    offsets = [n - 1 + m * j // (RANK // 2 - 1) for j in range(RANK // 2)]
                    model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
                    if set(marker) != set(LAYERS):
                        raise ValueError("Missing native layer in route trajectory capture")
                    for i, output in marker.items():
                        components[i][d].append(normalize(output[0, offsets]))
                    marker.clear()
                    poscount += len(ids)
                totals[d] = {"authors": len(authors), "phases": RANK // 2, "forward_input_positions": poscount}
    finally:
        for handle in handles:
            handle.remove()
    return components, totals


@torch.inference_mode()
def probes(by_task):
    pooled = {d: torch.stack(rows).float() for d, rows in by_task.items()}
    if any(len(x) != 8 for x in pooled.values()):
        raise ValueError("These route folds expect eight verified successes per domain")
    dev = pooled["math"].device
    signs = torch.cat((torch.ones(4, device=dev), -torch.ones(4, device=dev)))
    banks, audit = [], []
    for fold in (0, 1):
        for step in range(RANK // 2):
            a = torch.cat((pooled["math"][fold::2, step], pooled["code"][fold::2, step]))
            b = torch.cat((pooled["math"][1 - fold::2, step], pooled["code"][1 - fold::2, step]))
            gram = (a @ a.T).double()
            ridge = .1 * float(gram.diag().mean())
            probe = (torch.linalg.solve(gram + ridge * torch.eye(8, device=dev), signs.double()).float() @ a)
            banks.append(probe.bfloat16())
            actual = b @ banks[-1].float()
            audit.append({"opposite_fold_sign_correct": int((actual * signs > 0).sum()), "n": len(signs)})
    return torch.stack(banks), audit


@torch.inference_mode()
def factors(model, plan, device):
    teacher = base.donor_matrices(plan, device)
    sampled, totals = capture_routes(model, plan, device)
    rng = torch.Generator(device=device).manual_seed(SEED)
    modified, report = {}, {}
    for i in LAYERS:
        w = model.model.layers[i].self_attn.o_proj.weight
        if not torch.equal(teacher["code31"][i], w):
            raise ValueError(f"Code endpoint is not exactly the anchor at late O module {i}")
        d = teacher["math31"][i].float() - w.float()
        if not float(d.norm()) or not bool(torch.isfinite(d).all()):
            raise ValueError("Unusable nonzero Math attention donor")
        omega = torch.randn((d.shape[1], RANK + 24), generator=rng, device=device)
        q, _ = torch.linalg.qr(d @ omega, mode="reduced")
        q, _ = torch.linalg.qr(d @ (d.T @ q), mode="reduced")
        compact = (q.T @ d).double()
        ene, u = torch.linalg.eigh(compact @ compact.T)
        if ene[-RANK] <= 0:
            raise ValueError("Thin teacher response has lower rank than requested rank")
        v = (u[:, -RANK:].T @ compact) / ene[-RANK:].sqrt()[:, None]
        v = v.flip(0).bfloat16().contiguous()
        f = v.float()
        u = (d @ torch.linalg.solve(f @ f.T, f).T).bfloat16().contiguous()
        gates, audit = probes(sampled[i])
        matrix = (u.float() @ f)
        out = base.prefix(i, "self_attn.o_proj.")
        modified[out + "right"] = v.cpu()
        modified[out + "experts"] = torch.stack((u, gates.T.contiguous())).cpu()
        report[str(i)] = {
            "code_endpoint_bitwise_anchor": True, "math_teacher_norm": float(d.norm()),
            "math_approximation_norm": float(matrix.norm()),
            "math_relative_weight_reconstruction_error": float((d - matrix).norm() / d.norm()),
            "opposite_fold_route_correct": sum(r["opposite_fold_sign_correct"] for r in audit),
            "opposite_fold_route_total": sum(r["n"] for r in audit),
            "probes": audit,
        }
    return modified, report, totals


def write(plan, device):
    torch.set_float32_matmul_precision("highest")
    model, _ = native.load_model(plan["anchor"], device)
    changed, inputs, widths = base.channel_widths(model, plan, device)
    mods, diag, gating_cost = factors(model, plan, device)
    changed.update(mods)
    fit = REPORT / "fit.json"
    io.write_json(fit, {
        "protocol_sha256": io.sha(LOCK), "width_calibration": inputs, "router_calibration": gating_cost,
        "actual_forward_input_positions": sum(x["forward_input_positions"] for x in (list(inputs.values()) + list(gating_cost.values()))),
        "ffn_masks": widths, "expert_and_route": diag,
    })
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(base, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        base.export(plan, changed, fit)


def load_artifact(receipt, device, mode="routed"):
    with patch.object(base, "RoutedOutput", MathResidualOutput):
        return base.load_artifact(receipt, device, mode)


def score(plan, device):
    with patch.multiple(base, REPORT=REPORT, WORK=WORK, LOCK=LOCK, RoutedOutput=MathResidualOutput):
        base.score(plan, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "write", "score", "run"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    plan = freeze()
    print("frozen physical Code endpoint and Math route", io.sha(LOCK), list(LAYERS), RANK, flush=True)
    if args.action in ("write", "run"):
        write(plan, args.device)
    if args.action in ("score", "run"):
        score(plan, args.device)
