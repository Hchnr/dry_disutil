"""Compare true NLL adjoints for reallocating a fixed 32B GQA value budget."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import export_olmo32b_quartet_standalone as release
import olmo32b_group_value_metric as base
import olmo32b_group_value_rank_budget as ranks
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from score_olmo32b_gqa_frontier import compare
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

REPORT = base.REPORT / "adjoint_rank_budget_120"
OUT = base.OUT / "adjoint_rank_budget_120"
ROLES = ("adjoint_unsigned", "adjoint_signed")
STEP = 8


def freeze(devices):
    parent_path = base.REPORT / "protocol.json"
    reference = ranks.report_path(120)
    control = release.read(reference / "construction.json")["roles"]["postnorm_allocated"]
    archive = release.read(reference / "result.json")["roles"]["postnorm_allocated"]["development"]
    paths = {name: str(reference / "postnorm_allocated" / "development" / f"{name}.jsonl") for name in archive}
    if any(sha256(Path(path)) != archive[name]["scores_sha256"] for name, path in paths.items()):
        raise ValueError("Changed equal-budget development controls")
    sources = (Path(__file__), Path(ranks.__file__), Path(base.__file__), parent_path,
               reference / "construction.json", reference / "result.json", release.DEFAULT_PACKAGE / "standalone.json")
    plan = {"source_sha256": {str(p): sha256(p) for p in sources}, "devices": list(map(str, devices)),
            "split": 32, "roles": list(ROLES), "control_widths": control["widths"],
            "parameters": control["student_parameters"], "control_scores": paths,
            "control_value_overlay_sha256": control["sha256"], "per_layer_budget_fixed": True,
            "max_axis_change_per_group": STEP,
            "construction": "Use four student forwards to replay the earlier basis with the same 2048 training "
                            "tokens, then four forwards and 4 backwards on those tokens at the admitted "
                            "parent. No full teacher forwards or optimizer steps. Multiply attended group "
                            "coordinates by their real end-to-end NLL adjoints, then sum the five query heads "
                            "and deleted coordinates at each attended position.",
            "objective": "For each feasible group suffix, take the RMS signed contribution over native "
                         "positions, with or without its signed mean. Aggregate the four documents as mean "
                         "plus half the maximum. Choose widths with exact dynamic programming within each "
                         "layer, at the original layer cost and at most one 8-axis change per group.",
            "acceptance": "Evaluate both real folded BF16 exports on the original two held development "
                          "cohorts. Require both original teacher-paired +2% CI upper gates to open the 2K/8K "
                          "language holdouts. Score same-parameter output against archived controls."}
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists() and release.read(path) != plan:
        raise ValueError("Adjoint allocation protocol changed")
    if not path.exists():
        save(path, plan)
    return release.read(parent_path), plan


def fit_basis(model, parent, device):
    moments = ranks.collect_document_cov(model, parent, device)
    bases = {}
    for i, cov in moments.items():
        layer, _, output = ranks.original_vo(model, i)
        weight = layer.post_attention_layernorm.weight.double()
        weighted = output * weight[None, None, :, None]
        encode, decode, _ = ranks.basis_and_risk(torch.stack(cov).to(weighted.device), (weighted.mT @ weighted).sum(1))
        bases[i] = (encode, decode)
    return bases


def deleted_axis_contributions(x, grad, output, encode, decode):
    """Position/group/axis loss derivatives for removing pre-O value coordinates."""
    groups, head_dim = encode.shape[:2]
    n = grad.shape[0]
    use = (grad.float() @ output.float()).view(n, groups, -1, head_dim)
    observed = x.float().reshape_as(use)
    z = torch.einsum("tghi,gji->tghj", observed, encode.float())
    adjoint = torch.einsum("tghi,gij->tghj", use, decode.float())
    return -(z * adjoint).sum(2)


def measure(model, parent, bases, device):
    docs = parent["calibration"]["frozen_input_tokens"]
    all_scores = []
    current = {}
    targets = 0

    def attach(i, module, args, out):
        x = args[0].detach().flatten(0, 1)
        if not out.requires_grad:
            raise ValueError("An actual O projection lost its differentiable downstream path")

        @torch.no_grad()
        def gather(grad):
            encode, decode = bases[i]
            contributions = targets * deleted_axis_contributions(
                x, grad.flatten(0, 1), module.weight, encode, decode)
            tail = contributions.flip(-1).cumsum(-1).flip(-1)
            tail = F.pad(tail, (0, 1))[:, :, list(ranks.OPTIONS)]
            signed = tail.mean(0)
            magnitude = tail.square().mean(0).sqrt()
            if not torch.isfinite(magnitude).all():
                raise ValueError("Nonfinite downstream value-direction costs")
            current[i] = torch.stack((magnitude, magnitude + signed)).cpu()

        out.register_hook(gather)

    with torch.enable_grad(), ExitStack() as hooks:
        for i in bases:
            proj = model.model.layers[i].self_attn.o_proj
            hooks.callback(proj.register_forward_hook(partial(attach, i)).remove)
        for window in docs:
            current = {}
            ids = torch.tensor([window], device=device)
            targets = len(window) - 1
            inputs = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            logits = model(inputs_embeds=inputs, use_cache=False).logits[0, :-1].float()
            loss = F.cross_entropy(logits, ids[0, 1:])
            torch.autograd.grad(loss, inputs)
            if len(current) != len(bases):
                raise ValueError("The backward pass missed a sliding-attention O projection")
            all_scores.append(current)
            print("Measured true group-value adjoint", len(all_scores), float(loss.detach()), flush=True)
            del logits, loss, inputs
    return all_scores


def select(control, all_scores):
    result, totals = {role: {} for role in ROLES}, {role: [0.0, 0.0, 0] for role in ROLES}
    options = torch.tensor(ranks.OPTIONS)
    for i, widths in control.items():
        scores = torch.stack([doc[i] for doc in all_scores])
        costs = scores.mean(0) + 0.5 * scores.amax(0)
        legal = (options[None] - torch.tensor(widths)[:, None]).abs() <= STEP
        paid = (len(widths) * base.HEAD_DIM - sum(widths)) // STEP
        for role_index, role in enumerate(ROLES):
            table = costs[role_index].masked_fill(~legal, torch.inf)
            selected, cost = ranks.allocate(table.numpy(), paid)
            if sum(selected) != sum(widths) or any(abs(a - b) > STEP for a, b in zip(selected, widths, strict=True)):
                raise ValueError("The solver changed the physical per-layer budget or radius")
            baseline = table[torch.arange(len(widths)), [ranks.OPTIONS.index(w) for w in widths]].sum()
            result[role][i] = selected
            totals[role][0] += float(baseline)
            totals[role][1] += cost
            totals[role][2] += sum(a != b for a, b in zip(selected, widths, strict=True))
    return result, totals


def export(model, plan, bases, widths, role):
    data = {}
    for i, layer_widths in widths.items():
        _, v, o = ranks.original_vo(model, i)
        encode, decode = bases[i]
        packed_v, packed_o = [], []
        for g, width in enumerate(layer_widths):
            if width == base.HEAD_DIM:
                new_v, new_o = v[g], o[g]
            else:
                group = slice(g, g + 1)
                new_v, new_o = base.normalized_fold(encode[group, :width], decode[group, :, :width],
                                                    v[group], o[group])
                new_v, new_o = new_v[0], new_o[0]
            packed_v.append(new_v.bfloat16().cpu())
            packed_o.append(new_o.transpose(0, 1).reshape(o.shape[2], -1).bfloat16().cpu())
        root = f"model.layers.{i}.self_attn."
        data[root + "v_proj.weight"] = torch.cat(packed_v).contiguous()
        data[root + "o_proj.weight"] = torch.cat(packed_o, dim=1).contiguous()
    file = OUT / f"{role}.safetensors"
    save_file(data, file, metadata={"format": "pt"})
    with safe_open(file, framework="pt", device="cpu") as f:
        if any(not torch.isfinite(value).all() or not f.get_tensor(key).view(torch.uint16).equal(value.view(torch.uint16))
               for key, value in data.items()):
            raise ValueError("The physical V/O export did not round-trip the exact BF16 factors")
    return {"path": str(file), "sha256": sha256(file), "widths": widths,
            "student_parameters": plan["parameters"], "changed_tensors": len(data)}


def run(devices):
    parent, plan = freeze(devices)
    control = {int(i): widths for i, widths in plan["control_widths"].items()}
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"]).requires_grad_(False)
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    with torch.no_grad(), olmo_layer_rope(model):
        start = monotonic()
        bases = fit_basis(model, parent, devices[0])
        scores = measure(model, parent, bases, devices[0])
        widths, diagnostics = select(control, scores)
        receipts = {role: export(model, plan, bases, widths[role], role) for role in ROLES}
        save(REPORT / "construction.json", {"roles": receipts, "diagnostics": diagnostics,
                                            "diagnostic_order": ["control_fit_proxy", "new_fit_proxy", "groups_moved"],
                                            "construct_seconds": monotonic() - start})
        outcomes = {}
        for role in ROLES:
            with torch.inference_mode(), ranks.installed(model, receipts[role]), patch.object(base, "REPORT", REPORT):
                dev = base.evaluate(model, tokenizer, parent, role, "development")
                admitted = all(row["passes_2pct"] for row in dev.values())
                hold = base.evaluate(model, tokenizer, parent, role, "holdout") if admitted else None
            outcomes[role] = {"development": dev, "holdout": hold, "versus_same_parameters": {
                name: compare(Path(plan["control_scores"][name]), REPORT / role / "development" / f"{name}.jsonl")
                for name in dev}, "passes_language_gate": hold is not None and all(x["passes_2pct"] for x in hold.values())}
            save(REPORT / "result.json", {"roles": outcomes, "protocol_sha256": sha256(REPORT / "protocol.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Select two distinct devices")
    torch.set_num_threads(6)
    with ExitStack() as leases:
        for i in sorted(args.devices):
            file = leases.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
