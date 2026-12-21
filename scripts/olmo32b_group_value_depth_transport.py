"""Exchange value-width budget between shallow and deep 32B groups at fixed size."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_adjoint_budget as shared
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

base, ranks, release = shared.base, shared.ranks, shared.release
REPORT = base.REPORT / "depth_value_budget_120"
OUT = base.OUT / "depth_value_budget_120"
SHIFT_AXES = 384
RALLOC = {"more_shallow_cuts": (SHIFT_AXES, 0, 0, -SHIFT_AXES),
          "more_deep_cuts": (-SHIFT_AXES, 0, 0, SHIFT_AXES)}
FOLDED = "more_shallow_cuts_with_common_input_fold"
RIDGE = 0.03
MAX_FOLD_DOSE = 0.125
MAX_GROUP_CHANGE = 0.04


def freeze(devices):
    reference = ranks.report_path(120)
    control = release.read(reference / "construction.json")["roles"]["postnorm_allocated"]
    parent = base.REPORT / "protocol.json"
    geometry = base.REPORT / "cross_group_weight_overlap_120" / "result.json"
    archive = release.read(reference / "result.json")["roles"]["postnorm_allocated"]["development"]
    scores = {k: str(reference / "postnorm_allocated" / "development" / f"{k}.jsonl") for k in archive}
    if any(base.sha256(Path(path)) != archive[k]["scores_sha256"] for k, path in scores.items()):
        raise ValueError("The equal-budget development control changed")
    paths = (Path(__file__), Path(ranks.__file__), Path(shared.__file__), parent, geometry,
             reference / "construction.json", reference / "result.json", release.DEFAULT_PACKAGE / "standalone.json")
    plan = {"devices": [str(device) for device in devices], "split": 32, "widths": control["widths"],
            "parameters": control["student_parameters"], "roles": [*RALLOC, FOLDED], "control_scores": scores,
            "sources_sha256": {str(p): base.sha256(p) for p in paths},
            "axis_transfers": {name: list(shifts) for name, shifts in RALLOC.items()},
            "allocation": "Simultaneously move a fixed 384 paid cuts between the first and final 16 layers, "
                          "in either direction. Freeze the middle 32 layers to the historical widths. "
                          "Use the same nested RMS-weighted V/O basis and exact per-band dynamic program with "
                          "the original 2,048 training positions and no development-based selection.",
            "weight_fold": "The third arm keeps all shallow-cut widths and V weights, fitting the fixed output "
                           "matrix that best corrects the sum of parent/compact O@V for a common isotropic input. "
                           "Fold into existing O columns only in the first 16 layers with true compression. "
                           "Split each shared value direction's correction equally over its five reads and cap "
                           "the actual solve dose by the same maximum relative group update. Use no other inputs, "
                           "training, or model gradients for this folded arm.",
            "fold_ridge": RIDGE, "maximum_fold_dose": MAX_FOLD_DOSE, "maximum_group_change": MAX_GROUP_CHANGE,
            "evaluation": "Compare actual BF16 models to the published same-size student and complete teacher. "
                          "Both original +2% development uppers must pass before opening the fixed long/short holdouts."}
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists() and release.read(path) != plan:
        raise ValueError("The matched depth allocation has already been frozen differently")
    if not path.exists():
        base.save(path, plan)
    return release.read(parent), plan


def allocate(control, marginal_costs, shifts):
    placement = {i: list(widths) for i, widths in control.items()}
    for band, shift in enumerate(shifts):
        if not shift:
            continue
        layers = [i for i in control if i // 16 == band]
        old = sum(base.HEAD_DIM - rank for i in layers for rank in control[i])
        target, rest = divmod(old + shift, ranks.STRIDE)
        if rest:
            raise ValueError("Only complete real V/O budgets may move between the bands")
        cost = torch.cat([marginal_costs[i] for i in layers]).cpu().numpy()
        chosen, _ = ranks.allocate(cost, target)
        for j, i in enumerate(layers):
            placement[i] = chosen[j * base.VALUE_HEADS:(j + 1) * base.VALUE_HEADS]
    dropped = [sum(base.HEAD_DIM - rank for i, widths in placement.items() if i // 16 == band for rank in widths)
               for band in range(4)]
    return placement, dropped


def collapse_output(output, widths):
    return torch.cat([part.view(len(output), base.QUERIES_PER_VALUE, w).sum(1)
                      for part, w in zip(output.split([base.QUERIES_PER_VALUE * w for w in widths], dim=1),
                                         widths, strict=True)], dim=1)


def refold(source_v, source_o, compact_v, compact_o, widths, norm_gain):
    hidden = source_v.shape[-1]
    parent_o = source_o.sum(1).transpose(0, 1).reshape(hidden, -1)
    target = parent_o @ source_v.reshape(-1, hidden)
    packed_v = compact_v.float()
    packed_o = compact_o.float()
    residual = target - collapse_output(packed_o, widths) @ packed_v
    gram = packed_v @ packed_v.mT
    gram.diagonal().add_(RIDGE * gram.diagonal().mean().clamp_min(1e-12))
    beta = torch.cholesky_solve(packed_v @ residual.mT, torch.linalg.cholesky(gram)).mT
    corrections = torch.cat([part[:, None].expand(hidden, base.QUERIES_PER_VALUE, w).reshape(hidden, -1)
                             for part, w in zip(beta.split(widths, dim=1), widths, strict=True)], dim=1)
    corrections = corrections / base.QUERIES_PER_VALUE
    size = [base.QUERIES_PER_VALUE * w for w in widths]
    ratios = [float(delta.norm() / weight.norm().clamp_min(1e-12)) for delta, weight in
              zip(corrections.split(size, 1), packed_o.split(size, 1), strict=True)]
    dose = min(MAX_FOLD_DOSE, MAX_GROUP_CHANGE / max(max(ratios), 1e-30))
    refolded = (packed_o + corrections * dose).bfloat16()
    remaining = target - collapse_output(refolded.float(), widths) @ packed_v
    gain = norm_gain[:, None]
    return refolded, {"dose": dose, "before": float((residual * gain).square().sum()),
                      "after": float((remaining * gain).square().sum()), "undosed_group_ratios": ratios}


def refold_shallow(model, source):
    folded, diagnostics = {}, {}
    with safe_open(source["path"], framework="pt", device="cpu") as original:
        for i, widths in source["widths"].items():
            if i >= 16 or min(widths) == base.HEAD_DIM:
                continue
            layer = model.model.layers[i]
            attention = layer.self_attn
            prefix = f"model.layers.{i}.self_attn."
            target_v = attention.v_proj.weight.float().view(base.VALUE_HEADS, base.HEAD_DIM, -1)
            target_o = (attention.o_proj.weight.float().view(-1, base.VALUE_HEADS, base.QUERIES_PER_VALUE, base.HEAD_DIM)
                        .permute(1, 2, 0, 3))
            v = original.get_tensor(prefix + "v_proj.weight").to(target_v.device)
            name = prefix + "o_proj.weight"
            o = original.get_tensor(name).to(target_v.device)
            candidate, diagnostics[i] = refold(target_v, target_o, v, o, widths, layer.post_attention_layernorm.weight.float())
            folded[name] = candidate.cpu().contiguous()
        tensors = {name: folded[name] if name in folded else original.get_tensor(name) for name in original.keys()}
        path = OUT / f"{FOLDED}.safetensors"
        save_file(tensors, path, metadata={"format": "pt"})
        with safe_open(path, framework="pt", device="cpu") as restored:
            if any(not weight.isfinite().all() or not restored.get_tensor(name).view(torch.uint16).equal(weight.view(torch.uint16))
                   for name, weight in tensors.items()):
                raise ValueError("The folded model did not preserve its actual BF16 tensor representation")
    return {**source, "path": str(path), "sha256": base.sha256(path)}, diagnostics


@torch.inference_mode()
def run(devices):
    reference, plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    control = {int(i): row for i, row in plan["widths"].items()}
    receipts, depth_counts, results = {}, {}, {}
    with shared.olmo_layer_rope(model):
        start = monotonic()
        covariances = ranks.collect_document_cov(model, reference, devices[0])
        bases, costs = {}, {}
        for i, by_document in covariances.items():
            layer, _, o = ranks.original_vo(model, i)
            weighted = o * layer.post_attention_layernorm.weight.double()[None, None, :, None]
            a, b, risk = ranks.basis_and_risk(torch.stack(by_document).to(o.device), (weighted.mT @ weighted).sum(1))
            bases[i] = a, b
            costs[i] = torch.stack([risk[:, r:].sum(-1) for r in ranks.OPTIONS], dim=1).cpu()
        for role, shifts in RALLOC.items():
            widths, counts = allocate(control, costs, shifts)
            if sum(counts) != sum(base.HEAD_DIM - r for row in control.values() for r in row):
                raise ValueError("The intervention changed the global physical V/O budget")
            with patch.object(shared, "OUT", OUT):
                receipts[role] = shared.export(model, plan, bases, widths, role)
            depth_counts[role] = counts
        receipts[FOLDED], fold = refold_shallow(model, receipts["more_shallow_cuts"])
        base.save(REPORT / "construction.json", {"roles": receipts, "band_axes_cuts": depth_counts,
                                                 "fold_layers": fold, "seconds": monotonic() - start})
        for role, receipt in receipts.items():
            with ranks.installed(model, receipt), patch.object(base, "REPORT", REPORT):
                dev = base.evaluate(model, tokenizer, reference, role, "development")
                admitted = all(row["passes_2pct"] for row in dev.values())
                hold = base.evaluate(model, tokenizer, reference, role, "holdout") if admitted else None
            comparisons = {k: shared.compare(Path(plan["control_scores"][k]), REPORT / role / "development" /
                                             f"{k}.jsonl") for k in dev}
            results[role] = {"development": dev, "holdout": hold, "versus_equal_budget": comparisons,
                             "passes_language_gate": hold is not None and all(r["passes_2pct"] for r in hold.values())}
            base.save(REPORT / "result.json", {"protocol_sha256": base.sha256(REPORT / "protocol.json"), "roles": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Select two distinct devices")
    torch.set_num_threads(6)
    with ExitStack() as leases:
        for index in sorted(args.devices):
            file = leases.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{index}") for index in args.devices])
