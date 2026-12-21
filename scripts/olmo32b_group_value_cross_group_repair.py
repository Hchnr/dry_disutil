"""Fold omitted V/O responses into existing O columns at the same 32B budget."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_adjoint_budget as shared
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

base, ranks, release = shared.base, shared.ranks, shared.release
REPORT = base.REPORT / "cross_group_output_repair_120"
OUT = base.OUT / "cross_group_output_repair_120"
ROLES = ("within_group", "cross_group")
RIDGE, MAX_DOSE, MAX_RELATIVE_UPDATE = 0.125, 1.0, 0.12


def ridge_correction(features, residual, ridge=RIDGE):
    # Ridge in variance-normalized feature units, solved in the smaller space.
    scale = features.square().mean(0).sqrt()
    floor = scale.square().mean().sqrt().clamp_min(1e-12) * 0.05
    scale = scale.clamp_min(floor)
    x = features / scale
    penalty = len(x) * ridge
    if x.shape[1] <= x.shape[0]:
        gram = x.mT @ x
        gram.diagonal().add_(penalty)
        weights = torch.cholesky_solve(x.mT @ residual, torch.linalg.cholesky(gram))
    else:
        gram = x @ x.mT
        gram.diagonal().add_(penalty)
        weights = x.mT @ torch.cholesky_solve(residual, torch.linalg.cholesky(gram))
    return (weights / scale[:, None]).mT.contiguous()


def frozen(devices):
    previous = ranks.report_path(120)
    earlier = base.REPORT / "pg19_training_context_fit_120" / "protocol.json"
    original = base.REPORT / "protocol.json"
    receipt = release.read(previous / "construction.json")["roles"]["postnorm_allocated"]
    reference = release.read(previous / "result.json")["roles"]["postnorm_allocated"]["development"]
    control_scores = {k: str(previous / "postnorm_allocated" / "development" / f"{k}.jsonl") for k in reference}
    if any(base.sha256(Path(path)) != reference[k]["scores_sha256"] for k, path in control_scores.items()):
        raise ValueError("Original same-parameter control scores changed")
    sources = (Path(__file__), Path(ranks.__file__), Path(base.__file__), original, earlier,
               previous / "construction.json", previous / "result.json", release.DEFAULT_PACKAGE / "standalone.json")
    parent = release.read(original)
    books = release.read(earlier)["training"]["books"]
    plan = {
        "devices": [str(d) for d in devices], "split": 32, "roles": list(ROLES), "original_overlay": receipt,
        "sources_sha256": {str(p): base.sha256(p) for p in sources}, "control_scores": control_scores,
        "fit_ids": parent["calibration"]["frozen_input_tokens"], "transport_check_books": books,
        "limits": {"ridge": RIDGE, "maximum_dose": MAX_DOSE, "maximum_relative_output_update": MAX_RELATIVE_UPDATE},
        "fit": "At the frozen narrow model's actual hidden state evaluate full parent and narrow native attention "
               "with the very same Q, K, input, masks and RoPE. Reuse exactly 2,048 WikiText train positions for "
               "ridge fit. Match pre-RMS O residual, with per-token inverse parent RMS and output norm gain. "
               "The restricted arm uses each group's matching parent/narrow O contribution and observes only "
               "that group's columns. The coupled arm targets the complete branch, can reuse any existing O column, "
               "and preserves every V row, rank, mask and physical parameter. No gradients or complete teacher replay.",
        "transport": "Use each of the two already locked disjoint PG-19 train books in continuous 2,048-token "
                     "contexts. Require nonnegative improvement for each and cap the dose at the smaller optimum "
                     "and a 12% per-group relative Frobenius correction. Fit no direction on these books. "
                     "Measure actual new BF16 output residuals on them and then evaluate the frozen original two-domain "
                     "development test. Only both original +2% teacher-paired upper bounds open independent holdouts.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists() and release.read(path) != plan:
        raise ValueError("Frozen cross-group experiment changed")
    if not path.exists():
        base.save(path, plan)
    return parent, plan


def snapshots(model, plan, device):
    receipt = plan["original_overlay"]
    active = {int(i): widths for i, widths in receipt["widths"].items() if min(widths) < base.HEAD_DIM}
    parents = {i: (model.model.layers[i].self_attn.v_proj, model.model.layers[i].self_attn.o_proj) for i in active}
    captured, readouts = {}, {i: [] for i in active}

    def parent_pass(i, module, args, kwargs):
        if kwargs.get("past_key_values") is not None:
            raise ValueError("Reference replay requires a fresh, cache-free attention layer")
        # Direct forward avoids recursively calling this hook. The incoming arguments
        # already have the layer's actual rotary embeddings and device placement.
        original_v, original_o = parents[i]

        def full_features(_module, attn_args):
            captured[i] = attn_args[0]

        with patch.object(module, "v_proj", original_v), patch.object(module, "o_proj", original_o), ExitStack() as hooks:
            hooks.callback(original_o.register_forward_pre_hook(full_features).remove)
            full = module.forward(*args, **kwargs)[0]
        captured[i] = captured[i], full

    def narrow_pass(i, module, args, raw):
        original, target = captured.pop(i)
        features = args[0].index_select(-1, module.keep)
        width = target.shape[-1]
        normalizer = model.model.layers[i].post_attention_layernorm
        radius = (target.float().square().mean(-1, keepdim=True) + normalizer.variance_epsilon).rsqrt()
        readouts[i].append((original.reshape(-1, width).cpu(), features.flatten(0, 1).cpu(),
                            target.reshape(-1, width).cpu(), raw.reshape(-1, width).cpu(), radius.flatten().cpu()))

    fit = plan["fit_ids"]
    docs = fit + [row["ids"] for row in plan["transport_check_books"]]
    with ranks.installed(model, receipt), ExitStack() as hooks:
        for i in active:
            attn = model.model.layers[i].self_attn
            hooks.callback(attn.register_forward_pre_hook(partial(parent_pass, i), with_kwargs=True).remove)
            hooks.callback(attn.o_proj.register_forward_hook(partial(narrow_pass, i)).remove)
        for row in docs:
            model.model(input_ids=torch.tensor([row], device=device), use_cache=False)
            if captured:
                raise ValueError("Incomplete physical reference/narrow attention pairing")
            print("Captured actual full and narrow V/O", len(row), flush=True)
    return active, parents, readouts, len(fit)


def solve_layer(parent_weight, packed_weight, gain, widths, documents, num_fit):
    group_size = base.QUERIES_PER_VALUE * base.HEAD_DIM
    packed_sizes = [base.QUERIES_PER_VALUE * w for w in widths]
    norm_acts, own_acts, residuals = [], [], []
    checks = []
    for i, (full, narrow, target, actual, radius) in enumerate(documents):
        dev = parent_weight.device
        norm = radius.to(dev)[:, None]
        acts = narrow.to(dev)
        residual = (target.to(dev).float() - actual.to(dev).float()) * norm
        if i >= num_fit:
            checks.append((acts, target.to(dev), norm, residual * gain))
            continue
        norm_acts.append(acts.float() * norm)
        residuals.append(residual)
        exact = full.to(dev).float().split(group_size, dim=-1)
        weights = packed_weight.float().split(packed_sizes, dim=1)
        own_acts.append([None if rank == base.HEAD_DIM else
                         (f @ teacher.float().mT - x.float() @ student.mT) * norm
                         for rank, f, x, teacher, student in zip(widths, exact, acts.split(packed_sizes, dim=1),
                             parent_weight.split(group_size, dim=1), weights, strict=True)])
    all_x = torch.cat(norm_acts)
    packed_deltas = {}
    packed_deltas[ROLES[0]] = torch.cat([
        torch.zeros_like(w, dtype=torch.float32) if width == base.HEAD_DIM else
        ridge_correction(z, torch.cat([row[g] for row in own_acts]))
        for g, (width, z, w) in enumerate(zip(widths, all_x.split(packed_sizes, 1),
            packed_weight.split(packed_sizes, 1), strict=True))], dim=1)
    packed_deltas[ROLES[1]] = ridge_correction(all_x, torch.cat(residuals))
    originals = packed_weight.float()
    weights, records = {}, {}
    for role, delta in packed_deltas.items():
        if not delta.isfinite().all():
            raise ValueError("Nonfinite cross-group regression coefficient")
        ratios = [float(d.norm() / w.norm().clamp_min(1e-12)) for d, w in zip(delta.split(packed_sizes, 1),
                                                                          originals.split(packed_sizes, 1), strict=True)]
        dose = min(MAX_DOSE, MAX_RELATIVE_UPDATE / max(max(ratios), 1e-30))
        book_costs = []
        for acts, _target, norm, weighted_residual in checks:
            pred = (acts.float() @ delta.mT) * norm * gain
            optimum = float((pred * weighted_residual).sum() / pred.square().sum().clamp_min(1e-30))
            dose = max(0.0, min(dose, optimum))
            book_costs.append({"local_positive_optimum": optimum, "before": float(weighted_residual.square().sum())})
        weight = (originals + delta * dose).to(packed_weight.dtype)
        # Check the actual cast weights, using the exact original BF16 readout as the anchor.
        for conditions, (acts, target, norm, _residual) in zip(book_costs, checks, strict=True):
            new = torch.nn.functional.linear(acts, weight)
            conditions["after"] = float(((target.float() - new.float()) * norm * gain).square().sum())
        record = {"raw_relative_update_by_group": ratios, "dose": dose, "books": book_costs}
        weights[role] = weight.cpu()
        records[role] = record
    return weights, records


def fit_export(model, plan, device):
    active, parents, observations, num_fit = snapshots(model, plan, device)
    placement = plan["original_overlay"]
    source_sha = placement["sha256"]
    source = Path(placement["path"])
    if base.sha256(source) != source_sha:
        raise ValueError("Archived value overlay changed")
    export, diagnostics = {role: {} for role in ROLES}, {}
    with safe_open(source, framework="pt", device="cpu") as reference:
        for i, widths in active.items():
            key = f"model.layers.{i}.self_attn.o_proj.weight"
            raw = parents[i][1].weight
            gain = model.model.layers[i].post_attention_layernorm.weight.float()
            weights, records = solve_layer(raw, reference.get_tensor(key).to(raw.device), gain,
                                           widths, observations.pop(i), num_fit)
            diagnostics[i] = records
            for role in ROLES:
                export[role][key] = weights[role]
            print("Physically fitted output columns", i, flush=True)
        receipts = {}
        for role, weights in export.items():
            file = OUT / f"{role}.safetensors"
            expected = {name: weights[name] if name in weights else reference.get_tensor(name)
                        for name in reference.keys()}
            save_file(expected, file, metadata={"format": "pt"})
            with safe_open(file, framework="pt", device="cpu") as restored:
                if set(restored.keys()) != expected.keys() or any(
                    not w.isfinite().all() or not restored.get_tensor(name).view(torch.uint16).equal(w.view(torch.uint16))
                    for name, w in expected.items()
                ):
                    raise ValueError("Failed to round-trip the actual BF16 O-column repair")
            receipts[role] = {**placement, "path": str(file), "sha256": base.sha256(file)}
    return receipts, diagnostics


@torch.inference_mode()
def run(devices):
    parent, plan = frozen(devices)
    receipt = plan["original_overlay"]
    receipt["widths"] = {int(i): row for i, row in receipt["widths"].items()}
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    with shared.olmo_layer_rope(model):
        started = monotonic()
        receipts, diagnostics = fit_export(model, plan, devices[0])
        base.save(REPORT / "construction.json", {"roles": receipts, "fit_seconds": monotonic() - started,
                                                 "layer_diagnostics": diagnostics})
        results = {}
        for role in ROLES:
            with ranks.installed(model, receipts[role]), patch.object(base, "REPORT", REPORT):
                dev = base.evaluate(model, tokenizer, parent, role, "development")
                admitted = all(row["passes_2pct"] for row in dev.values())
                hold = base.evaluate(model, tokenizer, parent, role, "holdout") if admitted else None
            comparisons = {k: shared.compare(Path(plan["control_scores"][k]), REPORT / role / "development" /
                                             f"{k}.jsonl") for k in dev}
            results[role] = {"development": dev, "holdout": hold, "against_same_budget": comparisons,
                             "passes_language_gate": hold is not None and all(row["passes_2pct"] for row in hold.values())}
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
