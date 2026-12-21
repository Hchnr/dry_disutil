"""Fold removed FFN responses into retained columns while preserving verified source decisions."""

import argparse
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_action_advantage_gate as causal
from scripts import olmo31_fold_swiglu_action_gate as fold
from scripts import olmo31_full_outcome_transfer as originals
from scripts import olmo31_full_path_null_merge as recording
from scripts import olmo31_reachable_fork_merge as reach
from scripts import olmo31_whole_teacher_null_merge as authors

io, trial, native = fold.io, fold.trial, fold.native
REPORT = fold.REPORT.parent / "native_branch_compensation"
WORK = fold.WORK.parent / "olmo31_native_branch_compensation"
LOCK = REPORT / "protocol.json"
FEATURES_PER_REMOVED, RIDGE, CONTEXT, SAMPLE = 128, 1e-3, 512, 128
MATRIX = fold.MATRICES[-1]


def rank_author(key):
    return hashlib.sha256(f"native-ffn-preservation/20261223/{key}".encode()).digest()


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    base = fold.freeze()
    history = authors.freeze()
    if base["anchor"] != history["anchor"]:
        raise ValueError("Archived author states use a different anchor")
    source = fold.REPORT / "fold_candidate.json"
    fit = trial.read(fold.REPORT / "fit.json")
    io.verify(fold.LOCK, fit["protocol_sha256"])
    io.verify(fold.LOCK, trial.read(source)["protocol_sha256"])
    if len(fit["chosen_channels"]) != len(base["positives"]):
        raise ValueError("Folded channel budget drifted")
    rows = {d: sorted(group, key=lambda q: rank_author(q["id"])) for d, group in history["author_fit"].items()}
    authors_only = {q["id"] for group in rows.values() for q in group}
    excluded = {q["id"] for label in ("guard", "author_check", "discovery") for group in base[label].values() for q in group}
    if authors_only & excluded or any(len(group) != 8 for group in rows.values()):
        raise ValueError("The separate teacher-history calibration pool is missing or overlaps existing evaluation")
    paths = (Path(__file__), Path(fold.__file__), Path(recording.__file__), Path(authors.__file__),
             fold.LOCK, authors.LOCK, source, fold.REPORT / "fit.json", fold.REPORT / "fold_candidate_cold_reload.json",
             fold.REPORT / "fold_candidate_author.json", fold.REPORT / "fold_retired_author.json",
             fold.WORK / "fold_anchor_author_raw.json", fold.WORK / "fold_candidate_author_raw.json",
             fold.WORK / "fold_retired_author_raw.json", Path(base["original_guard"]),
             Path("src/drydistill/olmo_decode.py"))
    plan = base | {"pins": {str(p): io.sha(p) for p in paths}, "source_receipt": str(source),
                   "channels": fit["chosen_channels"], "fit_teacher": {d: v[:6] for d, v in rows.items()},
                   "check_teacher": {d: v[6:] for d, v in rows.items()},
                   "settings": {"features_per_removed": FEATURES_PER_REMOVED, "ridge": RIDGE,
                                "author_context": CONTEXT, "author_samples": SAMPLE},
                   "method": "Reconstruct each retired activation from retained channels via weighted ridge. Use the "
                             "ten complete original native guard paths and twelve separate teacher-history prefixes "
                             "replayed in the anchor. Give math guards, code guards, math teacher history and code "
                             "teacher history equal total weight; divide each group equally across trajectories and "
                             "positions. Select top absolute activation cosine predictors per removed feature on those "
                             "fits only. Project coefficient space away from the seven verified source activations "
                             "because the existing folded channels already restore those retired responses there. "
                             "Fold the reconstructed directions into original retained down columns and cast to BF16.",
                   "control": "Use exactly the same retained weight change on the original model with the seven "
                              "retired down columns zero, versus on the folded model with its frozen seven source edits.",
                   "gate": "Original author cohort is an old repair check. Require no original guard/author losses, "
                           "natural source recoveries and actual positive native margin in both domains, and newly "
                           "passed author cases beyond both original and compensated removal in both domains before "
                           "confirming with complete teachers or opening any disjoint independent panel."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def teacher_history(model, plan):
    latest = []
    hook = model.model.layers[-1].mlp.down_proj.register_forward_pre_hook(lambda _mod, args: latest.append(args[0]))
    device = next(model.parameters()).device
    result = {}
    cost = {}
    try:
        with torch.inference_mode(), olmo_layer_rope(model):
            for split in ("fit_teacher", "check_teacher"):
                for domain, rows in plan[split].items():
                    key = f"{split}_{domain}"
                    history = []
                    forwards = 0
                    for q in rows:
                        ids = (q["input_ids"] + q["teacher_tokens"])[:CONTEXT]
                        beginning = len(q["input_ids"]) - 1
                        count = min(SAMPLE, len(ids) - beginning)
                        if count < 2:
                            raise ValueError(f"Missing calibration history: {q['id']}")
                        indices = torch.linspace(beginning, len(ids) - 1, count, device=device).long()
                        latest.clear()
                        model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
                        history.append(latest[0][0].index_select(0, indices).clone())
                        forwards += len(ids)
                    result[key] = history
                    cost[key] = {"prefixes": len(history), "actual_forward_tokens": forwards,
                                 "selected_positions": sum(len(x) for x in history)}
    finally:
        hook.remove()
    return result, cost


def weighted_states(groups):
    frames, weights = [], []
    for rows in groups.values():
        for row in rows:
            frames.append(row)
            weights.append(torch.full((len(row),), (len(groups) * len(rows) * len(row)) ** -0.5,
                                      device=row.device, dtype=torch.float32))
    return torch.cat(frames), torch.cat(weights)


def fit_map(states, row_factor, retired, sources):
    value = states.float().mul_(row_factor[:, None])
    scale = value.norm(dim=0).clamp_min(1e-6)
    target = value.index_select(1, retired)
    normalized = value.div_(scale)
    related = (normalized.T @ target).abs() / target.norm(dim=0).clamp_min(1e-8)
    related.index_fill_(0, retired, -torch.inf)
    support = related.topk(FEATURES_PER_REMOVED, dim=0).indices.flatten().unique(sorted=True)
    design = normalized.index_select(1, support)
    at_source = sources.float().index_select(1, support) / scale[support]
    q, r = torch.linalg.qr(at_source.T.contiguous(), mode="reduced")
    if float(r.diagonal().abs().min()) <= 1e-6 * float(r.diagonal().abs().max()):
        raise ValueError("Protected source states are linearly degenerate at frozen tolerance")
    spread = design - (design @ q) @ q.T
    gram = (spread.T @ spread).double()
    ridge = float(gram.diagonal().mean()) * RIDGE
    gram.diagonal().add_(ridge)
    rhs = (spread.T @ target).double()
    solution = torch.linalg.solve(gram, rhs).float()
    solution = (solution - q @ (q.T @ solution)) / scale[support, None]
    return support, solution, {"ridge": ridge, "continuous_max_abs_source_activation": float(
        (sources.float().index_select(1, support) @ solution).abs().max())}


@torch.inference_mode()
def local_metrics(group, base, retired, support, repaired, intended, chunk=256):
    original_term = base.index_select(1, retired).float()
    applied = repaired.float() - base.index_select(1, support).float()
    stripped = base.clone()
    stripped.index_fill_(1, retired, 0)
    replaced = stripped.clone()
    replaced.index_copy_(1, support, repaired)
    tube = (0.0, 0.0, 0.0, 0.0, 0.0)
    count = 0
    for x in group:
        for band in x.split(chunk):
            count += len(band)
            affected = band.index_select(1, retired).float() @ original_term.T
            added = band.index_select(1, support).float()
            unrounded = added @ intended.T
            actual = added @ applied.T
            teacher = F.linear(band, base).float()
            removed_error = teacher - F.linear(band, stripped).float()
            realized_error = teacher - F.linear(band, replaced).float()
            signals = affected, affected - unrounded, affected - actual, removed_error, realized_error
            tube = tuple(x + float(s.square().sum(dtype=torch.float64)) for x, s in zip(tube, signals, strict=True))
    return {"positions": count, "relative_continuous_error": tube[1] / tube[0],
            "relative_actual_weight_error": tube[2] / tube[0], "native_bf16_relative_error": tube[4] / tube[3],
            "retired_native_squared_error": tube[3], "repaired_native_squared_error": tube[4]}


@torch.inference_mode()
def construct(model, tok, plan):
    guard, inputs, sources = fold.collect(model, tok, plan)
    teacher, token_cost = teacher_history(model, plan)
    groups = {k: v for k, v in teacher.items() if k.startswith("fit_")}
    offset = 0
    width = model.model.layers[-1].mlp.gate_proj.in_features
    for domain, queue in plan["guard"].items():
        grouped = []
        for q in queue:
            size = len(q["input_ids"]) + len(guard[domain][q["id"]]["tokens"])
            grouped.append(inputs[offset:offset + size, width:].contiguous())
            offset += size
        groups[f"guard_{domain}"] = grouped
    if offset != len(inputs):
        raise ValueError("Original native guard histories were misaligned")
    del inputs
    matrix, factor = weighted_states(groups)
    base = model.get_parameter(MATRIX).detach().clone()
    retired = torch.tensor(plan["channels"], device=base.device)
    spikes = torch.stack([sources[row["id"]]["activation"] for row in plan["positives"]])
    support, coefficients, fit = fit_map(matrix, factor, retired, spikes)
    del matrix, factor
    old = base.index_select(1, support)
    proposed = base.index_select(1, retired).float() @ coefficients.T
    repaired = (old.float() + proposed).bfloat16()
    actual = repaired.float() - old.float()
    grouped_metrics = {k: local_metrics(v, base, retired, support, repaired, proposed) for k, v in (groups | teacher).items()}
    diagnostics = {"channels": retired.tolist(), "retained_support": support.tolist(), "fit": fit, "calibration_cost": token_cost,
                   "actual_bf16_source_output_l2": (spikes.float().index_select(1, support) @ actual.T).norm(dim=1).tolist(),
                   "physical_bf16_squared_motion": float(actual.square().sum(dtype=torch.float64)),
                   "bf16_values_changed_in_retained_columns": int((old != repaired).sum()),
                   "fit_and_unfitted_group_metrics": grouped_metrics}
    replacement = base.clone()
    replacement.index_copy_(1, support, repaired)
    return guard, replacement, diagnostics


def run(plan, device):
    torch.set_float32_matmul_precision("highest")
    model, tok = native.load_model(plan["anchor"], device)
    original, compensated, fit = construct(model, tok, plan)
    io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **fit})
    print("compensated retired physical response", fit["fit_and_unfitted_group_metrics"], flush=True)
    archive = trial.read(fold.WORK / "fold_anchor_author_raw.json")["rows"]
    parents = {k: trial.read(fold.REPORT / f"fold_{k}_author.json") for k in ("candidate", "retired")}
    for role, record in parents.items():
        io.verify(fold.LOCK, record["protocol_sha256"])
        io.verify(fold.WORK / f"fold_{role}_author_raw.json", record["raw_sha256"])
    receipt = trial.read(Path(plan["source_receipt"]))["model"]
    shard = Path(receipt["path"]) / "model.safetensors"
    io.verify(shard, receipt["shards"][shard.name])
    cols = torch.tensor(plan["channels"], device=device)
    cpu_cols = cols.cpu()
    heads = [model.get_parameter(k) for k in fold.MATRICES[:2]]
    plain = [w.detach().index_select(0, cols) for w in heads]
    with safe_open(shard, framework="pt", device="cpu") as file:
        new_head = [file.get_tensor(k).index_select(0, cpu_cols).to(device) for k in fold.MATRICES[:2]]
        shifted = file.get_tensor(MATRIX).index_select(1, cpu_cols).to(device)
    final_down = model.get_parameter(MATRIX)
    frozen_choices = [q | {"chosen": q["alternative"], "rival": q["winner"]} for q in plan["positives"]]
    results = {}
    for tag, rows, down in (("compensated_replacement", new_head, shifted),
                            ("compensated_removal", plain, torch.zeros_like(shifted))):
        with torch.no_grad():
            final_down.copy_(compensated)
            final_down.index_copy_(1, cols, down)
            for weight, row in zip(heads, rows, strict=True):
                weight.index_copy_(0, cols, row)
        observed = {}
        for d, queue in plan["discovery"].items():
            observed.update(recording.native_actions(model, plan, d, queue, frozen_choices))
        construction = authors.free_run(model, tok, plan, "discovery")
        guard = authors.free_run(model, tok, plan, "guard")
        held = authors.free_run(model, tok, plan, "author_check")
        gains, losses = fold.changes(archive, held)
        supported = {d: [k for k, row in group.items() if row["pass"] and row["finish"] == "eos" and k in observed
                         and observed[k]["same_expected_action"] and observed[k]["margin"] > 0]
                     for d, group in construction.items()}
        note = {"protocol_sha256": io.sha(LOCK), "held_gains": gains, "held_losses": losses,
                "held_scores": {d: sum(x["pass"] for x in v.values()) for d, v in held.items()},
                "protected_losses": {d: [k for k,v in rows.items() if original[d][k]["pass"] and not v["pass"]] for d,rows in guard.items()},
                "exact_original_protections": {d: sum(reach.equal_path(original[d][k], v) for k,v in rows.items()) for d,rows in guard.items()},
                "source_recovered_with_positive_margin": supported, "source_margins": observed}
        raw = WORK / f"{tag}_raw.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "guard": guard, "author_check": held, "construction": construction})
        note["raw_sha256"] = io.sha(raw)
        io.write_json(REPORT / f"{tag}_author.json", note)
        results[tag] = note
        print(tag, note, flush=True)
        names = fold.MATRICES if tag == "compensated_replacement" else [MATRIX]
        with patch.multiple(trial, WORK=WORK, REPORT=REPORT, LOCK=LOCK):
            trial.physical_copy(tag, plan["anchor"], {key: model.get_parameter(key).detach().cpu() for key in names}, fit)
    candidate, control = results["compensated_replacement"], results["compensated_removal"]
    clean = not any(candidate["protected_losses"].values()) and not any(candidate["held_losses"].values())
    distinct = {d: sorted(set(cases) - set(control["held_gains"][d])) for d, cases in candidate["held_gains"].items()}
    passed = clean and all(candidate["source_recovered_with_positive_margin"].values()) and all(distinct.values())
    io.write_json(REPORT / "author_admission.json", {"protocol_sha256": io.sha(LOCK), "passed_before_teacher_confirmation": passed,
                                                   "distinct_gains": distinct, "independent_opened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    incoming = freeze()
    print("frozen shared channel compensation", io.sha(LOCK), flush=True)
    if not args.freeze_only:
        with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            run(incoming, device)
