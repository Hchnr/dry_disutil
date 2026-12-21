"""Calibrate physically fixed Q/K compensation rows against the teacher's RMS energy."""

import argparse
import fcntl
import gc
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.optimize import lsq_linear
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.query_compact import CompactProjection
from drydistill.width_search import load_variable
from scripts import audit_olmo31_long_guard_compact_numerics as replay
from scripts import fit_olmo31_long_math_guard as closed
from scripts import olmo31_role_readout_fit_compact as role
from scripts import olmo31_static_body_first_margin_guard as large
from scripts.ifeval_run import sha, verify, write_json

source = large.source
READ = replay.READ
REPORT = large.REPORT / "rms_calibration"
WORK = large.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ESTIMATE = REPORT / "calibration.json"
WEIGHTS = WORK / "radial_rows.safetensors"
ARMS = ("dense", "pca", "radial_scale", "radial_diagonal", "denominator_oracle")
PHYSICAL = ARMS[2:4]
GROUPS = replay.GROUPS


def freeze():
    archive = replay.freeze()
    receipt = large.REPORT / "physical_audit.json"
    baseline = READ(receipt)
    dense = READ(role.SOURCE)
    verify(large.LOCK, baseline["protocol_sha256"])
    if baseline["physical_parameters"] != 7_180_337_152:
        raise ValueError("Expected the frozen 1.6124% layout")
    code_archive = READ(closed.BUILD)
    raw = Path(code_archive["source_code_raw"])
    verify(raw, code_archive["source_code_sha256"])
    pins = (Path(__file__), replay.LOCK, Path(replay.__file__), large.LOCK, receipt, role.SOURCE,
            role.SOURCE.with_name("protocol.json"), closed.BUILD, closed.parent.phase.ROWS, raw,
            Path("src/drydistill/query_compact.py"))
    protocol = {
        "pins": {str(p): sha(p) for p in pins},
        "large": baseline, "dense": dense, "paths": archive["paths"], "native_shapes": archive["native_shapes"],
        "fit_math": archive["old_id_split"]["development_A"], "validation_math": archive["old_id_split"]["development_B"],
        "code_archive": str(raw), "samples_per_trajectory": 48, "arms": list(ARMS),
        "ridge_fraction": .001, "coefficient_bounds": [.125, 8.],
        "scope": "Fixed 1.61241168% physical layout and bit-identical fitted dense head. Refit only the existing "
                 "16 compensation rows of each compact projection on frozen old Math-forward histories and "
                 "previous successful program histories. Fixed two parameter-equivalent recipes and an "
                 "exact nonphysical oracle. Use the other four old math IDs only as same-history validation. "
                 "No newly authored questions or labels are read or used for calibration or selection.",
        "gate": "Do not increase validation disagreements in either original phrasing or introduce a first "
                "or early (positions 0 through 31) disagreement; strictly reduce total validation late "
                "(positions >= 256) disagreements. Select by lowest validation disagreements and then "
                "the original launch shape (rescaling before analytic diagonal).",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCK.exists() and READ(LOCK) != protocol:
        raise ValueError("The old-history calibration protocol changed")
    if not LOCK.exists():
        write_json(LOCK, protocol)
    return protocol


def open_models(plan, device):
    dense, body = plan["dense"], plan["large"]
    root = Path(dense["path"])
    for filename, digest in dense["shards"].items():
        verify(root / filename, digest)
    other = Path(body["checkpoint"])
    verify(other / "model.safetensors", body["model_sha256"])
    dense = source.approximate.prior.compression_nll.load_checkpoint(root, device)
    narrow = load_variable(other, device)
    edited = torch.tensor(role.ROWS, device=device)
    narrow.lm_head.weight[edited] = dense.lm_head.weight[edited]
    if not torch.equal(narrow.lm_head.weight, dense.lm_head.weight):
        raise ValueError("The physical layout does not share all other dense head rows")
    if sum(p.numel() for p in narrow.parameters()) != body["physical_parameters"]:
        raise ValueError("The old fixed layout is not the registered parameter count")
    return dense, narrow


def projection_inventory(teacher, compact):
    bank = {}
    for i, (a, b) in enumerate(zip(teacher.model.layers, compact.model.layers, strict=True)):
        for s in ("q", "k"):
            thin = getattr(b.self_attn, f"{s}_proj")
            if not isinstance(thin, CompactProjection):
                continue
            wide = getattr(a.self_attn, f"{s}_proj")
            norm = getattr(b.self_attn, f"{s}_norm")
            if thin.rank != 16 or thin.diagonal or not torch.equal(wide.weight[thin.keep], thin.weight[:-16]):
                raise ValueError("Unexpected rank or changed retained coordinates")
            omit = torch.ones(thin.out_features, device=thin.weight.device, dtype=torch.bool)
            omit[thin.keep] = False
            if torch.count_nonzero(norm.weight[omit]):
                raise ValueError("Compensation coordinates must keep zero gain")
            bank[i, s] = (wide, thin, norm, omit)
    return bank


def selected_prompts(plan):
    for group in GROUPS:
        for row in plan["paths"][group]:
            if row["id"] in plan["fit_math"]:
                # The terminal action has a predecessor, which must also be sampled.
                sequence = row["prompt"]+row["history"][:-1]
                yield group, row["id"], sequence, len(row["prompt"])-1
    cases = READ(closed.parent.phase.ROWS)
    archived = READ(plan["code_archive"])
    for group, rows in archived.items():
        lookup = {x["id"]: x["input_ids"] for x in cases[group]}
        for item in rows:
            if item["strict"] and item["strict_format"]:
                p = lookup[item["id"]]
                yield "code", f"{group}/{item['id']}", p+item["tokens"], len(p)-1


def statistics(hidden, models):
    dense, thin, norm, dropped = models
    values = dense(hidden).float().square()
    reference = values[:, dropped].sum(-1)
    scale = (values.sum(-1)+norm.variance_epsilon*thin.out_features).reciprocal()
    sketch = F.linear(hidden, thin.weight[-thin.rank:]).float().square()
    remainder = dense.weight[dropped].float().square().sum(0)-thin.weight[-16:-1].float().square().sum(0)
    diag = remainder.clamp_min(0).sqrt().to(thin.weight.dtype)
    diagonal = hidden.float().square() @ diag.float().square()
    return reference, scale, sketch, diagonal, diag


def coefficient(features, target, importance, plan):
    x = (features*importance[:, None]).double().cpu().numpy()
    y = (target*importance).double().cpu().numpy()
    reg = max(float((x*x).sum(0).mean())*plan["ridge_fraction"], 1e-15)**.5
    size = x.shape[1]
    fit = lsq_linear(np.vstack((x, reg*np.eye(size))), np.concatenate((y, np.full(size, reg))),
                     bounds=plan["coefficient_bounds"])
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Physical nonnegative radial reweighting did not converge")
    return torch.from_numpy(fit.x).to(features.device, dtype=torch.float32)


@torch.inference_mode()
def fit(plan, device):
    if ESTIMATE.exists():
        prior = READ(ESTIMATE)
        verify(LOCK, prior["protocol_sha256"])
        verify(WEIGHTS, prior["weights_sha256"])
        return
    dense, compact = open_models(plan, device)
    projections = projection_inventory(dense, compact)
    captured = {i: [] for i, s in projections if s == "q"}
    sites, records = [], []
    with ExitStack() as hooks, decoder_layer_rope():
        for i in captured:
            layer = dense.model.layers[i].self_attn.q_proj
            hooks.enter_context(layer.register_forward_pre_hook(
                lambda _module, args, idx=i: captured[idx].append(args[0][0, sites[0]].detach().clone())
            ))
        rows = list(selected_prompts(plan))
        domain_counts = {group: sum(label == group for label, *_ in rows) for group in {*GROUPS, "code"}}
        for group, key, sequence, start in rows:
            if start >= len(sequence):
                raise ValueError("No valid post-prompt activations")
            sites[:] = [torch.linspace(start, len(sequence)-1, plan["samples_per_trajectory"],
                                       device=device).round().long().unique()]
            ids = torch.tensor(sequence, device=device)[None]
            dense.model(input_ids=ids, use_cache=False)
            records.append({"group": group, "id": key, "fit_positions": len(sites[0])})
    total = sum(x["fit_positions"] for x in records)
    print("frozen energy activations", total, domain_counts, flush=True)
    # Each domain gets equal weight; each underlying fitted trajectory contributes its own mean.
    balanced = torch.tensor([1/(domain_counts[q["group"]]*q["fit_positions"])**.5
                             for q in records for _ in range(q["fit_positions"])], device=device)
    tensors, report = {}, []
    for (i, s), models in projections.items():
        hidden = torch.cat(captured[i])
        target, site_scale, sketches, d, diag = statistics(hidden, models)
        radial = sketches.sum(1, keepdim=True)
        inputs = torch.cat((sketches[:, :-1], d[:, None]), dim=-1)
        single = coefficient(radial, target, site_scale*balanced, plan)
        mixed = coefficient(inputs, target, site_scale*balanced, plan)
        thin = models[1]
        old = thin.weight[-16:].detach()
        a = (old.float()*single.sqrt()).to(old.dtype)
        b = (torch.cat((old[:-1], diag[None])).float()*mixed.sqrt()[:, None]).to(old.dtype)
        for arm, rows in zip(PHYSICAL, (a, b), strict=True):
            tensors[f"{arm}.{i}.{s}"] = rows.cpu().contiguous()
        actual = (
            radial.flatten(),
            F.linear(hidden, a).float().square().sum(-1),
            F.linear(hidden, b[:-1]).float().square().sum(-1) + hidden.float().square() @ b[-1].float().square(),
        )
        report.append({"layer": i, "side": s, "fit_scale": single.tolist(), "fit_diagonal_coefficients": mixed.tolist(),
                       "mean_removed_energy_fraction": float((target*site_scale).mean()),
                       "relative_removed_energy_rmse": {arm: float((((r-target)*site_scale)**2).mean().sqrt())
                              for arm, r in zip(("pca", *PHYSICAL), actual, strict=True)}})
    save_file(tensors, str(WEIGHTS), metadata={"protocol_sha256": sha(LOCK)})
    record = {"protocol_sha256": sha(LOCK), "weights_sha256": sha(WEIGHTS), "positions": total,
              "trajectories": records, "sides": report}
    write_json(ESTIMATE, record)
    print(ESTIMATE, "energy fit", len(report), "physical projections", flush=True)


def variants(net, projections, rows, arm):
    scope = ExitStack()
    if arm == "pca":
        return scope
    for (i, s), (wide, thin, norm, _) in projections.items():
        block = net.model.layers[i].self_attn
        if arm == "denominator_oracle":
            projected = replay.DenominatorOnly(thin, wide, norm)
            scope.enter_context(patch.object(block, f"{s}_norm", torch.nn.Identity()))
        else:
            projected = CompactProjection(thin.weight.shape[1], thin.out_features, thin.keep.tolist(), thin.rank,
                                          thin.weight.device, thin.weight.dtype, arm=="radial_diagonal")
            w = torch.cat((thin.weight[:-thin.rank], rows[f"{arm}.{i}.{s}"]))
            projected.weight = torch.nn.Parameter(w, requires_grad=False)
        scope.enter_context(patch.object(block, f"{s}_proj", projected))
    return scope


@torch.inference_mode()
def evaluate(plan, group, device):
    receipt = REPORT / f"{group}.json"
    if receipt.exists():
        previous = READ(receipt)
        verify(LOCK, previous["protocol_sha256"])
        verify(previous["raw"], previous["raw_sha256"])
        return
    construct = READ(ESTIMATE)
    verify(LOCK, construct["protocol_sha256"])
    verify(WEIGHTS, construct["weights_sha256"])
    dense, compact = open_models(plan, device)
    bank, rows = projection_inventory(dense, compact), load_file(str(WEIGHTS), device=str(device))
    found, target_ids = {}, None
    for arm in ARMS:
        net = dense if arm == "dense" else compact
        with ExitStack() if arm == "dense" else variants(net, bank, rows, arm):
            log, mask = replay.replay(net, group, plan, target_ids)
        if arm == "dense":
            target_ids = torch.from_numpy(log[..., 0]).to(device, dtype=torch.int64)
        found[arm] = log.tolist()
        gc.collect()
        torch.cuda.empty_cache()
        bad = int(((log[...,0] != np.array(found["dense"])[...,0]) & mask).sum())
        print(group, arm, "decisions", int(mask.sum()), "mismatches", bad, flush=True)
    raw = WORK / f"{group}.json"
    replay.old.SAVE(raw, {"log": found, "mask": mask.tolist(),
                         "ids": [q["id"] for q in plan["paths"][group]]})
    write_json(receipt, {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw)})


def summarize(plan):
    score, receipts, decisions = {}, {}, {}
    for group in GROUPS:
        path = REPORT/f"{group}.json"
        named = READ(path)
        verify(LOCK, named["protocol_sha256"])
        verify(named["raw"], named["raw_sha256"])
        receipts[str(path)] = sha(path)
        raw = READ(named["raw"])
        mask, log = np.asarray(raw["mask"]), {k: np.asarray(v) for k, v in raw["log"].items()}
        valid = mask & np.isin(raw["ids"], plan["validation_math"])[None,:]
        cut = np.arange(len(valid))[:,None]
        bad_before = log["pca"][...,0] != log["dense"][...,0]
        output = {}
        for arm in ARMS[1:]:
            bad = log[arm][...,0] != log["dense"][...,0]
            output[arm] = {
                "older_all_disagreements": int((mask & bad).sum()),
                "validation_positions": int(valid.sum()),
                "validation_disagreements": int((valid & bad).sum()),
                "validation_early_new": int((valid & (cut<32) & bad & ~bad_before).sum()),
                "validation_late_restored": int((valid & (cut>=256) & ~bad & bad_before).sum()),
                "validation_late_new": int((valid & (cut>=256) & bad & ~bad_before).sum()),
                "margin_mean_abs_difference": float(np.abs((log[arm][...,2]-log["dense"][...,2])[valid]).mean()),
                "target_abs_logit_error": float(np.abs((log[arm][...,3]-log["dense"][...,3])[valid]).mean()),
            }
        score[group] = output
    possible = []
    for arm in (*PHYSICAL, "denominator_oracle"):
        pair = [(v["pca"], v[arm]) for v in score.values()]
        checks = {
            "both_wordings_no_disagreement_increase": all(a["validation_disagreements"]>=b["validation_disagreements"]
                                                         for a,b in pair),
            "no_early_increase": not any(b["validation_early_new"] for _,b in pair),
            "late_net_recovery": sum(b["validation_late_restored"]-b["validation_late_new"] for _,b in pair),
        }
        decisions[arm] = checks
        if arm in PHYSICAL and all((checks["both_wordings_no_disagreement_increase"], checks["no_early_increase"],
                                    checks["late_net_recovery"]>0)):
            possible.append((sum(b["validation_disagreements"] for _,b in pair), PHYSICAL.index(arm), arm))
    selected = min(possible)[-1] if possible else None
    profile = {"protocol_sha256": sha(LOCK), "receipts": receipts, "by_wording": score,
               "decision": decisions, "selected": selected}
    write_json(REPORT/"comparison.json", profile)
    print(profile["by_wording"], decisions, selected, flush=True)


def publish(plan):
    selected = READ(REPORT/"comparison.json")
    verify(LOCK, selected["protocol_sha256"])
    arm = selected["selected"]
    if arm not in PHYSICAL:
        raise ValueError("No calibration recipe passed the frozen native development gate")
    verify(WEIGHTS, READ(ESTIMATE)["weights_sha256"])
    base = Path(plan["large"]["checkpoint"])
    configs = READ(base/"config.json")
    rows = load_file(str(WEIGHTS))
    from safetensors import safe_open

    rebuilt = {}
    with safe_open(base/"model.safetensors", framework="pt", device="cpu") as check:
        for i, pair in enumerate(zip(configs["compact_query"], configs["compact_key"], strict=True)):
            for side, option in zip(("q","k"), pair, strict=True):
                if option is None:
                    continue
                l = f"model.layers.{i}.self_attn.{side}"
                old = check.get_tensor(l+"_proj.weight")
                weight = torch.cat((old[:-option["rank"]], rows[f"{arm}.{i}.{side}"]))
                gain = check.get_tensor(l+"_norm.weight")
                rebuilt.setdefault(i,{})[side] = weight, gain, option | {"diagonal": arm=="radial_diagonal"}
    destination = WORK / f"role_readout_fit_{arm}"
    condensed = {"dense_static": plan["dense"]}
    winner = {"parameters_removed": plan["large"]["parameters_removed"]}
    with patch.multiple(source, REPORT=REPORT, LOCK=LOCK, OUT=destination):
        source.export(condensed, rebuilt, winner)
    audit = READ(REPORT/"physical_audit.json")
    receipt = {"protocol_sha256": sha(LOCK), "models": {f"role_readout_fit_{arm}": {
        "path": str(destination), "parameters": audit["physical_parameters"],
        "shards": {"model.safetensors": audit["model_sha256"]}}}}
    write_json(REPORT/"registered_models.json", receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", *GROUPS, "report", "publish"))
    cli.add_argument("--device", type=int, choices=(2, 3), default=2)
    arg = cli.parse_args()
    plan = freeze()
    if arg.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif arg.stage == "report":
        summarize(plan)
    elif arg.stage == "publish":
        publish(plan)
    else:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", arg.device)
        torch.cuda.set_device(device)
        lease = role.held.native.official.linear.WORK.parent/f"cuda{arg.device}.lease"
        with lease.open("a") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX)
            if arg.stage == "fit":
                fit(plan, device)
            else:
                evaluate(plan, arg.stage, device)
