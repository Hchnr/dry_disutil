"""Render a zero-data Q/K projection update from the leading teacher phase factor."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

from drydistill import rope_gain_merge as pairing
from drydistill import rope_projection_merge as factor
from scripts import olmo31_joint_gain_rounding as evaluation
from scripts.ifeval_run import sha, verify, write_json

REPORT = evaluation.REPORT / "projection_reconstruction"
WORK = evaluation.WORK / "projection_reconstruction"
LOCK = REPORT / "protocol.json"
CALC = REPORT / "construction.json"
NAME = "rank_one"
READ = evaluation.READ
MAX_RELATIVE_ROW = .02
MAX_RELATIVE_SCALE = .0001
MIN_PROXY_IMPROVEMENT = .001
CHUNK = 256


def freeze():
    base = evaluation.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for file, expected in plan["pins"].items():
            verify(Path(file), expected)
        return plan
    floor = evaluation.REPORT / "projection_rank_floor.json"
    pins = (Path(__file__), Path(factor.__file__), Path(pairing.__file__),
            Path(evaluation.__file__), evaluation.LOCK, floor, evaluation.panel.CASES)
    plan = base | {
        "pins": {str(p): sha(p) for p in pins},
        "relative_row_or_gain_limit": MAX_RELATIVE_ROW,
        "relative_global_projection_scale_limit": MAX_RELATIVE_SCALE,
        "minimal_whole_proxy_improvement": MIN_PROXY_IMPROVEMENT,
        "design": "Match the dominant complex rank-one teacher average separately per phase. Convert "
                  "the resulting Q/K factors to real projection rows with their original continuous "
                  "row norms, and write missing amplitude into the existing gains. Round both to BF16 "
                  "and only retain a full phase when absolute weight and gain relative steps are no "
                  "more than 2% and the independent-input per-plane objective decreases. Recompute "
                  "normalizers from the full BF16 physical layer; verify a distinct whole-layer "
                  "gate before exporting. No sample enters construction.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not LOCK.exists():
            write_json(LOCK, plan)
        elif READ(LOCK) != plan:
            raise ValueError("Concurrent workers constructed different protocols")
    return plan


def by_plane(raw, heads):
    return raw.reshape(heads, 2, -1, raw.shape[-1]).transpose(1, 2).flatten(0, 1)


def by_weight(planes, heads):
    return planes.reshape(heads, -1, 2, planes.shape[-1]).transpose(1, 2).reshape(-1, planes.shape[-1])


def effective(rows, gain, scale):
    parts = (rows.double() * gain.double()[..., None]) / scale
    return torch.complex(parts[:, 0], parts[:, 1])


def projection_rms(planes):
    return (planes.double().square().sum() / (len(planes) * 2)).sqrt()


def kernel_loss(student, teachers):
    inner = evaluation.writer.kernel_inner
    c, m = teachers
    q, k = student
    combined = .25 * (inner(*c, *c) + 2 * inner(*c, *m) + inner(*m, *m))
    return (combined + inner(q, k, q, k) - inner(q, k, *c) - inner(q, k, *m)).clamp_min(0)


def proposal(plan, models, index, device):
    stem = f"model.layers.{index}.self_attn."
    projections = tuple(stem + f"{r}_proj.weight" for r in ("q", "k"))
    gain_keys = tuple(stem + f"{r}_norm.weight" for r in ("q", "k"))
    heads = plan["heads"]
    projections_bf16 = [tuple(by_plane(m.tensor(k).to(device), heads) for k in projections) for m in models]
    gains = [pairing.paired_gains(*(m.tensor(k).to(device) for k in gain_keys), heads).split(2, dim=-1)
             for m in models]
    scales = [tuple(projection_rms(plane) for plane in side) for side in projections_bf16]
    vectors = [tuple(effective(*triple) for triple in zip(raw, g, weight, strict=True))
               for raw, g, weight in zip(projections_bf16, gains, scales, strict=True)]
    raw, initial, rms = projections_bf16[0], gains[0], scales[0]
    baseline, *teachers = vectors
    edited = [part.clone() for part in raw]
    new_gain = [part.clone() for part in initial]
    prev_loss = kernel_loss(baseline, teachers)
    candidate_count, chosen_count = 0, 0
    for start in range(0, len(raw[0]), CHUNK):
        ix = slice(start, start + CHUNK)
        current = tuple(x[ix] for x in baseline)
        refs = [tuple(x[ix] for x in expert) for expert in teachers]
        best, _ = factor.rank_one_average(*refs, current)
        moved = tuple(factor.rounded_with_row_norm(x, a[ix], g[ix], s)
                      for x, a, g, s in zip(best, raw, initial, rms, strict=True))
        candidate_count += len(moved[0][0])
        new = tuple(effective(a, g, s) for (a, g, _), s in zip(moved, rms, strict=True))
        keep = kernel_loss(new, refs) < prev_loss[ix]
        for (a, g, valid), b, h in zip(moved, raw, initial, strict=True):
            allow = plan["relative_row_or_gain_limit"]
            gain_step = (g.double() - h[ix].double()).abs() / h[ix].double().abs().clamp_min(1e-24)
            step = factor.physical_row_change(a, b[ix])
            keep = keep & valid & (step <= allow).all(-1) & (gain_step <= allow).all(-1)
        chosen_count += int(keep.sum())
        for part, ((a, g, _), b, h) in enumerate(zip(moved, raw, initial, strict=True)):
            edited[part][ix] = torch.where(keep[:, None, None], a, b[ix])
            new_gain[part][ix] = torch.where(keep[:, None], g, h[ix])
    final_scales = tuple(projection_rms(a) for a in edited)
    change_rms = tuple(float((y / x - 1).abs()) for x, y in zip(rms, final_scales, strict=True))
    full = tuple(effective(*triple) for triple in zip(edited, new_gain, final_scales, strict=True))
    new_loss = float(kernel_loss(full, teachers).sum())
    old_loss = float(prev_loss.sum())
    keep_layer = max(change_rms) <= plan["relative_global_projection_scale_limit"] and new_loss < old_loss
    disk_updates = {}
    if keep_layer:
        disk_updates.update(zip(projections, (by_weight(a, heads).contiguous().cpu() for a in edited), strict=True))
        disk_updates.update(zip(gain_keys, (part.reshape(heads, -1, 2).transpose(1, 2).reshape(-1).cpu()
                                            for part in new_gain), strict=True))
    stats = {
        "layer": index, "planes": candidate_count, "eligible_proposed_planes": chosen_count,
        "written": keep_layer, "changed_planes": chosen_count if keep_layer else 0,
        "baseline_proxy_error": old_loss, "new_proxy_error": new_loss if keep_layer else old_loss,
        "relative_qk_rms_drift": change_rms,
    }
    return disk_updates, stats


@torch.inference_mode()
def construct(plan, device):
    if CALC.exists():
        verify(LOCK, READ(CALC)["protocol_sha256"])
        return
    updates, records = {}, []
    with ExitStack() as stack:
        models = [evaluation.writer.source.reference.Checkpoint(stack, plan["models"][r])
                  for r in ("half", "code", "math31")]
        for i in range(plan["layers"]):
            group, meta = proposal(plan, models, i, device)
            records.append(meta)
            updates.update(group)
            print(i, meta["changed_planes"], meta["baseline_proxy_error"], meta["new_proxy_error"],
                  meta["relative_qk_rms_drift"], flush=True)
        before = sum(r["baseline_proxy_error"] for r in records)
        after = sum(r["new_proxy_error"] for r in records)
        movement = 1 - after / before
        params = None
        if movement >= plan["minimal_whole_proxy_improvement"]:
            with patch.object(evaluation.writer, "WORK", WORK):
                root = Path(plan["models"]["half"]["path"])
                params = evaluation.writer.write_model(models[0], updates, root, NAME, plan["parameters"])
    write_json(CALC, {
        "protocol_sha256": sha(LOCK), "models": {NAME: params} if params else {},
        "layers": records, "proxy_error": {"half": before, NAME: after},
        "relative_proxy_reduction": movement, "exported": params is not None,
        "median_max_relative_rms_change": median(max(x["relative_qk_rms_drift"]) for x in records),
    })


def run(plan, device):
    model = READ(CALC)
    verify(LOCK, model["protocol_sha256"])
    if not model["exported"]:
        print("The frozen all-layer BF16 objective did not qualify for export", flush=True)
        return
    with patch.multiple(evaluation, LOCK=LOCK, REPORT=REPORT, WORK=WORK, CALCULATION=CALC):
        evaluation.generate(plan, NAME, device)


def summarize(plan):
    base_roles = ("half", "joint", "shuffle", "code", "math31")
    raw = {}
    for role in (*base_roles, NAME):
        for d in ("math", "code"):
            receipt = (REPORT / f"{role}_{d}_completion.json" if role == NAME
                       else evaluation.receipt_path(role, d))
            p = READ(receipt)
            verify(LOCK if role == NAME else evaluation.LOCK, p["protocol_sha256"])
            verify(Path(p["raw_path"]), p["raw_sha256"])
            raw[role, d] = {r["id"]: r for r in READ(p["raw_path"])["rows"]}
    rng = np.random.default_rng(plan["seed"])
    details, points, resampled = {}, {}, {}
    for d, questions in READ(evaluation.panel.CASES).items():
        ids = [q["id"] for q in questions]
        picks = rng.integers(len(ids), size=(plan["draws"], len(ids)))
        details[d] = {}
        for role in (*base_roles, NAME):
            rows = raw[role, d]
            if set(rows) != set(ids):
                raise ValueError("The Q/K reconstruction evaluation must share its items with all controls")
            s = np.array([rows[k]["strict"] for k in ids], dtype=int)
            details[d][role] = {"strict": int(s.sum()), "raw": sum(r["correct"] for r in rows.values()), "n": len(ids)}
            points[role] = points.get(role, 0.) + s.mean() / 2
            resampled[role] = resampled.get(role, 0.) + s[picks].mean(1) / 2
    points["best_teacher"] = max(points[r] for r in ("code", "math31"))
    resampled["best_teacher"] = np.maximum(resampled["code"], resampled["math31"])
    result = {name: {"point_pp": float((points[NAME] - points[name]) * 100),
                     "ci95_pp": (np.quantile(resampled[NAME] - resampled[name], [.025, .975]) * 100).tolist()}
              for name in ("half", "joint", "shuffle", "best_teacher")}
    write_json(REPORT / "results.json", {"protocol_sha256": sha(LOCK), "domains": details,
                                        "macro": points, "rank_one_minus_controls": result})
    print(details, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "run", "stats"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    if args.action == "stats":
        summarize(plan)
    elif args.action != "freeze":
        with (WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            dev = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(dev)
            if args.action == "construct":
                construct(plan, dev)
            else:
                run(plan, dev)
