"""Measure the physical dose needed to refit two archived forks on restricted coordinates."""

from pathlib import Path

import numpy as np
import torch

from scripts import olmo3_batch_ulp_fit as discrete
from scripts import olmo3_sparse_comparison_repair as sparse
from scripts.ifeval_run import sha, write_json


existing, prior, native, rounded = sparse.existing, sparse.prior, sparse.native, sparse.rounded
REPORT = sparse.REPORT / "focused_refit"
LOCK, OUTCOME = REPORT / "protocol.json", REPORT / "outcome.json"


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = {"pins": {str(p): sha(p) for p in (Path(__file__), existing.FREE, existing.FIT, existing.MODEL,
                                             existing.REQUIREMENTS, existing.first.MODEL, Path(discrete.__file__))},
            "gpu": 1, "budgets": [16, 41, 82, 205, 410], "dose_multiple": 1.25,
            "scope": "At the same two archived native fork states, analytically refit in a fixed coordinate "
                     "support, check real BF16 projection, and report the dose. This is a focused mechanism "
                     "diagnostic only; it does not publish a weight file or infer other archive behavior."}
    write_json(LOCK, plan)
    return plan


def min_norm(states, bounds):
    gram = states @ states.T
    solutions = []
    for i in range(len(bounds)):
        if gram[i, i] > 0:
            solutions.append(states[i] * (bounds[i] / gram[i, i]))
    mult, *_ = np.linalg.lstsq(gram, bounds, rcond=None)
    if np.all(mult >= -1e-10):
        solutions.append(mult @ states)
    eligible = [delta for delta in solutions if np.all(states @ delta >= bounds - 1e-8)]
    return min(eligible, key=np.linalg.norm) if eligible else None


def capture(device, net, row):
    b4, b1, _, _ = existing.layouts()
    steps, features = [], []
    forks = ((b4["calibration"][-1], existing.CASE), (b1[-1], f"{existing.CASE}::B1"))
    for group, key in forks:
        clipped = []
        for original in group["rows"]:
            target = original["target"]
            if len(target) > 47:
                target = [*target[:47], target[-1]]
            clipped.append(original | {"target": target})
        plan = b4 | {"calibration": [group | {"rows": clipped}]}
        captured, frames, _, _ = native.capture(net, plan, torch.tensor([row], device=device), allow_conflicts=True)
        frame, = [f for f in frames if f.key == key and f.offset == 46]
        if frame.desired != row:
            raise ValueError("The focal archive no longer wants the registered edited row")
        requirement, = [r for r in prior.pinned(existing.REQUIREMENTS)["positions"]
                        if r["id"] == key and r["offset"] == 46]
        head = captured[46]
        lane, = [i for i, r in enumerate(clipped) if r["id"] == key]
        if not torch.equal(net.lm_head(head.hidden), head.loaded_logits):
            raise ValueError("The cropped physical replay failed exact head A/A")
        steps.append((head.hidden, lane))
        features.append((frame, requirement["floor"]))
    return steps, features


@torch.inference_mode()
def run(plan):
    if OUTCOME.exists():
        return prior.pinned(OUTCOME)
    incumbent, teacher = [prior.READ(file) for file in (existing.first.MODEL, existing.MODEL)]
    row, = prior.pinned(existing.REQUIREMENTS)["editable"]
    old, full = [prior.head_rows(spec, [row])[0].double().numpy() for spec in (incumbent, teacher)]
    registered = full - old
    dose = np.linalg.norm(registered)
    grid = rounded.bf16_grid()
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, _ = prior.model({"models": {existing.first.ROLE: incumbent}}, existing.first.ROLE, device)
        cached, forks = capture(device, net, row)
        states = np.stack([f.hidden.double().numpy() for f, _ in forks])
        needed = np.array([rounded.threshold(grid, rounded.target_min(grid, f.immutable_score, floor,
                           f.desired > f.immutable_token), 1, .0005) for f, floor in forks])
        bounds = needed - states @ old
        radius = plan["dose_multiple"] * dose
        scores = {"update": np.abs(registered), "response": np.min(states * registered / bounds[:, None], axis=0)}
        observations = {}
        for rule, importance in scores.items():
            order = np.argsort(-importance, kind="stable")
            series = []
            for count in plan["budgets"]:
                ids = order[:count]
                local = states[:, ids]
                delta = min_norm(local, bounds)
                if delta is None:
                    series.append({"count": count, "feasible": False})
                    continue
                relative = float(np.linalg.norm(delta) / dose)
                detail = {"count": count, "continuous_l2_over_full": relative}
                if relative <= plan["dose_multiple"]:
                    snapped, repair = discrete.repair_snap(grid, old[None, ids], (old[ids] + delta)[None],
                                                           local, {(i, 0, 1): b for i, b in enumerate(bounds)},
                                                           np.asarray([radius]), 512)
                    full_row = torch.from_numpy(old.astype(np.float32)).bfloat16()
                    full_row[ids] = snapped[0]
                    net.lm_head.weight[row].copy_(full_row.to(device))
                    outcomes = []
                    for (state, lane), (f, floor) in zip(cached, forks, strict=True):
                        scores_now = net.lm_head(state)[lane, -1].float()
                        chosen = float(scores_now[row])
                        top = int(scores_now.argmax())
                        scores_now[row] = -torch.inf
                        margin = chosen - float(scores_now.max())
                        outcomes.append({"native_margin": margin, "native_wins": top == row, "required_floor": floor})
                    detail.update(focal=outcomes, snap=repair,
                                  actual_l2_over_full=float(np.linalg.norm(full_row.double().numpy() - old) / dose),
                                  actual_coordinates=int(np.count_nonzero(full_row.double().numpy() - old)))
                series.append(detail)
            observations[rule] = series
            print(rule, [{k: r[k] for k in ("count", "continuous_l2_over_full", "focal") if k in r}
                         for r in series], flush=True)
    result = {"pins": {str(LOCK): sha(LOCK)}, "full_update_l2": float(dose), "focal_only": observations}
    write_json(OUTCOME, result)
    return result


if __name__ == "__main__":
    run(freeze())
