"""Refine a sparse BF16 readout with full-vocabulary native competition checks."""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, write_json


REPORT = prior.REPORT / "full_head_native_margin"
WORK = prior.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
VERIFIED = REPORT / "reloaded_b4.json"
REQUIREMENTS = REPORT / "archived_native_requirements.json"
ROLE = "native_margin"


def freeze(gpu):
    previous = prior.freeze()
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if plan["gpu"] != gpu:
            raise ValueError("Exact BF16 replay is specific to the registered GPU")
        return plan, previous
    proxy_receipt = prior.REPORT / f"{prior.FITTED}.json"
    proxy_fit = prior.pinned(prior.REPORT / "fit.json")
    if prior.FITTED not in proxy_fit["published"]:
        raise ValueError("The approximate physical control is missing")
    sources = (Path(__file__), Path(prior.__file__), Path(prior.solver.__file__), prior.LOCK,
               prior.REPORT / "fit.json", proxy_receipt)
    plan = {"pins": {str(path): sha(path) for path in sources}, "gpu": gpu,
            "from": prior.FITTED, "output_role": ROLE, "editable": previous["edited"],
            "max_rounds": 16, "max_active_per_round": 48, "rounding_slack": 0.0625,
            "row_limit_from_guarded": previous["settings"]["row_relative_limit"],
            "selection": "All archived consolidation targets and original floors. No previously revealed fresh items. "
                         "Initialize with the physical proxy fit. Add constraints only for observed native violations.",
            "oracle": "Keep the original LM-head input storage layout and every batch lane. Use a head-only cache "
                      "only if it achieves bitwise A/A parity, else recompute the full B4 model on each active-set round. "
                      "Reopen the physical checkpoint and verify by executing the full model over every archived prefix.",
            "fresh_decoding": "The previous proxy remains an equal-size control. "
                              "Choose no parameters or candidates with fresh decoding outcomes."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan, previous


@dataclass
class HeadStep:
    hidden: torch.Tensor
    loaded_logits: torch.Tensor | None
    lanes: list[int]
    desired: torch.Tensor


class ExactReplay(prior.Replay):
    """Keep each complete head invocation, including inactive sibling lanes."""

    def __init__(self, *args):
        super().__init__(*args)
        self.steps = []

    def capture(self, module, args, result):
        super().capture(module, args, result)
        offset = self.offset
        lanes = [i for i, row in enumerate(self.rows) if row["kind"] != "filler" and offset < len(row["target"])]
        if lanes:
            if args[0].ndim != 3 or args[0].shape[1] != 1 or result.dtype != torch.bfloat16:
                raise ValueError(f"Unsupported native LM-head call {args[0].shape}, {result.dtype}")
            self.steps.append(HeadStep(args[0].detach(), result.detach(), lanes,
                                       self.schedule[lanes, offset:offset + 1]))


@torch.inference_mode()
def capture(net, previous, ids, *, allow_conflicts=False):
    groups, frames, conflicts, budget = [], [], [], []
    with patch.object(prior, "Replay", ExactReplay):
        for batch in previous["calibration"]:
            replay, width = prior.replay_batch(net, previous, batch["rows"], ids)
            targeted = {row["id"] for row in batch["rows"] if row["kind"] != "filler"}
            if replay.ended != targeted:
                raise ValueError("Replay skipped an archived true EOS position")
            if replay.immutable_conflicts and not allow_conflicts:
                raise ValueError(f"Baseline contains conflicting immutable rows {replay.immutable_conflicts}")
            groups.extend(replay.steps)
            frames.extend(replay.frames)
            conflicts.extend(replay.immutable_conflicts)
            item = {"cohort": batch["cohort"], "targets": sorted(targeted), "positions": dict(replay.seen),
                    "prompt_tokens": sum(len(row["input_ids"]) for row in batch["rows"]),
                    "schedule_tokens": sum(len(row["target"]) for row in batch["rows"]),
                    "forward_calls": replay.offset, "padded_prompt_width": width}
            budget.append(item)
            print("captured", item, flush=True)
    return groups, frames, conflicts, budget


@torch.inference_mode()
def measure(steps, head=None, *, edited=None):
    """Read target and top real rival, keeping native lowest-ID tie handling."""
    records, editable = [], []
    for step in steps:
        logits = step.loaded_logits if head is None else head(step.hidden)
        scores = logits[step.lanes, -1].float()
        if edited is not None:
            editable.append(scores.index_select(1, edited))
        raw_winner = scores.argmax(1)
        target = scores.gather(1, step.desired).squeeze(1)
        scores.scatter_(1, step.desired, -torch.inf)
        rival, rival_id = scores.max(1)
        records.append(torch.stack((target, rival, rival_id, raw_winner), 1))
    competitors = torch.cat(records).cpu().numpy()
    moved = torch.cat(editable).cpu().numpy() if edited is not None else None
    return competitors, moved


@torch.inference_mode()
def cache_agreement(steps, head):
    different = torch.stack([(head(step.hidden) != step.loaded_logits).sum() for step in steps]).cpu().tolist()
    return {"calls": len(steps), "mismatching_calls": sum(bool(n) for n in different), "mismatching_logits": sum(different),
            "examples": [{"position": i, "different": n, "input_shape": list(steps[i].hidden.shape),
                          "input_stride": list(steps[i].hidden.stride())} for i, n in enumerate(different) if n][:8]}


class Constraints:
    def __init__(self, frames, ids):
        self.frames = frames
        self.states = torch.stack([f.hidden for f in frames]).double().numpy()
        self.floors = np.array([f.floor for f in frames])
        self.fixed_labels = np.array([f.immutable_token for f in frames])
        self.desired = np.array([f.desired for f in frames])
        self.terminal = np.array([f.offset == max_offset for f, max_offset in self.last_steps()])
        self.edit_ids = {int(x): i for i, x in enumerate(ids.tolist())}

    def last_steps(self):
        offsets = {}
        for frame in self.frames:
            offsets[frame.key] = max(frame.offset, offsets.get(frame.key, 0))
        return [(frame, offsets[frame.key]) for frame in self.frames]

    def violations(self, measured):
        if len(measured) != len(self.frames):
            raise ValueError("The measured logits do not match the registered position count")
        margins = measured[:, 0] - measured[:, 1]
        return margins, (margins < self.floors - 1e-6) | (measured[:, 3] != self.desired)

    def row(self, position, token):
        if token in self.edit_ids:
            return self.edit_ids[token]
        if token != self.fixed_labels[position]:
            raise ValueError(f"The full head found a different immutable rival at position {position}")
        return len(self.edit_ids)

    def detail(self, position, measured, margins):
        frame = self.frames[position]
        target_logit, rival_logit, rival, winner = measured[position]
        return {"id": frame.key, "offset": frame.offset, "kind": frame.kind,
                "terminal": bool(self.terminal[position]), "desired": int(self.desired[position]),
                "rival": int(rival), "native_top": int(winner), "target_logit": float(target_logit),
                "rival_logit": float(rival_logit), "margin": float(margins[position]),
                "required_floor": float(self.floors[position])}


@torch.inference_mode()
def refine(net, steps, frames, ids, proxy, guarded, settings, previous):
    constraints = Constraints(frames, ids)
    head = net.lm_head
    parity = cache_agreement(steps, head)
    native_rounds = []
    cached = parity["mismatching_calls"] == 0
    print("full-vocabulary A/A", parity, "cached" if cached else "full B4 fallback", flush=True)
    for step in steps:
        step.loaded_logits = None

    def judge(edited=None):
        if cached:
            return measure(steps, head, edited=edited)
        live_steps, _, _, used = capture(net, previous, ids, allow_conflicts=True)
        native_rounds.append(sum(x["forward_calls"] for x in used))
        return measure(live_steps, edited=edited)

    value = proxy
    head.weight.index_copy_(0, ids, proxy)
    measured, moved = judge(edited=ids)
    original = np.column_stack((moved, np.array([f.immutable_score for f in frames])))
    guards = guarded.float().norm(dim=1).clamp_min(1e-12)
    active, records = {}, []
    for round_no in range(settings["max_rounds"] + 1):
        margins, bad = constraints.violations(measured)
        displacement = (value.float() - guarded.float()).norm(dim=1) / guards
        priority = sorted(np.flatnonzero(bad), key=lambda j: (frames[j].kind != "fork", margins[j] - constraints.floors[j], j))
        record = {"round": round_no, "native_violations": int(bad.sum()), "positions": len(frames),
                  "native_bad_argmax": int((measured[:, 3] != constraints.desired).sum()),
                  "row_limit_from_guarded_max": float(displacement.max()), "active": len(active),
                  "examples": [constraints.detail(j, measured, margins) for j in priority[:12]]}
        records.append(record)
        print("native constraint round", record, flush=True)
        if not priority:
            if float(displacement.max()) > settings["row_limit_from_guarded"]:
                return None, records, parity, native_rounds, "Final native solution exceeds the frozen row trust region"
            return value.cpu(), records, parity, native_rounds, None
        if round_no == settings["max_rounds"]:
            break
        delta = (value.float() - proxy.float()).double().cpu().numpy()
        width = len(ids)
        for position in priority[:settings["max_active_per_round"]]:
            target = constraints.row(position, constraints.desired[position])
            rival = constraints.row(position, int(measured[position, 2]))
            if target == rival or (target == width and rival == width):
                raise ValueError("The observed competition cannot be adjusted by the frozen editable rows")
            state = constraints.states[position]
            current = (state @ delta[target] if target < width else 0.0) - (state @ delta[rival] if rival < width else 0.0)
            floor = constraints.floors[position]
            key = (int(position), target, rival)
            original_margin = original[position, target] - original[position, rival]
            required = original_margin + current + floor - margins[position]
            active[key] = max(floor, active.get(key, 0.0), required) + settings["rounding_slack"]
        correction = prior.solver.constraint_solve(active, constraints.states, original, width).to(net.device)
        value = (proxy.float() + correction).bfloat16()
        head.weight.index_copy_(0, ids, value)
        measured, _ = judge()
    return None, records, parity, native_rounds, "Native violations persist after the frozen number of rounds"


def fit(plan, previous, device):
    if FIT.exists():
        return prior.pinned(FIT)
    since = time.monotonic()
    net, _ = prior.model(previous, prior.CHILD, device)
    ids = torch.tensor(plan["editable"], device=device)
    guarded = net.lm_head.weight.detach().index_select(0, ids)
    steps, frames, conflicts, use = capture(net, previous, ids)
    if conflicts or len(frames) != 2245:
        raise ValueError("The archived 2,245-position construction cohort changed")
    terminal = {row["id"]: len(row["target"]) - 1 for batch in previous["calibration"] for row in batch["rows"]}
    obligations = [{"id": f.key, "offset": f.offset, "desired": f.desired, "floor": f.floor,
                    "kind": f.kind, "terminal": f.offset == terminal[f.key]} for f in frames]
    write_json(REQUIREMENTS, {"pins": {str(LOCK): sha(LOCK)}, "positions": obligations})
    proxy_spec = prior.READ(prior.REPORT / f"{prior.FITTED}.json")
    proxy = prior.head_rows(proxy_spec, plan["editable"]).to(device)
    value, trace, parity, native_rounds, failure = refine(net, steps, frames, ids, proxy, guarded, plan, previous)
    del net, steps
    result = {"pins": {str(LOCK): sha(LOCK), str(REQUIREMENTS): sha(REQUIREMENTS)}, "trace": trace,
              "published": False, "head_cache_a_a": parity, "fallback_round_forward_calls": native_rounds,
              "capture": use, "calibration_prompt_tokens": sum(x["prompt_tokens"] for x in use),
              "calibration_schedule_tokens": sum(x["schedule_tokens"] for x in use),
              "elapsed_seconds_before_export": time.monotonic() - since, "new_teacher_rollouts": 0}
    if failure:
        result["fit_failure"] = failure
    else:
        if torch.equal(value, proxy.cpu()):
            raise ValueError("The incorrect proxy unexpectedly needed no native correction")
        with patch.multiple(prior, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            physical = prior.publish(previous, ROLE, value, {"construction_prompt_tokens": result["calibration_prompt_tokens"],
                                                              "construction_schedule_tokens": result["calibration_schedule_tokens"],
                                                              "model_forwards": sum(x["forward_calls"] for x in use) + sum(native_rounds),
                                                              "new_teacher_rollouts": 0})
        result["pins"][str(REPORT / f"{ROLE}.json")] = sha(REPORT / f"{ROLE}.json")
        result.update(published=True, physical_audit=physical,
                      correction_coordinates_from_proxy=int((value != proxy.cpu()).sum()))
    write_json(FIT, result)
    return result


def verify_reloaded(plan, previous, device):
    if VERIFIED.exists():
        return prior.pinned(VERIFIED)
    fitted = prior.pinned(FIT)
    if not fitted["published"]:
        raise ValueError("No native fitted checkpoint to verify")
    ids = torch.tensor(plan["editable"], device=device)
    obligations = prior.pinned(REQUIREMENTS)["positions"]
    with patch.object(prior, "REPORT", REPORT):
        net, _ = prior.model(previous, ROLE, device)
    steps, frames, conflicts, use = capture(net, previous, ids, allow_conflicts=True)
    measured, _ = measure(steps)
    if conflicts or [(f.key, f.offset, f.desired) for f in frames] != [
            (q["id"], q["offset"], q["desired"]) for q in obligations]:
        raise ValueError(f"Reloaded replay changed registered position identities: {conflicts}")
    margins = measured[:, 0] - measured[:, 1]
    failures = [q | {"target_logit": float(row[0]), "rival_logit": float(row[1]), "rival": int(row[2]),
                     "native_top": int(row[3]), "margin": float(margin)}
                for q, row, margin in zip(obligations, measured, margins, strict=True)
                if margin < q["floor"] - 1e-6 or int(row[3]) != q["desired"]]
    result = {"pins": {str(FIT): sha(FIT), str(REPORT / f"{ROLE}.json"): sha(REPORT / f"{ROLE}.json")},
              "gpu": device.index, "positions": len(obligations), "reload_b4_pass": not failures,
              "failures": failures,
              "immutable_conflicts": conflicts, "native_top_ties": int((margins == 0).sum()),
              "reload_capture": use}
    write_json(VERIFIED, result)
    print("native full-body reload", {k: result[k] for k in ("positions", "reload_b4_pass", "failures")}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "verify"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan, previous = freeze(args.gpu)
    with prior.gpu_lease(args.gpu) as device:
        if args.stage == "fit":
            fitted = fit(plan, previous, device)
            print("fit accepted", fitted["published"], flush=True)
            if not fitted["published"]:
                raise SystemExit(2)
        else:
            verify_reloaded(plan, previous, device)


if __name__ == "__main__":
    main()
