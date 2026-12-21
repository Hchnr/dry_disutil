"""Allow high-pressure decisions' native rivals to share the same-size edit."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import fit_olmo3_cross_prompt_action_transfer as main_fit
from scripts import olmo3_cross_prompt_action_transfer as panel
from scripts import olmo3_cross_prompt_api_reuse as reuse
from scripts import olmo3_execution_panel_fit as solver
from scripts.ifeval_run import sha, verify, write_json


ROOT, ROOT_WORK = panel.REPORT, panel.WORK
REPORT, WORK = ROOT/"rival_balanced", ROOT_WORK/"rival_balanced"
LOCK = REPORT/"fitting_protocol.json"


def freeze():
    if LOCK.exists():
        config = panel.READ(LOCK)
        for p,digest in config["pins"].items():
            verify(p, digest)
        return config
    previous = ROOT/"fitting.json"
    if panel.READ(previous)["published"]:
        raise ValueError("This experiment follows the rejected target-only full fit")
    verify(reuse.MERGED, panel.READ(reuse.RECEIPT)["raw_sha256"])
    pins = (Path(__file__), Path(main_fit.__file__), Path(solver.__file__), panel.LOCK, previous,
            ROOT/"fitting_protocol.json", reuse.MERGED, reuse.RECEIPT)
    config = {"pins": {str(p): sha(p) for p in pins}, "release_source": str(reuse.MERGED),
              "rival_threshold": -2.0, "max_row_change": 0.14,
              "scope": "Keep all three certified programs and every old guard. Add the original rival row "
                       "when its target originally lost by more than two logits. Use the same two costs."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, config)
    return config


@torch.inference_mode()
def fit(plan, device):
    config = freeze()
    if (REPORT/"fitting.json").exists():
        raise FileExistsError("Rival balance fit is already frozen")
    evidence = panel.READ(reuse.MERGED)["outcomes"]
    witnesses = {k:v for k,v in evidence.items() if v["winning"]}
    steps = [s for w in witnesses.values() for s in w["winning"]["competitive_steps"]]
    targets = {s["target"] for s in steps}
    rivals = {s["rival"] for s in steps if s["target_minus_rival"] < config["rival_threshold"]} - targets
    ids = torch.tensor(sorted(targets | rivals), device=device)
    model, tok = panel.open_model(plan, panel.PRIOR, device)
    settings = plan["solver"] | {"row_relative_limit": config["max_row_change"]}
    guards = {q["id"] for q in plan["old_repairs"]}
    frames = []
    for q in plan["sets"]["support"] + plan["old_repairs"]:
        key = q["id"]
        if key in witnesses or key in guards or evidence[key]["native_single"]["strict"]:
            trace = solver.capture(model, tok, plan, settings, q, witnesses.get(key), ids)
            frames.extend(trace)
            print(key, len(trace), flush=True)
    if guards - {f.key for f in frames if f.kind == "guard"} or set(witnesses) != {f.key for f in frames if f.kind == "fork"}:
        raise ValueError("A same-device witness or protected program did not replay")
    anchor = model.lm_head.weight.index_select(0, ids)
    guard_h = torch.stack([f.hidden for f in frames if f.kind == "guard"]).to(device, torch.float32)
    arms, stored = {}, {}
    for role in (panel.L2, panel.GUARDED):
        try:
            if role == panel.L2:
                stored[role], logs = solver.fit_frames(frames, anchor, ids, settings)
            else:
                stored[role], logs, _ = main_fit.fit_with_guard_cost(frames, anchor, ids, settings)
        except ValueError as error:
            arms[role] = {"failure": str(error)}
            continue
        delta = stored[role].to(device, torch.float32) - anchor.float()
        moved = guard_h @ delta.T
        arms[role] = {"passes": logs, "guard_logit_shift_rms": float(moved.square().mean().sqrt()),
                      "guard_logit_shift_peak": float(moved.abs().max()), "row_l2": delta.norm(dim=1).tolist()}
    del model, anchor
    result = {"protocol_sha256": sha(LOCK), "published": [], "certified": sorted(witnesses), "arms": arms,
              "target_rows": sorted(targets), "additional_rival_rows": sorted(rivals),
              "frame_counts": {k: sum(f.kind == k for f in frames) for k in ("fork","witness","guard")}}
    budget = panel.READ(ROOT/"fitting.json")["budget"] | {"additional_teacher_generated_tokens": 0}
    with patch.multiple(panel, REPORT=REPORT, WORK=WORK), patch.object(main_fit, "FIT_LOCK", LOCK):
        for role, rows in stored.items():
            audit = main_fit.export(plan, role, ids.cpu(), rows, budget, reuse.MERGED)
            if audit:
                arms[role]["physical_audit"] = audit
                result["published"].append(role)
    write_json(REPORT/"fitting.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("fit","register","score","compare"))
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--subset", choices=("support","holdout","old_repairs"))
    args = cli.parse_args()
    plan = panel.freeze()
    if args.operation == "fit":
        freeze()
    with patch.multiple(panel, REPORT=REPORT, WORK=WORK, OUTCOME_LOCK=REPORT/"holdout_registration.json"):
        if args.operation == "register":
            panel.register()
        elif args.operation == "compare":
            panel.compare(plan)
        else:
            with (panel.old.prior.CORE.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.set_float32_matmul_precision("highest")
                if args.operation == "fit":
                    with patch.multiple(panel, REPORT=ROOT, WORK=ROOT_WORK):
                        fit(plan, device)
                else:
                    registered = panel.register()
                    if args.subset == "holdout" and args.gpu != registered["gpu"]:
                        raise ValueError("Holdout card differs from the registration")
                    panel.evaluate(plan, args.subset, device, registered["roles"])
