"""Replay the same successful author protection trajectories under matched unchecked weights."""

import argparse
from pathlib import Path

import torch

from scripts import fit_olmo31_phase_guarded_transfer as engine

exp, io, trial = engine.exp, engine.io, engine.trial


def run(device):
    plan = exp.freeze()
    fit = engine.freeze()
    gate = trial.read(exp.REPORT / "admission.json")
    io.verify(engine.LOCK, gate["fit_protocol_sha256"])
    if not gate["qualified"]:
        raise ValueError("Matched-control audit requires original author admission")
    preflight = trial.read(exp.REPORT / "preflight.json")
    captured = trial.read(exp.WORK / "native_guard_capture.json")["rows"]
    observed = {(d, q["id"]): q for d, rows in plan["guard"].items() for q in rows}
    original = trial.read(exp.WORK / "guard_fixed_masked.json")["rows"]
    sequences = []
    for row in preflight["records"]:
        d, k = row["domain"], row["id"]
        point = observed[d, k]
        actual = captured[d][k]
        sequences.append(
            {
                "id": k,
                "domain": d,
                "seq": point["input_ids"] + actual["tokens"],
                "positions": row["positions"],
            }
        )
    model, tok = exp.prior.old.load_model(plan["physical_control"], device)
    with torch.inference_mode():
        phases = engine.actual_phase(model, sequences, device)
        output = {
            d: exp.prior.old.native(model, tok, plan, rows, d, None) for d, rows in plan["guard"].items()
        }
    losses = [
        k for d, rows in original.items() for k, x in rows.items() if x["pass"] and not output[d][k]["pass"]
    ]
    swaps = [
        {
            "id": key,
            "phase": q["phase"],
            "margin": q["actual_margin"],
            "protected_margin": protected["actual_margin"],
        }
        for key, rows in phases.items()
        for q, protected in zip(rows, gate["actual_guard_margins"][key], strict=True)
        if q["chosen"] != q["actual_top"]
    ]
    counts = {d: sum(r["pass"] for r in y.values()) for d, y in output.items()}
    z = {
        "fit_protocol_sha256": io.sha(engine.LOCK),
        "script_sha256": io.sha(Path(__file__)),
        "guarded_admission_sha256": io.sha(exp.REPORT / "admission.json"),
        "control_checkpoint_receipt": io.sha(Path(plan["physical_control_receipt"])),
        "author_counts": counts,
        "author_lost_vs_base": losses,
        "fixed_history_action_swaps": swaps,
        "min_actual_begin_margin": min(
            q["actual_margin"] for rows in phases.values() for q in rows if q["phase"] == "early"
        ),
        "min_actual_terminal_margin": min(
            q["actual_margin"] for rows in phases.values() for q in rows if q["phase"] == "eos"
        ),
        "native_rows": output,
        "phases": phases,
    }
    io.write_json(exp.WORK / "control_guard_author_raw.json", z)
    io.write_json(
        exp.REPORT / "control_guard_audit.json",
        {k: v for k, v in z.items() if k not in ("native_rows", "phases")}
        | {"raw_sha256": io.sha(exp.WORK / "control_guard_author_raw.json")},
    )
    print("unguarded author successes", counts, "lost", losses, "phase swaps", swaps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    run(args.device)
