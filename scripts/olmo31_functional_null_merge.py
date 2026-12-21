"""Prespecified two-function source arm under full native success preservation."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo31_reachable_fork_merge as held
from scripts import olmo31_full_outcome_transfer as original
from scripts import olmo31_full_path_null_merge as base
from scripts import olmo31_reachable_fork_merge as trial

io, evidence = trial.io, trial.trial
REPORT = base.REPORT.parent / "functional_null_merge"
WORK = base.WORK.parent / "olmo31_functional_null_merge"
LOCK = REPORT / "protocol.json"
NONFUNCTIONAL = "math-train-algebra-0275"


def freeze():
    if LOCK.exists():
        plan = evidence.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    previous = base.freeze()
    older = original.freeze()
    old_raw = original.WORK / "construction_fixed_masked.json"
    old_row = trial.read_pinned(old_raw, original.LOCK)["math"][NONFUNCTIONAL]
    ref = next(q for q in older["construction"]["math"] if q["id"] == NONFUNCTIONAL)
    formal = next(
        q for q in evidence.read(original.REPORT / "preflight.json")["excluded"] if q["id"] == NONFUNCTIONAL
    )
    if (
        ref["gold"] != "3" or old_row["actual_stop"] not in previous["stops"] or old_row["pass"]
        or not old_row["text"].endswith("The final answer is 3 km/hr.") or formal["anchor_pass"]
    ):
        raise ValueError("Independent earlier format-only classification failed audit")
    keys = {q["id"] for q in previous["verified"]} - {NONFUNCTIONAL}
    src = [q for q in previous["verified"] if q["id"] in keys]
    if len(src) != 2 or set(q["domain"] for q in src) != set(trial.ROLES):
        raise ValueError("Require one true unfinished math outcome and one true program execution failure")
    scout = evidence.read(trial.REPORT / "scout.json")["proposals"]
    if any(not scout[q["id"]]["teacher_action"]["pass"] for q in src):
        raise ValueError("Functional source must already have verified same-cache single-action autonomy")
    math = next(scout[q["id"]] for q in src if q["domain"] == "math")
    code = next(scout[q["id"]] for q in src if q["domain"] == "code")
    if math["own_action"]["finish"] != "length" or code["own_action"]["answer_or_execution"] != "wrong":
        raise ValueError("Selected authors are outside verified completion/execution scope")
    levels = torch.tensor([scout[q["id"]]["native_top"]["scores"][0] for q in src], dtype=torch.bfloat16)
    spacings = torch.nextafter(levels, torch.full_like(levels, torch.inf)).float() - levels.float()
    margin = 4 * float(spacings.max())
    selected = {
        "receivers": src, "original_winner_bf16_values": levels.float().tolist(),
        "native_winner_spacings": spacings.tolist(), "target_native_margin": margin,
        "excluded": {
            "id": NONFUNCTIONAL, "reference_rational": ref["gold"], "actual_stop": old_row["actual_stop"],
            "reported_final": old_row["text"].splitlines()[-1], "reason": "strict parser only",
        },
    }
    paths = (
        Path(__file__), Path(base.__file__), Path(held.__file__), base.LOCK, original.LOCK, old_raw,
        original.REPORT / "preflight.json", original.REPORT / "README.md", trial.REPORT / "scout.json", held.LOCK,
    )
    independent = evidence.read(held.LOCK)
    for path, digest in independent["pins"].items():
        io.verify(path, digest)
    if list(trial.WORK.glob("independent_*.json")):
        raise ValueError("The previously frozen independent panel was already opened")
    plan = previous | {
        "pins": {str(p): io.sha(p) for p in paths}, "verified": src, "selection": selected,
        "global_relative_frobenius_cap": base.LIMIT,
        "target": (
            "Full-vocabulary positive margin set to four BF16 bins of the larger original native competitor "
            "spacing across the two verified functional decisions. Use the same continuous and physical "
            "algorithms, one fixed global cap, unchanged 7211 guard inputs and a same-dose control."
        ),
        "admission": (
            "Both original math and code decisions must have positive native full-vocabulary margin, both "
            "must recover a strict native EOS and actual task success, and all ten original successful "
            "authors must still pass. Run exactly the already-declared untouched blind only after admission."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def fit(plan, device):
    with patch.multiple(
        base, REPORT=REPORT, WORK=WORK, LOCK=LOCK, MARGIN=plan["selection"]["target_native_margin"],
    ):
        base.run(plan, device)


def blind(plan, device, roles, summarize):
    decision = evidence.read(REPORT / "candidate_author.json")
    if not decision["qualified"]:
        raise ValueError("Frozen author gate prohibits independent generation")
    alternative = evidence.read(REPORT / "shuffled.json")
    io.verify(LOCK, alternative["protocol_sha256"])
    panel = evidence.read(held.LOCK)
    with patch.multiple(trial, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        if summarize:
            held.summarize(panel)
        else:
            held.run(plan, panel, roles, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "fit", "blind", "summarize"))
    cli.add_argument("--device", default="cuda:4")
    cli.add_argument("--roles", nargs="+", default=held.ROLES, choices=held.ROLES)
    args = cli.parse_args()
    incoming = freeze()
    print("frozen functional null arm", io.sha(LOCK), incoming["selection"], flush=True)
    if args.action == "fit":
        fit(incoming, args.device)
    elif args.action in ("blind", "summarize"):
        blind(incoming, args.device, args.roles, args.action == "summarize")
