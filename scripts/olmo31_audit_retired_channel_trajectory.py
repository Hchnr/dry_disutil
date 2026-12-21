"""Replay the complete original decision path through the four fixed retirement arms."""

import argparse
import fcntl
from pathlib import Path

import torch

from scripts import olmo31_audit_retired_channel_fork as fork

fold, reach, recording = fork.fold, fork.reach, fork.recording
io, trial, native = fork.io, fork.trial, fork.native
REPORT = fork.REPORT
WORK = fork.WORK
LOCK = REPORT / "trajectory_protocol.json"


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    report = REPORT / "bf16_subsets.json"
    measured = trial.read(report)
    io.verify(fork.LOCK, measured["protocol_sha256"])
    restoration, = measured["minimum_restoration"]
    plan = fork.freeze()
    protected, = set(plan["channels"]) - set(restoration["removed"])
    pins = (Path(__file__), fork.LOCK, report, Path(fold.__file__), Path(recording.__file__))
    result = {"pins": {str(p): io.sha(p) for p in pins}, "channel": protected, "removed": plan["channels"],
              "case": plan["case"], "rule": "Use the complete original greedy path strictly through the original "
              "EOS via forced original emitted IDs with an unchanged native B8 cache and kernels. "
              "Log the naturally preferred action before forcing the next original ID. Compare full anchor, "
              "all removed, only the localized channel removed, and all other six removed. Require the "
              "unmodified arm to predict every original token and the first fork to match physical replay."}
    io.write_json(LOCK, result)
    return result


@torch.inference_mode()
def run(plan, device):
    original = fork.freeze()
    experiment = fold.freeze()
    model, tok = native.load_model(experiment["anchor"], device)
    archive = reach.read_pinned(Path(original["anchor_archive"]), fold.LOCK)["math"]
    queue = experiment["author_check"]["math"]
    key = plan["case"]
    ordinary = archive[key]["tokens"]
    expected = ordinary + [archive[key]["actual_stop"]]
    watches = {key: dict(enumerate(expected))}
    matrix = model.get_parameter(fold.MATRICES[-1]).detach()
    saved = matrix.clone()
    restore = plan["channel"]
    other = [c for c in plan["removed"] if c != restore]
    finished = {}
    for arm, cols in (("anchor", []), ("remove_all", plan["removed"]), ("remove_one", [restore]), ("remove_other_six", other)):
        matrix.copy_(saved)
        if cols:
            matrix.index_fill_(1, torch.tensor(cols, device=device), 0)
        rows, choices = reach.trace(model, tok, experiment, "math", queue, watches=watches, forced={key: ordinary})
        frames = choices[key]
        if set(frames) != set(range(len(expected))):
            raise ValueError(f"Incomplete native preference trajectory for {arm}")
        changes = []
        for index, target in enumerate(expected):
            state = frames[index]
            winner = state["ids"][0]
            if winner != target:
                changes.append({"position_one_based": index + 1, "original": target, "native_winner": winner,
                                "margin": state["proposal_score"] - state["scores"][0]})
        if arm == "anchor" and (changes or not reach.equal_path(rows[key], archive[key])):
            raise ValueError("Forced baseline differs from the natural original")
        if arm == "remove_all" and (not changes or changes[0]["position_one_based"] != original["index"] + 1
                                    or changes[0]["native_winner"] != original["other"]):
            raise ValueError("The first fork differs from the native subset sweep")
        finished[arm] = {"mismatch_count": len(changes), "mismatches": changes,
                         "first_fork_top8": frames[original["index"]]}
        io.write_json(REPORT / f"trajectory_{arm}.json", {"protocol_sha256": io.sha(LOCK), **finished[arm]})
        print(arm, len(expected), len(changes), changes[:4], flush=True)
    io.write_json(REPORT / "trajectory.json", {"protocol_sha256": io.sha(LOCK),
                  "positions_including_eos": len(expected), "arms": finished})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    print("frozen trajectory replay", io.sha(LOCK), flush=True)
    with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        run(plan, device)
