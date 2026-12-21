"""Keep a rare native response while moving an existing teacher feature."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch
from torch.nn import functional as F

from scripts import olmo31_audit_retired_channel_fork as audit
from scripts import olmo31_compensate_folded_channels as bridge

fold, reach, authors, recording = bridge.fold, bridge.reach, bridge.authors, bridge.recording
io, trial, native = bridge.io, bridge.trial, bridge.native
REPORT = fold.REPORT.parent / "rare_response_channel_relocation"
WORK = fold.WORK.parent / "olmo31_rare_response_channel_relocation"
LOCK = REPORT / "protocol.json"
POOL = 64


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    old = bridge.freeze()
    sweep = audit.REPORT / "bf16_subsets.json"
    data = trial.read(sweep)
    io.verify(audit.LOCK, data["protocol_sha256"])
    restored = data["minimum_restoration"]
    if not data["endpoint_native_parity"] or len(restored) != 1:
        raise ValueError("The smallest restoration is not unique")
    keep, = set(old["channels"]) - set(restored[0]["removed"])
    pins = (Path(__file__), Path(audit.__file__), bridge.LOCK, audit.LOCK, sweep, Path(old["source_receipt"]))
    plan = old | {"pins": {str(p): io.sha(p) for p in pins}, "protected_channel": keep, "pool": POOL,
                  "rule": "Keep the channel required at the known failure. Among the 64 lowest guard-RMS "
                  "times column-norm channels outside the seven old slots, order by maximum absolute "
                  "activation times column norm over the ten guards and twelve archived teacher prefixes. "
                  "Use the first that preserves the known fork winner and margin of the six-removal arm. "
                  "Keep the source gate/up directions and solve the down columns to reproduce previous source "
                  "effects. Compare with removal of the same seven slots and score the known case separately."}
    io.write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def choose_slot(model, tok, plan, states, teacher, fork):
    matrix = model.get_parameter(fold.MATRICES[-1]).detach()
    guard = states[:, -matrix.shape[-1]:].float()
    norms = matrix.float().norm(dim=0)
    rms = guard.square().mean(dim=0).sqrt()
    guard_peak = guard.abs().amax(dim=0)
    fit_peaks = [x.abs().amax(dim=0).float() for key, rows in teacher.items() if key.startswith("fit_") for x in rows]
    peak = torch.stack([guard_peak, *fit_peaks]).amax(dim=0)
    current = torch.tensor(plan["channels"], device=matrix.device)
    old = plan["protected_channel"]
    order = (rms * norms).argsort(stable=True)
    pool = order[~torch.isin(order, current)][:POOL]
    pool = pool[(peak * norms)[pool].argsort(stable=True)]
    frame = audit.common_state(model, plan, fork)
    local = audit.DownReplay(model, frame)
    working = matrix.clone()
    working.index_fill_(1, current[current != old], 0)
    baseline = audit.result(local.outputs(working)[1], fork, tok)
    if baseline["winner"] != fork["chosen"]:
        raise ValueError("The causal restoration did not reproduce")

    def stats(k):
        return {"channel": k, "guard_rms": float(rms[k]), "guard_max": float(guard_peak[k]),
                "fit_max": float(peak[k]), "down_norm": float(norms[k]), "fork_activation": float(frame["activation"][k])}

    diag = {"restored": stats(old), "tested": []}
    for new in pool.tolist():
        working[:, new] = 0
        metric = audit.result(local.outputs(working)[1], fork, tok)
        working[:, new] = matrix[:, new]
        diag["tested"].append(stats(new) | metric)
        if metric["winner"] == fork["chosen"] and metric["anchor_margin"] >= baseline["anchor_margin"]:
            return torch.where(current == old, new, current), frame, diag | {"new_slot": new}
    return None, frame, diag | {"new_slot": None}


def activation(inputs, gate, up):
    return F.silu(F.linear(inputs, gate)) * F.linear(inputs, up)


@torch.inference_mode()
def transplant(model, plan, chosen, frames, fork_frame, tok):
    weights = [model.get_parameter(k).detach() for k in fold.MATRICES]
    old = torch.tensor(plan["channels"], device=chosen.device)
    receipt = trial.read(Path(plan["source_receipt"]))["model"]
    shard = Path(receipt["path"]) / "model.safetensors"
    io.verify(shard, receipt["shards"][shard.name])
    with safe_open(shard, device="cpu", framework="pt") as file:
        gate, up = (file.get_tensor(k).index_select(0, old.cpu()).to(chosen.device) for k in fold.MATRICES[:2])
        old_down = file.get_tensor(fold.MATRICES[-1]).index_select(1, old.cpu()).to(chosen.device)
    rows = [frames[r["id"]] for r in plan["positives"]]
    hidden = torch.stack([r["residual"] for r in rows])
    states = activation(hidden, gate, up).double()
    original = torch.stack([r["activation"] for r in rows]).double()
    desired = states @ old_down.double().T - original[:, old] @ weights[2][:, old].double().T
    desired += original[:, chosen] @ weights[2][:, chosen].double().T
    down = torch.linalg.solve(states, desired).T.bfloat16().contiguous()
    candidate = (gate, up, down)
    physical = [w.clone().index_copy_(axis, chosen, v) for axis, w, v in zip((0, 0, 1), weights, candidate, strict=True)]
    exact = audit.DownReplay(model, fork_frame)
    x = fork_frame["residual"].view(1, 1, -1).expand(native.BATCH, 1, -1).contiguous()
    if not torch.equal(activation(x, *weights[:2])[0, 0], fork_frame["activation"]):
        raise ValueError("The full-width gate/up replay differs from the original")
    exact.inputs = activation(x, *physical[:2])
    return candidate, {"source_residual_error_l2": (states @ down.double().T - desired).norm(dim=1).tolist(),
                       "known_fork_with_teacher_weights": audit.result(exact.outputs(physical[-1])[1], audit.freeze(), tok)}


def evaluate(model, tok, plan, guard, archive, fork):
    wanted = [r | {"chosen": r["alternative"], "rival": r["winner"]} for r in plan["positives"]]
    margins = {}
    for domain, rows in plan["discovery"].items():
        margins.update(recording.native_actions(model, plan, domain, rows, wanted))
    fitted = authors.free_run(model, tok, plan, "discovery")
    guarded = authors.free_run(model, tok, plan, "guard")
    evaluated = authors.free_run(model, tok, plan, "author_check")
    seen = evaluated["math"][fork["case"]]
    rest = {d: {k: r for k, r in q.items() if k != fork["case"]} for d, q in evaluated.items()}
    gains, losses = fold.changes(archive, rest)
    note = {"protocol_sha256": io.sha(LOCK), "held_gains": gains, "held_losses": losses,
            "held_scores": {d: sum(r["pass"] for r in q.values()) for d, q in rest.items()},
            "known_regression": reach.summarize_trajectory(seen),
            "known_original_path": reach.equal_path(seen, archive["math"][fork["case"]]),
            "source_recoveries": {d: [k for k, r in q.items() if r["pass"] and r["finish"] == "eos"
                                   and k in margins and margins[k]["same_expected_action"] and margins[k]["margin"] > 0]
                                  for d, q in fitted.items()},
            "exact_guards": {d: sum(reach.equal_path(r, guard[d][k]) for k, r in q.items()) for d, q in guarded.items()},
            "guard_losses": {d: [k for k, r in q.items() if guard[d][k]["pass"] and not r["pass"]]
                             for d, q in guarded.items()}, "source_margins": margins}
    return note, {"source": fitted, "guard": guarded, "author": evaluated}


@torch.inference_mode()
def run(plan, device):
    model, tok = native.load_model(plan["anchor"], device)
    guard, states, sources = fold.collect(model, tok, plan)
    teacher, cost = bridge.teacher_history(model, plan)
    fork = audit.freeze()
    columns, frame, diag = choose_slot(model, tok, plan, states, teacher, fork)
    del states, teacher
    if columns is None:
        io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **diag})
        raise SystemExit("No admissible slot in the fixed pool")
    candidate, source_fit = transplant(model, plan, columns, sources, frame, tok)
    material = [model.get_parameter(k) for k in fold.MATRICES]
    original_gate, original_up = [w.detach().index_select(0, columns) for w in material[:2]]
    stripped = (original_gate, original_up, torch.zeros_like(candidate[-1]))
    fit = {"protocol_sha256": io.sha(LOCK), "channels": columns.tolist(), "calibration_cost": cost, **diag, **source_fit}
    io.write_json(REPORT / "fit.json", fit)
    print("frozen relocation choice", fit, flush=True)
    archive = reach.read_pinned(Path(fork["anchor_archive"]), fold.LOCK)
    seen = {}
    for arm, tensors in (("relocated", candidate), ("removal_control", stripped)):
        for axis, weight, values in zip((0, 0, 1), material, tensors, strict=True):
            weight.index_copy_(axis, columns, values)
        with patch.multiple(trial, WORK=WORK, REPORT=REPORT, LOCK=LOCK):
            names = fold.MATRICES if arm == "relocated" else fold.MATRICES[-1:]
            trial.physical_copy(arm, plan["anchor"], {k: model.get_parameter(k).detach().cpu() for k in names}, fit)
        note, trace = evaluate(model, tok, plan, guard, archive, fork)
        raw = WORK / f"{arm}_raw.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), **trace})
        note["raw_sha256"] = io.sha(raw)
        io.write_json(REPORT / f"{arm}_author.json", note)
        print(arm, note, flush=True)
        seen[arm] = note
    tested, control = seen["relocated"], seen["removal_control"]
    novel = {d: sorted(set(q) - set(control["held_gains"][d])) for d, q in tested["held_gains"].items()}
    passed = (all(novel.values()) and not any(tested["held_losses"].values()) and not any(tested["guard_losses"].values())
              and all(tested["source_recoveries"].values()) and tested["known_regression"]["pass"])
    io.write_json(REPORT / "admission.json", {"protocol_sha256": io.sha(LOCK), "distinct_gains": novel,
                  "passes_author_gate": passed, "independent_opened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    plan = freeze()
    print("frozen native channel relocation", io.sha(LOCK), flush=True)
    with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        run(plan, device)
