"""Allow bounded cross-layer value-rank exchanges at the same 32B budget."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_adjoint_budget as local
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

base, ranks, release = local.base, local.ranks, local.release
REPORT = base.REPORT / "adjoint_global_rank_budget_120"
OUT = base.OUT / "adjoint_global_rank_budget_120"
ROLE = "bounded_cross_layer_adjoint"
BLOCK = local.STEP
LAYER_BLOCKS = 2


def choices(widths, measurements):
    variants = torch.tensor(ranks.OPTIONS)
    feasible = (variants[None] - torch.tensor(widths)[:, None]).abs() <= BLOCK
    observations = torch.stack(measurements)[:, 0]
    cost = observations.mean(0) + 0.5 * observations.amax(0)
    table = cost.masked_fill(~feasible, torch.inf).numpy()
    old = (len(widths) * base.HEAD_DIM - sum(widths)) // BLOCK
    minimum = int(feasible.int().argmax(1).sum())
    maximum = int((len(variants) - 1 - feasible.flip(1).int().argmax(1)).sum())
    selected = {}
    for offset in range(-LAYER_BLOCKS, LAYER_BLOCKS + 1):
        if minimum <= old + offset <= maximum:
            vector, loss = ranks.allocate(table, old + offset)
            selected[offset] = (loss, vector)
    return selected, sum(float(cost[i, ranks.OPTIONS.index(w)]) for i, w in enumerate(widths))


def budgeted(control, docs):
    curves = {i: choices(widths, [doc[i] for doc in docs]) for i, widths in control.items()}
    states = {0: (0.0, [])}
    for i, (options, _) in curves.items():
        updated = {}
        for earlier, (loss, widths) in states.items():
            for delta, (cost, selected) in options.items():
                balance = earlier + delta
                combined = loss + cost
                if balance not in updated or combined < updated[balance][0]:
                    updated[balance] = combined, [*widths, (i, selected)]
        states = updated
    loss, placement = states[0]
    widths = dict(placement)
    changes = {i: sum(widths[i]) - sum(old) for i, old in control.items()}
    if sum(changes.values()) or any(abs(change) > LAYER_BLOCKS * BLOCK for change in changes.values()):
        raise ValueError("The cross-layer optimum breached its exact parametric budget or layer radius")
    count = sum(a != b for i, row in widths.items() for a, b in zip(row, control[i], strict=True))
    return widths, {"fit_control_proxy": sum(base_score for _, base_score in curves.values()),
                    "fit_candidate_proxy": loss, "groups_moved": count, "width_change_by_layer": changes}


def freeze(devices):
    original = local.REPORT / "protocol.json"
    fit = local.REPORT / "construction.json"
    parent = base.REPORT / "protocol.json"
    earlier = release.read(original)
    plan = {"devices": list(map(str, devices)), "split": earlier["split"], "role": ROLE,
            "reference_hashes": {str(path): base.sha256(path) for path in
                                 (original, fit, parent, Path(__file__), Path(local.__file__))},
            "control_widths": earlier["control_widths"], "control_scores": earlier["control_scores"],
            "parameters": earlier["parameters"], "maximum_axis_change_per_group": BLOCK,
            "maximum_axis_change_per_layer": BLOCK * LAYER_BLOCKS,
            "rules": "Repeat the exact same attended basis and NLL adjoint collection on the original "
                     "2048 anchors. Use only the unsigned functional RMS plus its original document "
                     "robustness term. Allow two donated or restored blocks per layer, preserve one "
                     "block per-group movement and the global physical count. Select once by exact DP "
                     "and compare to the same reference teacher and physical control. Evaluation cannot "
                     "change the allocation. Open independent language holdouts only if both original "
                     "+2% development upper bounds pass."}
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("Bounded cross-layer experiment protocol changed")
    if not lock.exists():
        base.save(lock, plan)
    return release.read(parent), plan


def run(devices):
    parent, plan = freeze(devices)
    control = {int(i): widths for i, widths in plan["control_widths"].items()}
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"]).requires_grad_(False)
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    with torch.no_grad(), local.olmo_layer_rope(model):
        start = monotonic()
        bases = local.fit_basis(model, parent, devices[0])
        observations = local.measure(model, parent, bases, devices[0])
        scores = REPORT / "calibration_costs.safetensors"
        save_file({str(i): torch.stack([document[i] for document in observations]) for i in control}, scores)
        widths, diagnostics = budgeted(control, observations)
        with patch.object(local, "OUT", OUT):
            receipt = local.export(model, plan, bases, widths, ROLE)
        base.save(REPORT / "construction.json", {"artifact": receipt, "diagnostics": diagnostics,
                                                "calibration_costs_sha256": base.sha256(scores),
                                                "seconds": monotonic() - start})
        with torch.inference_mode(), ranks.installed(model, receipt), patch.object(base, "REPORT", REPORT):
            dev = base.evaluate(model, tokenizer, parent, ROLE, "development")
            released = all(row["passes_2pct"] for row in dev.values())
            hold = base.evaluate(model, tokenizer, parent, ROLE, "holdout") if released else None
        ratios = {name: local.compare(Path(plan["control_scores"][name]), REPORT / ROLE / "development" / f"{name}.jsonl")
                  for name in dev}
        base.save(REPORT / "result.json", {"protocol_sha256": base.sha256(REPORT / "protocol.json"), "development": dev,
                                          "holdout": hold, "versus_same_parameters": ratios,
                                          "passes_language_gate": hold is not None and all(x["passes_2pct"] for x in hold.values())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Select two distinct devices")
    torch.set_num_threads(6)
    with ExitStack() as leases:
        for i in sorted(args.devices):
            lock = leases.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
