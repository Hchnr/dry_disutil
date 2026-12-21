"""One fixed uniform rank176 bisection against the zero-new-text rank frontier."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import olmo32b_rank160_capacity_match as earlier


midpoint, conditional, prior = earlier.midpoint, earlier.conditional, earlier.prior
base, shared, first, anchors = midpoint.base, midpoint.shared, midpoint.first, midpoint.anchors
REPORT = midpoint.REPORT.with_name("rank176_archived_fit")
OUT = midpoint.OUT.with_name(REPORT.name)
PARENT = midpoint.PARENT
RANK = (earlier.RANK + midpoint.RANK) // 2
TARGET = prior.PARENT_PARAMETERS - (prior.OLD_RANK - RANK) * (prior.WIDTH + prior.TAIL)
ROLE = "rank176_fit_conditional"
ROLES = (ROLE,)
QUALIFIED = {"rank192_archived_fit": midpoint.REPORT / midpoint.ROLES[1],
             **{label: path / role for label, (path, role, _) in midpoint.PEERS.items()}}
UNQUALIFIED = {r: earlier.REPORT / r for r in earlier.ROLES}


def freeze(devices):
    original = midpoint.REPORT / "protocol.json"
    predecessor = earlier.REPORT / "outcome.json"
    upper = midpoint.REPORT / "outcome.json"
    old, accepted, bounded = base.read(original), base.read(upper), base.read(predecessor)
    scoring = base.read(shared.REPORT / "protocol.json")
    if (RANK != 176 or bounded != {"selected": None, "independent_pass": False, "original_utility": None, "finished": True}
            or accepted["selected"] != midpoint.ROLES[1] or accepted["original_utility"] != "pass"):
        raise ValueError("The measured rank160/rank192 bracket does not support this frozen bisection")
    refs = [Path(__file__), Path(earlier.__file__), Path(midpoint.__file__), Path(conditional.__file__),
            Path(prior.__file__), Path(prior.previous.__file__), Path(first.__file__), Path(anchors.__file__),
            original, predecessor, upper, earlier.REPORT / "protocol.json", earlier.REPORT / "physical_axis_audit.json",
            PARENT / prior.MANIFEST, PARENT / "overlay.json", PARENT / first.INDEX, PARENT / first.LAYOUT,
            PARENT / "tokenizer.json", shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
            first.accepted.GLOBAL / "teacher/fresh_c4.jsonl", prior.previous.body.SOURCE / "source.json",
            prior.previous.body.SOURCE / first.INDEX]
    for report in (*QUALIFIED.values(), *UNQUALIFIED.values()):
        refs.extend([report / "admission.json", report / "fresh_c4.jsonl",
                     *(report / "development" / f"{key}.jsonl" for key in shared.TASKS)])
    for report in QUALIFIED.values():
        refs.extend([report / "holdout.json", *(report / "holdout" / f"{task}.jsonl" for task in scoring["holdout_settings"])])
    plan = {
        "devices": list(map(str, devices)), "role": ROLE, "rank": RANK, "physical_parameters": TARGET,
        "output_fit": old["output_fit"], "teacher_output_tail": old["teacher_output_tail"],
        "new_train_text_scans": 0, "new_train_contexts_forwarded": 0, "new_c4_prefix_tokens": 0,
        "rank_choice": "One developer-set sequential bisection at the arithmetic midpoint between failed "
                       "uniform rank160 and fully qualified FIT-only uniform rank192. No alternative rank "
                       "or policy knob is tuned on development scores or target IDs.",
        "fit": "Reuse original 8,188 archived native FIT positions only. Take the last 176 ordered BF16 "
               "parent directions, exactly the inherited logical IDs, anchor weights and body. Compute "
               "the same regularized covariance coefficient fit and mass bias; apply the proven FIT-only "
               "positive logit miss conditional ridge and frozen FIT mass-guard dose.",
        "evaluation": "One preregistered native candidate. Original native generation, development and "
                      "fresh C4 gates. Only upon development admission open the three original independent "
                      "text panels; all must pass to enter the full original downstream utility. "
                      "The rank160 negative controls stay unopened on independent sets.",
        "source_sha256": {str(path): shared.sha256(path) for path in refs},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The rank176 bisection changed after freeze")
    else:
        shared.save(lock, plan)
    return plan


def build(model, plan):
    start = perf_counter()
    parent = model.lm_head
    tail = torch.tensor(plan["teacher_output_tail"], device=parent.weight.device)
    if parent.basis.shape != (prior.OLD_RANK, prior.WIDTH) or not parent.logical_rows.argsort()[-prior.TAIL:].equal(tail):
        raise ValueError("The archived physical parent or original tail order changed")
    state, gold = first.capture(model, plan["output_fit"])
    dense = prior.previous.teacher_output(parent.weight.device)
    truth = dense[tail]
    _, z = first.posterior(state, dense)
    del dense
    scale = torch.linalg.cholesky(anchors.metric(state))
    anchor = (parent.weight[parent.ancestors].float() * parent.anchor_gains.float().unsqueeze(-1)).sum(1)
    white = (truth.float()-anchor) @ scale
    basis = parent.basis[-RANK:].detach().contiguous()
    coefficients, error = prior.projected.fit_coefficients(white, scale, basis)
    _, nested = prior.evaluator.calibrated(parent, basis, coefficients, state, z, truth)
    fit = conditional.fit_data(nested, state, truth, z)
    coefficients, bias, detail = conditional.guard(nested, state, z, fit, conditional.solve(nested, fit))
    values = prior.evaluator.fields(nested, basis, coefficients, bias)
    cpu = {key: value.cpu().contiguous() for key, value in values.items()}
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    with patch.multiple(prior.previous, OUT=OUT, PARAMETERS={ROLE: TARGET}):
        receipt = prior.previous.export_or_check(PARENT, ROLE, cpu, widths)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "roles": {ROLE: receipt | detail | {"fit_whitened_residual_fraction_before_conditional": error}},
        "original_fit_inputs": sum(len(w["ids"]) for domain in plan["output_fit"].values() for w in domain),
        "original_fit_positions": {d: len(h) for d, h in state.items()},
        "original_fit_tail_gold_hits": {d: int(torch.isin(y, tail).sum()) for d, y in gold.items()},
        "new_train_text_scans": 0, "new_train_contexts_forwarded": 0, "new_c4_prefix_tokens": 0,
        "fit_and_export_seconds": perf_counter() - start,
    })
    print("Uniform rank176 native package exported", receipt | detail, flush=True)


def paired(scoring, chosen, held):
    development, independent = {}, {}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        development[task] = {name: shared.compare(report / rel, REPORT / ROLE / rel)
                             for name, report in (QUALIFIED | UNQUALIFIED).items()}
    for task in held:
        rel = Path("holdout") / f"{task}.jsonl"
        independent[task] = {name: shared.compare(report / rel, REPORT / chosen / rel)
                             for name, report in QUALIFIED.items()}
    shared.save(REPORT / "paired_same_layout_language.json", {"development": development, "independent": independent})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
    plan = freeze(devices)
    if args.stage == "run":
        with ExitStack() as scope:
            for gpu in (5, 6):
                lease = scope.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            with patch.multiple(midpoint, REPORT=REPORT, OUT=OUT, ROLES=ROLES, RANK=RANK, TARGET=TARGET,
                                build=build, paired=paired):
                midpoint.run(plan, devices)
