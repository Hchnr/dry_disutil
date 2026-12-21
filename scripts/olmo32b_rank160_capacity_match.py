"""Compare uniform and profiled OLMo3-32B heads at an exact zero-new-data rank160 budget."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch
from tokenizers import Tokenizer

import olmo32b_rank128_profiled_tail as profiled


conditional, prior, midpoint = profiled.conditional, profiled.prior, profiled.midpoint
base, shared, first, anchors = profiled.base, profiled.shared, profiled.first, profiled.anchors
REPORT = profiled.REPORT.with_name("rank160_capacity_match")
OUT = profiled.OUT.with_name(REPORT.name)
RANK = (128 + midpoint.RANK) // 2
TARGET = conditional.PARAMETERS + (RANK - 128) * (prior.WIDTH + prior.TAIL)
COMMON, SHADOW, LOCAL, GROUPS = RANK - 8, 16, 3, 8
PROFILES = tuple((COMMON+g, COMMON+8+g, COMMON+8+(g+1)%GROUPS) for g in range(GROUPS))
ROLES = ("uniform160_fit_conditional", "profiled160_fit_conditional")
PEERS = profiled.PEERS | {
    "profiled128_fit_conditional": (profiled.REPORT / profiled.ROLES[0], None),
}


def freeze(devices):
    source = midpoint.REPORT / "protocol.json"
    old = base.read(source)
    previous = profiled.REPORT / "outcome.json"
    if (RANK != 160 or not base.read(previous)["finished"]
            or (COMMON+SHADOW)*prior.WIDTH + (COMMON+LOCAL)*prior.TAIL != RANK*(prior.WIDTH+prior.TAIL)):
        raise ValueError("The structural midpoint, exact budget, or preceding experiment status changed")
    scoring = base.read(shared.REPORT / "protocol.json")
    refs = [Path(__file__), Path(profiled.__file__), Path(midpoint.__file__), Path(conditional.__file__),
            Path(prior.__file__), Path(prior.previous.__file__), Path(first.__file__), Path(anchors.__file__),
            source, previous, profiled.REPORT / "protocol.json", profiled.REPORT / "physical_axis_audit.json",
            midpoint.PARENT / prior.MANIFEST, midpoint.PARENT / "overlay.json", midpoint.PARENT / first.INDEX,
            midpoint.PARENT / first.LAYOUT, midpoint.PARENT / "tokenizer.json", shared.REPORT / "protocol.json",
            first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
            prior.previous.body.SOURCE / "source.json", prior.previous.body.SOURCE / first.INDEX]
    for report, path in PEERS.values():
        refs.extend((report / "admission.json", report / "fresh_c4.jsonl",
                     *(report / "development" / f"{name}.jsonl" for name in shared.TASKS)))
        if path:
            refs.extend((path / prior.MANIFEST, report / "holdout.json",
                         *(report / "holdout" / f"{name}.jsonl" for name in scoring["holdout_settings"])))
    plan = {
        "devices": list(map(str, devices)), "output_fit": old["output_fit"], "teacher_output_tail": old["teacher_output_tail"],
        "roles_in_admission_order": list(ROLES), "uniform_rank": RANK, "physical_parameters": TARGET,
        "profiled_basis_rows": COMMON+SHADOW, "profiled_active_per_row": COMMON+LOCAL, "profiled_common_axes": COMMON,
        "profile_schedule": [list(x) for x in PROFILES], "groups": GROUPS, "rows_per_group": prior.TAIL // GROUPS,
        "new_text_scans": 0, "new_fit_tokens": 0, "new_c4_prefix_tokens": 0,
        "rank_selection": "Sequential one rank selected by the structural arithmetic midpoint of 128 and 192. "
                          "Both rank160 arms use the same native body, anchors, logical token set and one "
                          "replay of the locked 8,188 historical FIT positions.",
        "uniform_fit": "Use the final 160 native BF16 parent directions, identical whitened coefficient fit "
                       "and teacher mass bias, then the established FIT-only posterior-conditional ridge.",
        "profiled_fit": "Use final 152 native directions plus eight fixed local profiles, each of three of "
                        "the other 16 stored parent directions. Apply the same weighted balanced assignment "
                        "rule as the frozen rank128 profiled experiment, using rank160 uniform FIT-only "
                        "native posterior-risk instead of rank128. Use exact-integer network simplex "
                        "on the original binary floating-point projection costs and enforce 1,024 rows/profile. "
                        "Apply the same FIT-only conditional ridge in grouped features. Same factor and "
                        "physical byte budgets as the uniform arm; no per-row selector payload.",
        "go_no_go": "Both actual packages use the frozen native generation witness and original complete "
                    "development gates. Prefer the uniform arm if both pass. Open the three original "
                    "independent panels and the original complete utility for the first eligible arm only, "
                    "in that order and only if the preceding stage passes.",
        "source_sha256": {str(p): shared.sha256(p) for p in refs},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The equal-budget rank160 protocol changed")
    else:
        shared.save(lock, plan)
    return plan


def exact_transport(costs, *, A_eq, b_eq, bounds, method):
    pairs = [float(value).as_integer_ratio() for value in costs]
    scale = max(denominator for _, denominator in pairs)
    weighted = [numerator * (scale // denominator) for numerator, denominator in pairs]
    rows = prior.TAIL
    graph = nx.DiGraph()
    graph.add_nodes_from((row, {"demand": -1}) for row in range(rows))
    graph.add_nodes_from((rows+g, {"demand": rows//GROUPS}) for g in range(GROUPS))
    graph.add_weighted_edges_from((row, rows+g, weighted[row*GROUPS+g])
                                  for row in range(rows) for g in range(GROUPS))
    objective, flow = nx.network_simplex(graph, capacity="capacity")
    values = np.array([flow[row][rows+g] for row in range(rows) for g in range(GROUPS)], dtype=np.float64)
    if not np.array_equal(A_eq @ values, b_eq):
        raise ValueError("The exact transportation solution violated frozen per-row or per-group counts")
    return SimpleNamespace(success=True, x=values, fun=objective/scale)


@contextmanager
def profile_shape():
    with patch.multiple(profiled, COMMON=COMMON, SHADOW=SHADOW, LOCAL=LOCAL, STORED_RANK=COMMON+SHADOW,
                        ACTIVE_RANK=COMMON+LOCAL, PROFILE=PROFILES, OUT=OUT, REPORT=REPORT,
                        UNIFORM=OUT/ROLES[0], BUDGET=TARGET, linprog=exact_transport):
        yield


def build(model, plan):
    start = perf_counter()
    parent = model.lm_head
    tail = torch.tensor(plan["teacher_output_tail"], device=parent.weight.device)
    if parent.basis.shape != (prior.OLD_RANK, prior.WIDTH) or not parent.logical_rows.argsort()[-prior.TAIL:].equal(tail):
        raise ValueError("The shared physical rank528 source changed")
    states, gold = first.capture(model, plan["output_fit"])
    dense = prior.previous.teacher_output(parent.weight.device)
    truth = dense[tail]
    _, z = first.posterior(states, dense)
    del dense
    factor = torch.linalg.cholesky(anchors.metric(states))
    anchor = (parent.weight[parent.ancestors].float() * parent.anchor_gains.float().unsqueeze(-1)).sum(1)
    white = (truth.float()-anchor) @ factor
    uniform_basis = parent.basis[-RANK:].detach().contiguous()
    coefficients, sse = prior.projected.fit_coefficients(white, factor, uniform_basis)
    _, neutral = prior.evaluator.calibrated(parent, uniform_basis, coefficients, states, z, truth)
    measured = conditional.fit_data(neutral, states, truth, z)
    fitted, bias, uniform_fit = conditional.guard(neutral, states, z, measured, conditional.solve(neutral, measured))
    fields = prior.evaluator.fields(neutral, uniform_basis, fitted, bias)
    ref = anchors.AnchoredReadout(fields, neutral.logical_rows, neutral.ancestors)
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    with patch.multiple(prior.previous, OUT=OUT, PARAMETERS={role: TARGET for role in ROLES}):
        uniform_receipt = prior.previous.export_or_check(midpoint.PARENT, ROLES[0],
                                                        {k: v.cpu().contiguous() for k, v in fields.items()}, widths)
    rebuilt = conditional.fit_data(ref, states, truth, z)
    posterior, misses = rebuilt[4:6]
    risk = torch.stack([(torch.softmax(.5*p, dim=1) * misses[d].square()).sum(1)
                        for d, p in posterior.items()]).mean(0)
    risk *= (.25 * (torch.stack([p[:, 0] for p in posterior.values()]).logsumexp(0) - np.log(len(posterior)))).exp()
    del measured, rebuilt
    basis = parent.basis[-(COMMON+SHADOW):].detach().contiguous()
    basis = torch.cat((basis[-COMMON:], basis[:SHADOW]), 0)
    with profile_shape():
        order, coeff, routing = profiled.assignment(white, factor, basis, risk)
        logical = parent.logical_rows.clone()
        logical[tail[order]] = torch.arange(len(parent.weight), len(parent.logical_rows), device=tail.device)
        ancestry = parent.ancestors[order].contiguous()
        gains = parent.anchor_gains[order].contiguous()
        reordered_truth = truth[order].contiguous()
        values = {"lm_head.weight": parent.weight.detach(), "lm_head.basis": basis, "lm_head.coefficients": coeff,
                  "lm_head.anchor_gains": gains, "lm_head.bias": torch.zeros_like(parent.bias)}
        head = profiled.ProfiledReadout(values, logical, ancestry)
        values["lm_head.bias"] = first.correction(anchors.moments(states, z, reordered_truth, head))[first.ROLES[1]]
        head = profiled.ProfiledReadout(values, logical, ancestry)
        fitted, bias, profile_fit = profiled.conditioned(head, states, reordered_truth, z)
        values |= {"lm_head.coefficients": fitted, "lm_head.bias": bias}
        if sum(value.numel() for value in values.values()) - sum(p.numel() for p in parent.parameters()) + prior.PARENT_PARAMETERS != TARGET:
            raise ValueError("The exact profiled160 budget differs")
        profile_receipt = profiled.write_package(ROLES[1], values, logical, ancestry, widths)
    groups = REPORT / "physical_group_order.json"
    shared.save(groups, {"original_tail_positions_by_physical_group": order.tolist(),
                         "groups": GROUPS, "rows_per_group": prior.TAIL//GROUPS, "exact_rows": len(parent.weight),
                         "fit_only_risk_weighted_transport": routing})
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "group_order_sha256": shared.sha256(groups),
        "roles": {ROLES[0]: uniform_receipt | uniform_fit | {"nested_whitened_sse_fraction_before_conditional": sse},
                  ROLES[1]: profile_receipt | profile_fit},
        "original_fit_positions": {name: len(value) for name, value in states.items()},
        "original_fit_target_tail_hits": {name: int(torch.isin(values, tail).sum()) for name, values in gold.items()},
        "new_text_scans": 0, "new_fit_tokens": 0, "new_c4_prefix_tokens": 0, "fit_export_seconds": perf_counter()-start,
    })
    print("Matched native rank160 exported", uniform_receipt, profile_receipt, flush=True)


@contextmanager
def installed(model, role):
    original = model.lm_head
    architecture = patch.object(anchors, "AnchoredReadout", profiled.ProfiledReadout) if role == ROLES[1] else nullcontext()
    with profile_shape(), architecture:
        model.set_output_embeddings(prior.projected.witnesses.stored_head(OUT / role, original.weight.device))
        try:
            if sum(p.numel() for p in model.parameters()) != TARGET:
                raise ValueError("A loaded rank160 arm differs from its frozen physical budget")
            yield
        finally:
            model.set_output_embeddings(original)


def paired(chosen, heard):
    all_results = {"development": {}, "independent": {}}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        all_results["development"][task] = {
            role: {name: shared.compare(report / rel, REPORT / role / rel) for name, (report, _) in PEERS.items()}
            for role in ROLES}
        all_results["development"][task]["profiled_vs_uniform160"] = shared.compare(REPORT / ROLES[0] / rel, REPORT / ROLES[1] / rel)
    for task in heard:
        rel = Path("holdout") / f"{task}.jsonl"
        all_results["independent"][task] = {name: shared.compare(report / rel, REPORT / chosen / rel)
                                            for name, (report, weights) in PEERS.items() if weights}
    shared.save(REPORT / "paired_capacity_language.json", all_results)


@torch.inference_mode()
def run(plan, devices):
    outcome = REPORT / "outcome.json"
    if outcome.exists() and base.read(outcome)["finished"]:
        return
    tokenizer = Tokenizer.from_file(str(midpoint.PARENT / "tokenizer.json"))
    model = anchors.load(midpoint.PARENT, devices)
    scoring = base.read(shared.REPORT / "protocol.json")
    held = {}
    with shared.olmo_layer_rope(model):
        build_path = REPORT / "construction.json"
        if not build_path.exists():
            build(model, plan)
        receipt = base.read(build_path)
        if (receipt["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or receipt["group_order_sha256"] != shared.sha256(REPORT / "physical_group_order.json")
                or any(receipt["roles"][r]["manifest_sha256"] != shared.sha256(OUT / r / prior.MANIFEST) for r in ROLES)):
            raise ValueError("Physical rank160 artifacts or original assignment receipt changed")
        for role in ROLES:
            if not (REPORT / role / "admission.json").exists():
                with installed(model, role), patch.object(prior.evaluator, "REPORT", REPORT):
                    prior.evaluator.native_development(model, role, tokenizer, scoring)
        chosen = next((r for r in ROLES if base.read(REPORT / r / "admission.json")["admitted"]), None)
        selection = {"role": chosen, "admission_order": list(ROLES),
                     "receipt_hashes": {r: shared.sha256(REPORT / r / "admission.json") for r in ROLES}}
        lock = REPORT / "selection.json"
        if lock.exists() and base.read(lock) != selection:
            raise ValueError("Rank160 selection changed after independent access")
        if not lock.exists():
            shared.save(lock, selection)
        if chosen:
            where = REPORT / chosen / "holdout.json"
            if not where.exists():
                with installed(model, chosen), patch.object(shared, "REPORT", REPORT):
                    shared.save(where, shared.evaluate(model, tokenizer, scoring, chosen, "holdout"))
            held = base.read(where)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    paired(chosen, held)
    independent = len(held) == 3 and all(r["passes_2pct"] for r in held.values())
    utility = None
    if independent:
        architecture = patch.object(anchors, "AnchoredReadout", profiled.ProfiledReadout) if chosen == ROLES[1] else nullcontext()
        with profile_shape(), architecture, patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([chosen], devices)
        utility = base.read(REPORT / chosen / "original_utility/quality_gate_decisions.json")[chosen]["qualification"]
    shared.save(outcome, {"selected": chosen, "independent_pass": independent, "original_utility": utility, "finished": True})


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
            run(plan, devices)
