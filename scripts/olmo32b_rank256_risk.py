"""Test a smaller physical anchored readout on the qualified 32B rank-528 body."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

import olmo32b_rank_role_exchange as previous


base, shared, first, anchors = previous.base, previous.shared, previous.first, previous.anchors
evaluator, projected = previous.evaluator, previous.prior.rank
REPORT = previous.REPORT.with_name("rank256_context_risk")
OUT = previous.OUT.with_name(REPORT.name)
PARENT_ROLE = previous.ROLES[0]
PARENT = previous.OUT / PARENT_ROLE
PARENT_REPORT = previous.REPORT / PARENT_ROLE
MANIFEST = previous.MANIFEST
ROLES = ("rank128_nested", "rank256_risk", "rank256_nested")
RANKS = dict(zip(ROLES, (128, 256, 256), strict=True))
WIDTH, TAIL, PROTECTED, OLD_RANK = previous.WIDTH, previous.TAIL, 128, previous.RANKS[PARENT_ROLE]
PARENT_PARAMETERS = previous.PARAMETERS[PARENT_ROLE]
PARAMETERS = {role: PARENT_PARAMETERS - (OLD_RANK - rank) * (WIDTH + TAIL) for role, rank in RANKS.items()}
RISK_QUANTILE, MAX_WEIGHT_GROWTH = .95, .50


def freeze(devices):
    outcome_path = previous.REPORT / "outcome.json"
    outcome = base.read(outcome_path)
    utility = PARENT_REPORT / "original_utility/quality_gate_decisions.json"
    manifest = base.read(PARENT / MANIFEST)
    if (outcome["selected"] != PARENT_ROLE or not outcome["independent_pass"]
            or outcome["original_utility"] != "pass" or manifest["physical_parameters"] != PARENT_PARAMETERS
            or base.read(utility)[PARENT_ROLE]["qualification"] != "pass"):
        raise ValueError("The source must be the fully qualified native rank-528 package")
    old_lock = previous.REPORT / "protocol.json"
    old_plan = base.read(old_lock)
    references = (Path(__file__), Path(previous.__file__), Path(projected.__file__), Path(evaluator.__file__),
                  Path(first.__file__), Path(anchors.__file__), old_lock, outcome_path, utility,
                  previous.REPORT / "physical_axis_audit.json", PARENT / MANIFEST, PARENT / first.INDEX,
                  PARENT / first.LAYOUT, PARENT / "overlay.json", PARENT / "tokenizer.json",
                  previous.body.SOURCE / "source.json", previous.body.SOURCE / first.INDEX,
                  shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
                  first.accepted.GLOBAL / "teacher/fresh_c4.jsonl", PARENT_REPORT / "fresh_c4.jsonl",
                  *(PARENT_REPORT / "development" / f"{name}.jsonl" for name in shared.TASKS))
    plan = {
        "devices": list(map(str, devices)),
        "roles_in_admission_order": list(ROLES),
        "physical_parameters": PARAMETERS,
        "output_ranks": RANKS,
        "output_fit": old_plan["output_fit"],
        "teacher_output_tail": old_plan["teacher_output_tail"],
        "risk_quantile": RISK_QUANTILE,
        "max_relative_row_weight": MAX_WEIGHT_GROWTH,
        "protected_rank256_axes": PROTECTED,
        "nested_rule": "Keep the final ordered BF16 parent axes. Refit coefficients to the dense teacher "
                       "residual after subtracting the same four BF16 anchors. Reuse the prior mass rule.",
        "risk_rule": "Freeze 128 dominant BF16 parent axes. Let each output row's risk be the positive "
                     "increase in squared native logit error from the parent to nested rank 256, weighted by "
                     "the dense teacher probability on the locked FIT states. Normalize per domain and take "
                     "the mean. Reweight each row by 1 + 0.5*clip(risk/risk_p95, 0, 1). Choose the other 128 "
                     "axes by weighted covariance projected into the parent complement in the same context "
                     "metric. Refit BF16 coefficients and reuse the prior mass rule.",
        "selection": "Score all native packages on the original development gates. Prefer the cheapest "
                     "passing candidate and break a rank-256 tie in favor of the risk-weighted candidate. "
                     "Only pass the selected candidate to original independent text and archived utility.",
        "source_sha256": {str(path): shared.sha256(path) for path in references},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The frozen rank-256 evaluation changed")
    else:
        shared.save(lock, plan)
    return plan


def posterior_risk(parent, control, states, normalizers, truth, tail):
    native = {}
    for domain, frame in states.items():
        risk = torch.zeros(TAIL, dtype=torch.float32, device=truth.device)
        posterior_mass = 0.0
        for h, z in zip(frame.split(192), normalizers[domain].split(192), strict=True):
            exact = F.linear(h, truth).float()
            probability = (exact - z[:, None]).exp()
            baseline = parent(h).index_select(-1, tail).float()
            narrow = control(h).index_select(-1, tail).float()
            harm = ((narrow - exact).square() - (baseline - exact).square()).clamp_min_(0)
            risk += (probability * harm).sum(0)
            posterior_mass += float(probability.sum())
        native[domain] = risk, posterior_mass
    risks = torch.stack([risk / risk.sum().clamp_min(1e-35) for risk, _ in native.values()]).mean(0)
    cutoff = risks.quantile(RISK_QUANTILE).clamp_min(1e-35)
    weights = 1 + MAX_WEIGHT_GROWTH * (risks / cutoff).clamp(0, 1)
    return weights, {
        "risk_p95": float(cutoff),
        "effective_risk_rows": float(risks.square().sum().clamp_min(1e-35).reciprocal()),
        "fit_mean_posterior_tail_mass": {d: mass / len(states[d]) for d, (_, mass) in native.items()},
        "weight_mean": float(weights.mean()),
        "weight_max": float(weights.max()),
    }


def build(model, plan):
    started = perf_counter()
    parent = model.lm_head
    device = parent.weight.device
    tail = torch.tensor(plan["teacher_output_tail"], device=device)
    if parent.basis.shape != (OLD_RANK, WIDTH) or not parent.logical_rows.argsort()[-TAIL:].equal(tail):
        raise ValueError("The accepted head or exact tail changed")
    states, _ = first.capture(model, plan["output_fit"])
    dense = previous.teacher_output(device)
    truth = dense[tail]
    _, normalizers = first.posterior(states, dense)
    del dense
    scale = torch.linalg.cholesky(anchors.metric(states))
    anchor = (parent.weight[parent.ancestors].float() * parent.anchor_gains.float().unsqueeze(-1)).sum(1)
    white = (truth.float() - anchor) @ scale
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    receipts = {}
    native_head = None
    for role in (ROLES[0], ROLES[2], ROLES[1]):
        rank = RANKS[role]
        diagnostics = {}
        if role == ROLES[1]:
            weights, risk = posterior_risk(parent, native_head, states, normalizers, truth, tail)
            with patch.multiple(projected, RANK=rank, PROTECT=PROTECTED, OLD_RANK=OLD_RANK):
                basis, subspace = projected.reselect(parent, white, scale, weights)
            diagnostics = {"risk": risk, "subspace": subspace}
        else:
            basis = parent.basis[-rank:].detach().contiguous()
        coefficients, error = projected.fit_coefficients(white, scale, basis)
        values, native_head = evaluator.calibrated(parent, basis, coefficients, states, normalizers, truth)
        if (any(t.dtype != torch.bfloat16 or not t.isfinite().all() for t in values.values())
                or sum(t.numel() for t in values.values()) - sum(p.numel() for p in parent.parameters())
                != PARAMETERS[role] - PARENT_PARAMETERS):
            raise ValueError("Wrong physical rank or invalid BF16 factors")
        cpu_values = {name: value.cpu().contiguous() for name, value in values.items()}
        with patch.multiple(previous, OUT=OUT, PARAMETERS=PARAMETERS):
            receipt = previous.export_or_check(PARENT, role, cpu_values, widths)
        receipts[role] = receipt | {"retained_rank": rank, "whitened_residual_fraction": error} | diagnostics
        print(role, PARAMETERS[role], "exported", flush=True)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "roles": receipts,
        "output_fit_positions": {domain: len(values) for domain, values in states.items()},
        "seconds": perf_counter() - started,
    })


@torch.inference_mode()
def run(plan, devices):
    done = REPORT / "outcome.json"
    if done.exists() and base.read(done)["finished"]:
        return
    scoring = base.read(shared.REPORT / "protocol.json")
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    model = anchors.load(PARENT, devices)
    held = {}
    with shared.olmo_layer_rope(model):
        construction = REPORT / "construction.json"
        if not construction.exists():
            build(model, plan)
        receipt = base.read(construction)
        if receipt["protocol_sha256"] != shared.sha256(REPORT / "protocol.json") or any(
                receipt["roles"][role]["manifest_sha256"] != shared.sha256(OUT / role / MANIFEST) for role in ROLES):
            raise ValueError("Physical package or the frozen protocol changed")
        with patch.multiple(previous, OUT=OUT, PARAMETERS=PARAMETERS, ROLES=previous.ROLES):
            for role in ROLES:
                if not (REPORT / role / "admission.json").exists():
                    with previous.installed(model, role, receipt["roles"][role]), patch.object(evaluator, "REPORT", REPORT):
                        evaluator.native_development(model, role, tokenizer, scoring)
            chosen = next((role for role in ROLES if base.read(REPORT / role / "admission.json")["admitted"]), None)
            selection = REPORT / "selection.json"
            sealed = {"role": chosen, "admission_order": list(ROLES),
                      "receipt_hashes": {r: shared.sha256(REPORT / r / "admission.json") for r in ROLES}}
            if selection.exists() and base.read(selection) != sealed:
                raise ValueError("The selection cannot change after independent access")
            if not selection.exists():
                shared.save(selection, sealed)
            if chosen:
                where = REPORT / chosen / "holdout.json"
                if not where.exists():
                    with previous.installed(model, chosen, receipt["roles"][chosen]), patch.object(shared, "REPORT", REPORT):
                        shared.save(where, shared.evaluate(model, tokenizer, scoring, chosen, "holdout"))
                held = base.read(where)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    comparisons = {}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        comparisons[task] = {role: shared.compare(PARENT_REPORT / rel, REPORT / role / rel) for role in ROLES}
        comparisons[task]["risk_vs_nested_at_rank256"] = shared.compare(REPORT / ROLES[2] / rel, REPORT / ROLES[1] / rel)
    shared.save(REPORT / "paired_development.json", comparisons)
    passed = len(held) == 3 and all(result["passes_2pct"] for result in held.values())
    utility = None
    if passed:
        with patch.multiple(evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            evaluator.prior.reference.utility([chosen], devices)
        utility = base.read(REPORT / chosen / "original_utility/quality_gate_decisions.json")[chosen]["qualification"]
    shared.save(done, {"selected": chosen, "independent_pass": passed, "original_utility": utility, "finished": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, default=(5, 6), type=int)
    args = parser.parse_args()
    if set(args.devices) != {5, 6}:
        parser.error("Use the allocated GPU 5/6 pair")
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for gpu in sorted(args.devices):
            lease = stack.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices = [torch.device(f"cuda:{gpu}") for gpu in args.devices]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        run(freeze(devices), devices)
