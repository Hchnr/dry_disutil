"""Allocate fixed BF16 output capacity non-uniformly across rare token rows."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

import olmo32b_rank192_archived_fit as midpoint


conditional, prior = midpoint.conditional, midpoint.prior
base, shared, first, anchors = prior.base, prior.shared, prior.first, prior.anchors
REPORT = prior.REPORT.with_name("rank128_profiled_tail")
OUT = prior.OUT.with_name(REPORT.name)
SOURCE = prior.PARENT
BUDGET = conditional.PARAMETERS
ROLES = ("profiled_fit_conditional", "profiled_nested")
WIDTH, TAIL, COMMON, SHADOW, GROUPS, LOCAL = prior.WIDTH, prior.TAIL, 120, 16, 8, 3
GROUP_SIZE, STORED_RANK, ACTIVE_RANK = TAIL // GROUPS, COMMON + SHADOW, COMMON + LOCAL
PROFILE = tuple((COMMON+g, COMMON+8+g, COMMON+8+(g+1)%GROUPS) for g in range(GROUPS))
RISK_MULTIPLIER, RISK_QUANTILE = .75, .85
UNIFORM = conditional.OUT / conditional.ROLES[0]
PEERS = {
    "uniform128_nested": (conditional.CONTROL_REPORT, None),
    "uniform128_fit_conditional": (conditional.REPORT / conditional.ROLES[0], None),
    "uniform192_archived_fit": (midpoint.REPORT / midpoint.ROLES[1], midpoint.OUT / midpoint.ROLES[1]),
    **{key: (root / role, bundle / role) for key, (root, role, bundle) in midpoint.PEERS.items()},
}


def profile_table(device):
    return torch.tensor([list(range(COMMON)) + list(x) for x in PROFILE], device=device)


class ProfiledReadout(anchors.AnchoredReadout):
    def __init__(self, weights, rows, parents):
        super().__init__(weights, rows, parents)
        self.register_buffer("profile_table", profile_table(rows.device), persistent=False)
        if self.basis.shape != (STORED_RANK, WIDTH) or self.coefficients.shape != (TAIL, ACTIVE_RANK):
            raise ValueError("Unexpected physical profiled readout factor shapes")

    def projected(self, hidden):
        return F.linear(hidden, self.basis)

    def tail_from_components(self, features, dense, coefficients, bias):
        outline = features.shape[:-1]
        selected = features.reshape(-1, STORED_RANK).index_select(1, self.profile_table.flatten())
        selected = selected.reshape(-1, GROUPS, ACTIVE_RANK).transpose(0, 1)
        factors = coefficients.reshape(GROUPS, GROUP_SIZE, ACTIVE_RANK).transpose(1, 2)
        low = torch.bmm(selected, factors).transpose(0, 1).reshape(*outline, TAIL)
        picked = dense.index_select(-1, self.ancestors.flatten()).unflatten(-1, self.ancestors.shape)
        anchor = (picked.float() * self.anchor_gains.float()).sum(-1)
        return (low.float() + anchor + bias.float()).to(dense.dtype)

    def forward(self, hidden):
        dense = F.linear(hidden, self.weight)
        tail = self.tail_from_components(self.projected(hidden), dense, self.coefficients, self.bias)
        return torch.cat((dense, tail), -1).index_select(-1, self.logical_rows)


def freeze(devices):
    midpoint_plan = midpoint.REPORT / "protocol.json"
    control = conditional.REPORT / "protocol.json"
    source = base.read(midpoint_plan)
    scoring = base.read(shared.REPORT / "protocol.json")
    if (STORED_RANK * WIDTH + ACTIVE_RANK * TAIL != 128 * (WIDTH + TAIL)
            or not base.read(midpoint.REPORT / "outcome.json")["independent_pass"]
            or base.read(midpoint.REPORT / "outcome.json")["original_utility"] != "pass"
            or base.read(conditional.REPORT / conditional.ROLES[0] / "admission.json")["admitted"]):
        raise ValueError("The matched rank-128 budget or the previous certified controls changed")
    refs = [Path(__file__), Path(midpoint.__file__), Path(conditional.__file__), Path(prior.__file__),
            Path(prior.evaluator.__file__), Path(prior.projected.__file__), Path(first.__file__), Path(anchors.__file__),
            midpoint_plan, midpoint.REPORT / "outcome.json", control, conditional.REPORT / "outcome.json",
            SOURCE / prior.MANIFEST, SOURCE / first.INDEX, SOURCE / first.LAYOUT, SOURCE / "tokenizer.json",
            UNIFORM / prior.MANIFEST, UNIFORM / first.INDEX, UNIFORM / first.LAYOUT, UNIFORM / "overlay.json",
            shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
            first.accepted.GLOBAL / "teacher/fresh_c4.jsonl", prior.previous.body.SOURCE / "source.json",
            prior.previous.body.SOURCE / first.INDEX]
    for report, path in PEERS.values():
        refs.extend([report / "fresh_c4.jsonl", report / "admission.json",
                     *(report / "development" / f"{name}.jsonl" for name in shared.TASKS)])
        if path:
            refs.extend([path / prior.MANIFEST, report / "holdout.json",
                         *(report / "holdout" / f"{name}.jsonl" for name in scoring["holdout_settings"])])
    plan = {
        "devices": list(map(str, devices)), "parameter_budget": BUDGET, "profiled_storage_basis_rows": STORED_RANK,
        "active_residual_axes_per_row": ACTIVE_RANK, "groups": GROUPS, "rows_per_group": GROUP_SIZE,
        "common_axes_per_row": COMMON, "supplemental_per_group": LOCAL, "fixed_extra_profile_indices": [list(p) for p in PROFILE],
        "roles_in_admission_order": list(ROLES), "output_fit": source["output_fit"],
        "original_tail_order": source["teacher_output_tail"], "new_fit_tokens": 0, "new_text_scans": 0,
        "assignment": "Use the last 136 inherited, ordered BF16 parent directions, with the dominant 120 "
                      "common to every row and a fixed collection of three of the other 16 directions per "
                      "profile. Solve weighted balanced transport across eight 1,024-row profiles. "
                      "Costs are actual BF16 whitened projection residual fractions for each vocabulary row, "
                      "weighted by clipped positive posterior-conditional BF16 logit-risk computed on the "
                      "same registered FIT states with the frozen uniform128 FIT-conditional readout.",
        "risk_quantile": RISK_QUANTILE, "risk_max_weight_growth": RISK_MULTIPLIER,
        "risk_rule": "Mean equal-domain square of positive native logit miss on teacher top-24 posterior FIT "
                     "states, averaged using square-root relative posterior weights, multiplied by fourth "
                     "root of mean domain peak teacher posterior. Scale by the 85th percentile and clip.",
        "physical_rule": "Encode profile assignment solely through the order of the existing int32 physical "
                         "tail-row layout. Preserve every exact output weight and each logical row's four "
                         "existing exact anchor references and BF16 gains. Emit 136x5120 basis values and "
                         "8192x123 coefficient values; their BF16 param and payload sizes exactly match "
                         "uniform rank128. Profile table is fixed runtime code, with no per-row payload.",
        "fit_rule": "Both arms refit native BF16 coefficients and reuse original FIT probability-mass bias. "
                    "The conditional arm uses the prior positive logit-miss ridge on each profile's actual "
                    "123 native BF16 features and 768 eligible rows, then chooses the previous bounded native "
                    "FIT mass dose. All priors and nominating data are construction FIT only.",
        "admission": "Use original native cached/uncached generation, original untouched development and fresh C4, "
                     "then the three independent native text panels and official utility on the first eligible "
                     "predeclared arm only. Report rejected arms without opening their independent text panels.",
        "source_sha256": {str(p): shared.sha256(p) for p in refs},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The frozen profile comparison changed")
    else:
        shared.save(lock, plan)
    return plan


def assignment(white, factor, basis, risk):
    candidate, costs = [], []
    denominator = white.square().sum(1).clamp_min(1e-12)
    profiles = profile_table(basis.device)
    for indices in profiles:
        rows = basis[indices]
        coefficients, _ = prior.projected.fit_coefficients(white, factor, rows)
        candidate.append(coefficients)
        costs.append((white - coefficients.float() @ (rows.float() @ factor)).square().sum(1) / denominator)
    priority = 1 + RISK_MULTIPLIER * (risk / risk.quantile(RISK_QUANTILE).clamp_min(1e-35)).clamp(0, 1)
    weighted = torch.stack(costs, dim=1) * priority[:, None]
    variable = np.arange(TAIL * GROUPS)
    constraints = coo_matrix((np.ones(2 * len(variable)), (np.r_[variable // GROUPS, TAIL + variable % GROUPS],
                              np.r_[variable, variable])), shape=(TAIL + GROUPS, TAIL * GROUPS)).tocsr()
    desired = np.r_[np.ones(TAIL), np.full(GROUPS, GROUP_SIZE)]
    optimum = linprog(weighted.flatten().double().cpu().numpy(), A_eq=constraints, b_eq=desired,
                      bounds=(0, 1), method="highs-ds")
    if not optimum.success:
        raise ValueError(f"Balanced FIT assignment failed: {optimum.message}")
    assigned = torch.tensor(optimum.x.reshape(TAIL, GROUPS), device=white.device)
    group = assigned.argmax(1)
    if not assigned.amax(1).gt(.9999).all() or not group.bincount(minlength=GROUPS).eq(GROUP_SIZE).all():
        raise ValueError("Balanced FIT transport did not produce an integral physical grouping")
    order = group.argsort(stable=True)
    return (order, torch.cat([candidate[g][rows] for g, rows in enumerate(order.split(GROUP_SIZE))]),
            {"risk_weight_median": float(priority.median()), "risk_weight_max": float(priority.max()),
             "weighted_transport_objective": float(optimum.fun),
             "mean_unweighted_residual_fraction": float(torch.stack(costs, 1).gather(1, group[:, None]).mean())})


def native_fit_data(head, states, truth, z):
    native = {}
    for d, frame in states.items():
        pieces = []
        for values in frame.split(256):
            features = head.projected(values)
            dense = F.linear(values, head.weight)
            actual = head.tail_from_components(features, dense, head.coefficients, head.bias).float()
            pieces.append((features.float(), actual, F.linear(values, truth).float()))
        feature, actual, exact = (torch.cat(rows) for rows in zip(*pieces, strict=True))
        native[d] = (feature, actual, exact, exact - z[d][:, None])
    return native


def fit_profile(head, native, group):
    rows = slice(group * GROUP_SIZE, (group+1) * GROUP_SIZE)
    profile = head.profile_table[group]
    features, peaks, probabilities, misses = {}, {}, {}, {}
    for d, (projected, native_logit, teacher, posterior) in native.items():
        features[d] = projected[:, profile]
        peak, where = posterior[:, rows].topk(conditional.TOP_CONTEXTS, dim=0)
        peaks[d], probabilities[d] = where.T.contiguous(), peak.T.contiguous()
        misses[d] = (teacher[:, rows] - native_logit[:, rows]).gather(0, where).T.clamp(
            0, conditional.MAX_POSITIVE_DELTA).contiguous()
    joined = torch.cat(tuple(features.values()))
    mean = joined.mean(0)
    centered = joined - mean
    cov = centered.T @ centered / len(centered)
    cov.diagonal().add_(.20 * cov.diagonal().mean().item())
    factor = torch.linalg.cholesky(cov)
    standardized = {d: torch.linalg.solve_triangular(factor, (x-mean).T, upper=False).T for d, x in features.items()}
    view = SimpleNamespace(basis=head.basis[profile], weight=head.weight, coefficients=head.coefficients[rows],
                           bias=head.bias[rows])
    with patch.object(conditional, "SELECTED_ROWS", GROUP_SIZE * 3 // 4):
        return conditional.solve(view, (standardized, factor, mean, peaks, probabilities, misses, {}))


def conditioned(head, states, truth, z):
    native = native_fit_data(head, states, truth, z)
    baseline = {d: float((row[1]-z[d][:, None]).exp().mean(0).sum()) for d, row in native.items()}
    solutions = [fit_profile(head, native, g) for g in range(GROUPS)]
    offsets, biases = [torch.cat(value) for value in zip(*(solution[:2] for solution in solutions), strict=True)]
    witnessed = {}
    for dose in conditional.DOSES:
        weights = (head.coefficients.float() + dose * offsets).bfloat16()
        bias = (head.bias.float() + dose * biases).bfloat16()
        ratios = {}
        for d, frame in states.items():
            mass = 0.
            for h, normalizer in zip(frame.split(256), z[d].split(256), strict=True):
                actual = head.tail_from_components(head.projected(h), F.linear(h, head.weight), weights, bias)
                mass += float((actual.float() - normalizer[:, None]).exp().sum())
            ratios[d] = mass / (len(frame) * baseline[d])
        witnessed[str(dose)] = ratios
        if max(ratios.values()) <= conditional.MAX_MASS_MULTIPLE:
            return weights, bias, {"dose": dose, "tail_mass_ratios": witnessed,
                                   "protected_rows": sum(r[2] for r in solutions)}
    raise ValueError("The bounded FIXED FIT natural mass cage rejected every profiled dose")


def write_package(role, fields, logical, ancestry, widths):
    path = OUT / role
    stage_root = OUT / ".profiled_native_staging"
    stage = stage_root / role
    layout = torch.cat((logical, ancestry.flatten())).int().cpu().contiguous()
    cpu = {key: value.cpu().contiguous() for key, value in fields.items()}
    if path.exists():
        index = base.read(path / first.INDEX)["weight_map"]
        with safe_open(path / index["lm_head.weight"], framework="pt") as hf:
            if any(not hf.get_tensor(key).view(torch.int16).equal(t.view(torch.int16)) for key, t in cpu.items()):
                raise ValueError("A recovered native package disagrees with the frozen BF16 fit")
        if not load_file(path / first.LAYOUT)["output_logical_rows"].equal(layout):
            raise ValueError("A recovered profile group layout changed")
    else:
        if not stage.exists():
            with patch.multiple(prior.previous.exporter, PARENT=UNIFORM, OUT=stage_root, ROLE=role):
                prior.previous.exporter.export({"parameters": BUDGET}, cpu, widths)
        replacement = stage / ".profile_assignment.safetensors"
        save_file({"output_logical_rows": layout}, replacement)
        replacement.replace(stage / first.LAYOUT)
        manifest = base.read(stage / prior.MANIFEST)
        digest = shared.sha256(stage / first.LAYOUT)
        manifest["files"][first.LAYOUT] = digest
        overlay = base.read(stage / "overlay.json")
        if first.LAYOUT in overlay["sha256"]:
            overlay["sha256"][first.LAYOUT] = digest
            shared.save(stage / "overlay.json", overlay)
            manifest["files"]["overlay.json"] = shared.sha256(stage / "overlay.json")
        shared.save(stage / prior.MANIFEST, manifest)
        stage.rename(path)
    index = base.read(path / first.INDEX)["weight_map"]
    shard = index["lm_head.weight"]
    if any((path / name).stat().st_size != (UNIFORM / name).stat().st_size for name in (first.LAYOUT, shard)):
        raise ValueError("The native BF16 head or existing int32 layout byte budget changed")
    return {"manifest_sha256": shared.sha256(path / prior.MANIFEST), "head_shard_bytes": (path / shard).stat().st_size,
            "layout_bytes": (path / first.LAYOUT).stat().st_size}


def build(model, plan):
    started = perf_counter()
    parent = model.lm_head
    device = parent.weight.device
    tail = torch.tensor(plan["original_tail_order"], device=device)
    if parent.basis.shape != (prior.OLD_RANK, WIDTH) or not parent.logical_rows.argsort()[-TAIL:].equal(tail):
        raise ValueError("The parent BF16 ordered directions or tail IDs changed")
    states, gold = first.capture(model, plan["output_fit"])
    dense = prior.previous.teacher_output(device)
    truth = dense[tail]
    _, z = first.posterior(states, dense)
    del dense
    if sum(map(len, states.values())) != 8188:
        raise ValueError("The inherited original fitted activation count changed")
    uniform = prior.projected.witnesses.stored_head(UNIFORM, device)
    measured = conditional.fit_data(uniform, states, truth, z)
    posterior, misses = measured[4:6]
    risk = torch.stack([(torch.softmax(.5*p, dim=1) * misses[d].square()).sum(1)
                        for d, p in posterior.items()]).mean(0)
    peak = torch.stack([p[:, 0] for p in posterior.values()]).logsumexp(0) - np.log(len(posterior))
    risk *= (.25 * peak).exp()
    del uniform, measured
    factor = torch.linalg.cholesky(anchors.metric(states))
    anchor = (parent.weight[parent.ancestors].float() * parent.anchor_gains.float().unsqueeze(-1)).sum(1)
    white = (truth.float() - anchor) @ factor
    basis = parent.basis[-STORED_RANK:].detach().contiguous()
    basis = torch.cat((basis[-COMMON:], basis[:SHADOW]), dim=0)
    order, coefficients, routing = assignment(white, factor, basis, risk)
    logical = parent.logical_rows.clone()
    logical[tail[order]] = torch.arange(len(parent.weight), len(parent.logical_rows), device=device)
    ancestor = parent.ancestors[order].contiguous()
    gains = parent.anchor_gains[order].contiguous()
    truth = truth[order].contiguous()
    fields = {"lm_head.weight": parent.weight.detach(), "lm_head.basis": basis, "lm_head.coefficients": coefficients,
              "lm_head.anchor_gains": gains, "lm_head.bias": torch.zeros_like(parent.bias)}
    plain = ProfiledReadout(fields, logical, ancestor)
    before = anchors.moments(states, z, truth, plain)
    fields["lm_head.bias"] = first.correction(before)[first.ROLES[1]]
    neutral = ProfiledReadout(fields, logical, ancestor)
    corrected, bias, diagnostics = conditioned(neutral, states, truth, z)
    variants = {ROLES[0]: fields | {"lm_head.coefficients": corrected, "lm_head.bias": bias}, ROLES[1]: fields}
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    result = {}
    for role, values in variants.items():
        before_n = sum(p.numel() for p in parent.parameters())
        after_n = sum(value.numel() for value in values.values())
        if after_n - before_n + prior.PARENT_PARAMETERS != BUDGET or any(
                t.dtype != torch.bfloat16 or not t.isfinite().all() for t in values.values()):
            raise ValueError("The exact candidate parameter count or BF16 factors are invalid")
        result[role] = write_package(role, values, logical, ancestor, widths)
        print("Profiled native export", role, result[role], flush=True)
    result[ROLES[0]].update(diagnostics)
    groups = REPORT / "physical_group_order.json"
    shared.save(groups, {"original_tail_positions_by_physical_group": order.tolist(),
                         "exact_rows": len(parent.weight), "groups": GROUPS, "rows_per_group": GROUP_SIZE,
                         "fit_only_risk_weighted_transport": routing})
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "roles": result,
        "group_order_sha256": shared.sha256(groups), "profile_indices": PROFILE,
        "original_fit_positions": {d: len(frame) for d, frame in states.items()},
        "original_fit_tail_gold_hits": {d: int(torch.isin(ids, tail).sum()) for d, ids in gold.items()},
        "new_train_text_scans": 0, "new_fit_tokens": 0, "fit_and_export_seconds": perf_counter() - started,
    })


def stored(role, device):
    path = OUT / role
    with patch.object(anchors, "AnchoredReadout", ProfiledReadout):
        return prior.projected.witnesses.stored_head(path, device)


@contextmanager
def installed(model, role):
    saved = model.lm_head
    model.set_output_embeddings(stored(role, saved.weight.device))
    try:
        if sum(p.numel() for p in model.parameters()) != BUDGET:
            raise ValueError("The strict native profiled readout installed the wrong budget")
        yield
    finally:
        model.set_output_embeddings(saved)


def paired(chosen, held):
    results = {"development": {}, "independent": {}}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        results["development"][task] = {role: {k: shared.compare(report / rel, REPORT / role / rel)
                                               for k, (report, _) in PEERS.items()} for role in ROLES}
        results["development"][task]["profile_conditioned_vs_nested"] = shared.compare(REPORT / ROLES[1] / rel,
                                                                                       REPORT / ROLES[0] / rel)
    for task in held:
        rel = Path("holdout") / f"{task}.jsonl"
        results["independent"][task] = {name: shared.compare(report / rel, REPORT / chosen / rel)
                                         for name, (report, path) in PEERS.items() if path}
    shared.save(REPORT / "paired_capacity_language.json", results)


@torch.inference_mode()
def run(plan, devices):
    done = REPORT / "outcome.json"
    if done.exists() and base.read(done)["finished"]:
        return
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    model = anchors.load(SOURCE, devices)
    scoring = base.read(shared.REPORT / "protocol.json")
    held = {}
    with shared.olmo_layer_rope(model):
        path = REPORT / "construction.json"
        if not path.exists():
            build(model, plan)
        receipt = base.read(path)
        if (receipt["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or receipt["group_order_sha256"] != shared.sha256(REPORT / "physical_group_order.json")
                or any(receipt["roles"][r]["manifest_sha256"] != shared.sha256(OUT / r / prior.MANIFEST) for r in ROLES)):
            raise ValueError("A profiled checkpoint or its FIT grouping changed after freeze")
        for role in ROLES:
            if not (REPORT / role / "admission.json").exists():
                with installed(model, role), patch.object(prior.evaluator, "REPORT", REPORT):
                    prior.evaluator.native_development(model, role, tokenizer, scoring)
        chosen = next((r for r in ROLES if base.read(REPORT / r / "admission.json")["admitted"]), None)
        seal = REPORT / "selection.json"
        selection = {"role": chosen, "admission_order": list(ROLES),
                     "receipt_hashes": {r: shared.sha256(REPORT / r / "admission.json") for r in ROLES}}
        if seal.exists() and base.read(seal) != selection:
            raise ValueError("The frozen profile selection changed after independent access")
        if not seal.exists():
            shared.save(seal, selection)
        if chosen:
            receipt = REPORT / chosen / "holdout.json"
            if not receipt.exists():
                with installed(model, chosen), patch.object(shared, "REPORT", REPORT):
                    shared.save(receipt, shared.evaluate(model, tokenizer, scoring, chosen, "holdout"))
            held = base.read(receipt)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    paired(chosen, held)
    passes = len(held) == 3 and all(row["passes_2pct"] for row in held.values())
    utility = None
    if passes:
        with patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT), patch.object(anchors, "AnchoredReadout", ProfiledReadout):
            prior.evaluator.prior.reference.utility([chosen], devices)
        utility = base.read(REPORT / chosen / "original_utility/quality_gate_decisions.json")[chosen]["qualification"]
    shared.save(done, {"selected": chosen, "independent_pass": passes, "original_utility": utility, "finished": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
    plan = freeze(devices)
    if args.stage == "run":
        with ExitStack() as scope:
            for i in (5, 6):
                lease = scope.enter_context((base.ROOT.parent / f"cuda{i}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)
