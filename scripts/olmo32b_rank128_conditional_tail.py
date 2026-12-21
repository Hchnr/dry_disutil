"""Check whether conditional rare-target protection improves a matched rank-128 readout."""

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

from drydistill.eval_data import read_jsonl
import olmo32b_rank256_risk as prior


base, shared, first, anchors = prior.base, prior.shared, prior.first, prior.anchors
REPORT = prior.REPORT.with_name("rank128_conditional_tail")
OUT = prior.OUT.with_name(REPORT.name)
CONTROL = prior.OUT / prior.ROLES[0]
CONTROL_REPORT = prior.REPORT / prior.ROLES[0]
ROLES = ("rank128_posterior_conditional", "rank128_natural_conditional")
PARAMETERS = prior.PARAMETERS[prior.ROLES[0]]
TRAIN = Path("data/eval/wiki_train.jsonl")
TOP_CONTEXTS, SELECTED_ROWS, NATURAL_PER_ROW, MAX_NATURAL, NATURAL_CONTEXT = 24, 6144, 4, 128, 64
MAX_POSITIVE_DELTA, FEATURE_PENALTY, BIAS_PENALTY, NATURAL_WEIGHT = 6.0, 4.0, 1.5, 3.0
MAX_COEFFICIENT_RMS, MAX_BIAS, MAX_MASS_MULTIPLE = 2., 1.3862943611198906, 2.
DOSES = (1.0, .5, .25)


def freeze(devices):
    old_lock = prior.REPORT / "protocol.json"
    old_plan = base.read(old_lock)
    status = base.read(prior.REPORT / "outcome.json")
    control = base.read(CONTROL / prior.MANIFEST)
    gate = base.read(CONTROL_REPORT / "admission.json")
    if (status["selected"] != prior.ROLES[1] or status["original_utility"] != "pass" or gate["admitted"]
            or not gate["native_parity"] or control["physical_parameters"] != PARAMETERS):
        raise ValueError("The rank-128 control or qualified predecessor changed")
    refs = (Path(__file__), Path(prior.__file__), Path(first.__file__), Path(anchors.__file__),
            Path(prior.evaluator.__file__), Path(prior.projected.__file__), old_lock, prior.REPORT / "outcome.json",
            prior.REPORT / "physical_axis_audit.json", CONTROL / prior.MANIFEST, CONTROL / first.INDEX,
            CONTROL / first.LAYOUT, CONTROL / "tokenizer.json", CONTROL / "overlay.json", TRAIN,
            Path("data/eval/cache/wiki_train.parquet"), CONTROL_REPORT / "admission.json",
            CONTROL_REPORT / "fresh_c4.jsonl", *(CONTROL_REPORT / "development" / f"{x}.jsonl" for x in shared.TASKS),
            shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
            first.accepted.GLOBAL / "teacher/fresh_c4.jsonl", prior.previous.body.SOURCE / "source.json",
            prior.previous.body.SOURCE / first.INDEX)
    plan = {
        "devices": list(map(str, devices)), "roles_in_admission_order": list(ROLES),
        "physical_parameters": PARAMETERS, "rank": 128, "output_fit": old_plan["output_fit"],
        "teacher_output_tail": old_plan["teacher_output_tail"],
        "train_source": str(TRAIN),
        "natural_context": NATURAL_CONTEXT, "natural_per_row_max": NATURAL_PER_ROW, "natural_max_windows": MAX_NATURAL,
        "fit_top_contexts_per_domain": TOP_CONTEXTS, "max_posterior_protected_rows": SELECTED_ROWS,
        "max_positive_logit_delta": MAX_POSITIVE_DELTA,
        "coefficient_penalty": FEATURE_PENALTY, "bias_penalty": BIAS_PENALTY, "natural_weight": NATURAL_WEIGHT,
        "maximum_coefficient_rms": MAX_COEFFICIENT_RMS, "maximum_bias_increase": MAX_BIAS,
        "maximum_tail_mass_multiple": MAX_MASS_MULTIPLE, "fit_native_doses": list(DOSES),
        "selection": "Evaluate both distinct frozen candidates on the same original development and fresh C4 gates. "
                     "Prefer an admitted candidate using only the original FIT inputs, then the admitted natural "
                     "candidate if needed. Open the independent language panels and original utility in that order, "
                     "for exactly one admitted candidate. Qualified rank256 is not an eligible arm.",
        "fit_method": "Each row takes the highest 24 exact-teacher posterior positions in each original FIT domain. "
                      "Square-root relative posterior weights are normalized separately by domain, which gives "
                      "equal-domain gains. Rank rows by conditional squared positive native logit miss times "
                      "fourth root of mean domain peak posterior. Protect the top 6,144 rows. Solve per-row "
                      "ridge correction to the existing BF16 residual features plus an intercept on this subset. "
                      "Use the original FIT covariance of the 128 rounded features to standardize the ridge.",
        "natural_method": "Scan the published WikiText-2 train split only, in source order. Each genuine target already "
                          "in the sealed tail contributes at most four windows per ID, and at most 128 windows "
                          "total, each up to 64 original prefix tokens in its training document. Add these rows as "
                          "eligible even if outside the original conditional subset and assign their known-gold "
                          "contexts three times the weight of one original domain. No original development labels, "
                          "text or forensic IDs are used to construct either candidate.",
        "normalization_guard": "Only coefficients and bias can change. Keep fitted coefficient correction RMS "
                               "below 2 in standardized FIT features and cap positive intercept at log(4). "
                               "Use the largest frozen scalar dose that raises mean native BF16 tail softmax mass "
                               "by at most 2x in each original FIT domain, measured against the full teacher partition.",
        "source_sha256": {str(path): shared.sha256(path) for path in refs},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The sealed rank-128 protocol changed")
    else:
        shared.save(lock, plan)
    return plan


def natural_windows(tokenizer, tail):
    inventory = {}
    windows = []
    for row in read_jsonl(TRAIN):
        if not row["id"].startswith("train-"):
            raise ValueError("Natural windows must come solely from the dedicated train split")
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
        for pos, target in enumerate(ids):
            if pos < 8 or target not in tail or inventory.get(target, 0) >= NATURAL_PER_ROW:
                continue
            windows.append({"document": row["id"], "position": pos, "target": target,
                            "ids": ids[max(0, pos - NATURAL_CONTEXT):pos]})
            inventory[target] = inventory.get(target, 0) + 1
            if len(windows) == MAX_NATURAL:
                return windows
    return windows


def tail_forward(head, hidden, coefficients, bias):
    dense = F.linear(hidden, head.weight)
    anchors = dense.index_select(-1, head.ancestors.flatten()).unflatten(-1, head.ancestors.shape)
    anchor = (anchors.float() * head.anchor_gains.float()).sum(-1)
    features = F.linear(hidden, head.basis)
    low = F.linear(features, coefficients)
    return features.float(), (low.float() + anchor + bias.float()).bfloat16().float()


def fit_data(head, states, tail_truth, normalizers):
    features, peak, probabilities, misses, logits = [], {}, {}, {}, {}
    for domain, values in states.items():
        observed = [tail_forward(head, h, head.coefficients, head.bias) for h in values.split(256)]
        feature, current = (torch.cat(seq) for seq in zip(*observed, strict=True))
        true = torch.cat([F.linear(h, tail_truth).float() for h in values.split(256)])
        posterior = true - normalizers[domain][:, None]
        high, positions = posterior.topk(TOP_CONTEXTS, dim=0)
        peak[domain] = positions.T.contiguous()
        probabilities[domain] = high.T.contiguous()
        misses[domain] = (true-current).gather(0, positions).T.clamp(0, MAX_POSITIVE_DELTA).contiguous()
        logits[domain] = (current - normalizers[domain][:, None]).exp().mean(0).sum()
        features.append(feature)
    covariance_mean = torch.cat(features).mean(0)
    centered = torch.cat(features) - covariance_mean
    covariance = centered.T @ centered / len(centered)
    covariance.diagonal().add_(.20 * covariance.diagonal().mean().item())
    factor = torch.linalg.cholesky(covariance)
    standardized = {key: torch.linalg.solve_triangular(factor, (value-covariance_mean).T, upper=False).T
                    for key, value in zip(states, features, strict=True)}
    return standardized, factor, covariance_mean, peak, probabilities, misses, logits


def capture_natural(model, head, tail, truth, windows, mean, factor):
    device = head.weight.device
    rows = {word: index for index, word in enumerate(tail)}
    features = torch.zeros((len(tail), NATURAL_PER_ROW, factor.size(0)), device=device)
    misses = torch.zeros((len(tail), NATURAL_PER_ROW), device=device)
    counts = torch.zeros(len(tail), device=device, dtype=torch.long)
    for start in range(0, len(windows), 32):
        subset = windows[start:start + 32]
        sequences = [x["ids"] for x in subset]
        width = max(map(len, sequences))
        ix = torch.arange(len(subset), device=device)
        tokens = torch.tensor([seq + [0] * (width-len(seq)) for seq in sequences], device=device)
        last = torch.tensor([len(seq)-1 for seq in sequences], device=device)
        hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state[ix, last]
        x, native = tail_forward(head, hidden, head.coefficients, head.bias)
        exact = F.linear(hidden, truth).float()
        for j, item in enumerate(subset):
            row = rows[item["target"]]
            slot = int(counts[row])
            features[row, slot] = x[j]
            misses[row, slot] = (exact[j, row] - native[j, row]).clamp(0, MAX_POSITIVE_DELTA)
            counts[row] += 1
    standardized = torch.linalg.solve_triangular(factor, (features - mean).flatten(0, 1).T, upper=False).T
    positions = torch.arange(NATURAL_PER_ROW, device=device)[None, :]
    weights = (positions < counts[:, None]).float() * NATURAL_WEIGHT / counts.clamp_min(1)[:, None]
    return standardized.reshape_as(features), misses, weights, counts


def solve(head, fit, natural=None):
    features, factor, mean, peaks, probabilities, misses, _ = fit
    row_weights = {domain: torch.softmax(.5 * p, dim=1) for domain, p in probabilities.items()}
    vulnerability = torch.stack([(w * misses[d].square()).sum(1) for d, w in row_weights.items()]).mean(0)
    peak_strength = torch.stack([p[:, 0] for p in probabilities.values()]).logsumexp(0)
    priority = vulnerability.log() + .25 * peak_strength
    selected = priority.argsort(descending=True, stable=True)[:SELECTED_ROWS]
    if natural is not None:
        selected = torch.cat((selected, natural[3].nonzero().flatten())).unique()
    width = head.basis.size(0)
    diagonal = torch.full((width + 1,), FEATURE_PENALTY, device=head.weight.device)
    diagonal[-1] = BIAS_PENALTY
    coef = torch.zeros_like(head.coefficients, dtype=torch.float32)
    bias = torch.zeros_like(head.bias, dtype=torch.float32)
    for rows in selected.split(192):
        x = [features[d][p[rows]] for d, p in peaks.items()]
        y = [misses[d][rows] for d in misses]
        w = [row_weights[d][rows] for d in row_weights]
        if natural is not None:
            x.append(natural[0][rows])
            y.append(natural[1][rows])
            w.append(natural[2][rows])
        design = torch.cat(x, dim=1)
        design = torch.cat((design, torch.ones_like(design[:, :, :1])), -1)
        weights = torch.cat(w, dim=1)
        target = torch.cat(y, dim=1)
        weighted = design * weights.unsqueeze(-1)
        gram = design.mT @ weighted + torch.diag(diagonal)
        rhs = (weighted.mT @ target.unsqueeze(-1))
        whitened = torch.linalg.solve(gram, rhs).squeeze(-1)
        direction = whitened[:, :width].contiguous()
        direction *= (MAX_COEFFICIENT_RMS / direction.norm(dim=1).clamp_min(1e-12)).clamp_max(1)[:, None]
        adjustment = torch.linalg.solve_triangular(factor.T.contiguous(), direction.T, upper=True).T
        coef[rows] = adjustment
        bias[rows] = (whitened[:, -1] - adjustment @ mean).clamp(0, MAX_BIAS)
    return coef, bias, len(selected)


def guard(parent, states, normalizers, fit, changes):
    coefficients, bias, count = changes
    baseline = fit[-1]
    witnesses = {}
    for dose in DOSES:
        new_coef = (parent.coefficients.float() + dose * coefficients).bfloat16()
        new_bias = (parent.bias.float() + dose * bias).bfloat16()
        ratios = {}
        for domain, frame in states.items():
            mass = 0.
            for h, z in zip(frame.split(256), normalizers[domain].split(256), strict=True):
                _, out = tail_forward(parent, h, new_coef, new_bias)
                mass += float((out - z[:, None]).exp().sum())
            ratios[domain] = mass / (len(frame) * float(baseline[domain]))
        witnesses[str(dose)] = ratios
        if max(ratios.values()) <= MAX_MASS_MULTIPLE:
            if new_coef.equal(parent.coefficients) and new_bias.equal(parent.bias):
                raise ValueError("The fitted intervention must change physical BF16 parameters")
            return new_coef, new_bias, {"protected_rows": count, "dose": dose, "tail_mass_ratios": witnesses}
    raise ValueError("No frozen dose preserved the FIT tail-mass ceiling")


def build(model, plan, tokenizer):
    start = perf_counter()
    parent = model.lm_head
    tail = plan["teacher_output_tail"]
    if (parent.basis.shape != (128, prior.WIDTH)
            or parent.logical_rows.argsort()[-prior.TAIL:].tolist() != tail):
        raise ValueError("Unexpected rank-128 control head or tail-layout order")
    states, gold = first.capture(model, plan["output_fit"])
    dense = prior.previous.teacher_output(parent.weight.device)
    _, normalizers = first.posterior(states, dense)
    truth = dense[tail]
    del dense
    fit = fit_data(parent, states, truth, normalizers)
    windows = natural_windows(tokenizer, set(tail))
    if not windows:
        raise ValueError("The sealed, genuinely separate train split must supply natural tail targets")
    shared.save(REPORT / "natural_fit_windows.json", windows)
    natural = capture_natural(model, parent, tail, truth, windows, fit[2], fit[1])
    witnesses = {}
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    for role, separate in zip(ROLES, (None, natural), strict=True):
        coefficients, bias, detail = guard(parent, states, normalizers, fit, solve(parent, fit, separate))
        values = prior.evaluator.fields(parent, parent.basis.detach(), coefficients, bias)
        cpu = {key: value.cpu().contiguous() for key, value in values.items()}
        with patch.multiple(prior.previous, OUT=OUT, PARAMETERS={r: PARAMETERS for r in ROLES}):
            witnesses[role] = prior.previous.export_or_check(CONTROL, role, cpu, widths) | detail
        print(role, "native BF16 package exported", witnesses[role], flush=True)
    tail_tensor = torch.tensor(tail, device=parent.weight.device)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "roles": witnesses,
        "archived_fit_positions": {d: len(x) for d, x in states.items()},
        "archived_fit_natural_tail_targets": {d: int(torch.isin(ids, tail_tensor).sum()) for d, ids in gold.items()},
        "natural_fit_windows": len(windows), "natural_fit_distinct_targets": len({w["target"] for w in windows}),
        "natural_fit_total_prefix_tokens": sum(len(w["ids"]) for w in windows),
        "natural_fit_windows_sha256": shared.sha256(REPORT / "natural_fit_windows.json"),
        "seconds": perf_counter() - start,
    })


@torch.inference_mode()
def run(plan, devices):
    done = REPORT / "outcome.json"
    if done.exists() and base.read(done)["finished"]:
        return
    tokenizer = Tokenizer.from_file(str(CONTROL / "tokenizer.json"))
    model = anchors.load(CONTROL, devices)
    scoring = base.read(shared.REPORT / "protocol.json")
    held = {}
    with shared.olmo_layer_rope(model):
        path = REPORT / "construction.json"
        if not path.exists():
            build(model, plan, tokenizer)
        construction = base.read(path)
        if (construction["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or any(construction["roles"][role]["manifest_sha256"] != shared.sha256(OUT / role / prior.MANIFEST)
                       for role in ROLES)):
            raise ValueError("A frozen native candidate changed")
        with patch.multiple(prior.previous, OUT=OUT, PARAMETERS={r: PARAMETERS for r in ROLES}):
            for role in ROLES:
                if not (REPORT / role / "admission.json").exists():
                    with prior.previous.installed(model, role, construction["roles"][role]), patch.object(prior.evaluator, "REPORT", REPORT):
                        prior.evaluator.native_development(model, role, tokenizer, scoring)
            chosen = next((r for r in ROLES if base.read(REPORT / r / "admission.json")["admitted"]), None)
            selection = REPORT / "selection.json"
            receipt = {"role": chosen, "admission_order": list(ROLES),
                       "receipt_hashes": {r: shared.sha256(REPORT / r / "admission.json") for r in ROLES}}
            if selection.exists() and base.read(selection) != receipt:
                raise ValueError("Native selection changed after independent access")
            if not selection.exists():
                shared.save(selection, receipt)
            if chosen:
                where = REPORT / chosen / "holdout.json"
                if not where.exists():
                    with prior.previous.installed(model, chosen, construction["roles"][chosen]), patch.object(shared, "REPORT", REPORT):
                        shared.save(where, shared.evaluate(model, tokenizer, scoring, chosen, "holdout"))
                held = base.read(where)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    paired = {}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        paired[task] = {role: shared.compare(CONTROL_REPORT / rel, REPORT / role / rel) for role in ROLES}
        paired[task]["natural_vs_posterior"] = shared.compare(REPORT / ROLES[0] / rel, REPORT / ROLES[1] / rel)
    shared.save(REPORT / "paired_development.json", paired)
    passed = len(held) == 3 and all(value["passes_2pct"] for value in held.values())
    utility = None
    if passed:
        with patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([chosen], devices)
        utility = base.read(REPORT / chosen / "original_utility/quality_gate_decisions.json")[chosen]["qualification"]
    shared.save(done, {"selected": chosen, "independent_pass": passed, "original_utility": utility, "finished": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "run"])
    parser.add_argument("--devices", nargs=2, default=(5, 6), type=int)
    args = parser.parse_args()
    if set(args.devices) != {5, 6}:
        parser.error("Use the allocated GPU 5/6 pair")
    REPORT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in args.devices]
    plan = freeze(devices)
    if args.stage == "run":
        with ExitStack() as stack:
            for gpu in sorted(args.devices):
                lease = stack.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)
