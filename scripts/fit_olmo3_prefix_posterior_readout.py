"""Fit a budgeted common-vocabulary linear writeback for prefix-weighted teachers."""

import argparse
import fcntl
import math
import statistics
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from scripts import olmo3_prefix_posterior_transfer as exp
from scripts.ifeval_run import sha, verify, write_json

LOCK = exp.REPORT / "fit_protocol.json"
OUT = exp.REPORT / "construction.json"
ROW_LIMIT = .025


def freeze():
    source = exp.freeze()
    if LOCK.exists():
        p = exp.prior.read(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    paths = [Path(__file__), exp.LOCK, Path(exp.__file__), Path(exp.physical.__file__)]
    tokens = {}
    for r, spec in source["sources"].items():
        path = Path(spec["path"]) / "tokenizer.json"
        paths.append(path)
        tokens[r] = Tokenizer.from_file(str(path))
    size = tokens["mixed"].get_vocab_size(with_added_tokens=True)
    aliases = [i for i in range(size)
               if len({tokenizer.id_to_token(i) for tokenizer in tokens.values()}) > 1]
    for row in exp.prior.read(exp.CASES):
        if set(row["input_ids"] + row["actions"]).intersection(aliases):
            raise ValueError("The frozen path includes a token whose semantics differ by expert")
    p = {"pins": {str(path): sha(path) for path in paths}, "unsupported_alias_ids": aliases,
         "relative_row_limit": ROW_LIMIT, "global_relative_head_limit": exp.MAX_RELATIVE_DOSE,
         "position_rule": "Use first 8 positions, every 8th after that, and the final 4. All preceding "
                          "observed actions are used in teacher likelihood accumulation even when the "
                          "corresponding position does not enter ridge fitting.",
         "solver": "Common-state weighted ridge on centered clipped log-probability differences. A "
                   "union of the top 48 tokens from all three models and the actual recorded next token "
                   "receives the residual; other delta targets are zero. Give each question equal "
                   "weight independent of length and number of distinct branches. The common BF16 "
                   "readout dose is limited by either arm's unit-dose target, 0.2% globally and 2.5% "
                   "per row. Fit ignores all monitor prefixes, scores and outcomes."}
    write_json(LOCK, p)
    return p


def load_tapes(source, stack):
    tapes = {}
    for role in exp.ROLE_NAMES:
        tape, receipt = exp.tape_paths(role)
        doc = exp.prior.read(receipt)
        verify(exp.LOCK, doc["protocol_sha256"])
        verify(tape, doc["tape_sha256"])
        if doc["role"] != role or doc["prefixes"] != source["full_prefix_replays_per_checkpoint"]:
            raise ValueError("Incorrect capture role or missing prefix")
        tapes[role] = stack.enter_context(safe_open(tape, framework="pt", device="cpu"))
    return tapes


def kept_positions(length, device):
    choices = sorted(set(range(min(8, length))) | set(range(8, length, 8)) |
                     set(range(max(0, length - 4), length)))
    return torch.tensor(choices, device=device)


def log_probabilities(logits, invalid):
    p = logits.float()
    p[:, invalid] = -torch.inf
    return p.log_softmax(1)


def path_targets(row, tapes, invalid, device):
    name = row["path_id"]
    a, t, old = [log_probabilities(tapes[r].get_tensor(f"{name}.logits").to(device), invalid)
                 for r in exp.ROLE_NAMES]
    actions = torch.tensor(row["actions"], device=device)
    if len(a) != len(actions) + 1 or t.shape != a.shape or old.shape != a.shape:
        raise ValueError("Logit tape changes the ordered prefix coverage")
    prob = exp.PRIORS[row["domain"]]
    pa, pt = exp.prefix_posterior(a, t, actions, prob)
    rows = kept_positions(len(a), device)
    a, t, old = a[rows], t[rows], old[rows]
    targets = {
        "posterior": exp.mix(a, t, pa[rows, None], pt[rows, None]),
        "static": exp.mix(a, t, math.log(prob), math.log(1 - prob)),
    }
    h = tapes["mixed"].get_tensor(f"{name}.hidden").to(device)[rows]
    support = torch.zeros(old.shape, dtype=torch.bool, device=device)
    for logp in (a, t, old):
        support.scatter_(1, logp.topk(exp.TOP, dim=1).indices, True)
    labels = torch.cat((actions, actions.new_tensor([-1])))[rows]
    real = labels.ne(-1)
    support[torch.arange(len(rows), device=device)[real], labels[real]] = True
    return h, old, targets, labels, support, pa.exp()


def residual(target, old, selected):
    delta = torch.where(selected, target - old, 0.0)
    prop = torch.where(selected, old.exp(), 0.)
    shift = (prop * delta).sum(1, keepdim=True) / prop.sum(1, keepdim=True).clamp_min(1e-12)
    return torch.where(selected, (delta - shift).clamp(-exp.CLIP, exp.CLIP), 0.)


def fit_tables(cases, tapes, invalid, device):
    fit = [row for row in cases if row["cohort"] == "fit"]
    paths_per_question = Counter(row["case_id"] for row in fit)
    hidden, weights = [], []
    residuals = {role: [] for role in exp.FITTED}
    for row in fit:
        h, original, targets, _, mask, _ = path_targets(row, tapes, invalid, device)
        hidden.append(h)
        weights.append(torch.full((len(h),), 1 / (paths_per_question[row["case_id"]] * len(h)), device=device))
        for role, target in targets.items():
            residuals[role].append(residual(target, original, mask))
    return torch.cat(hidden), torch.cat(weights), {r: torch.cat(table) for r, table in residuals.items()}


def linear_fit(hidden, weights, residuals):
    active = torch.zeros(residuals[exp.FITTED[0]].shape[1], dtype=torch.bool, device=hidden.device)
    for target in residuals.values():
        active |= target.ne(0).any(0)
    normalized = (weights / weights.mean()).sqrt()[:, None].double()
    x = hidden.double() * normalized
    gram = x @ x.T
    ridge = exp.RIDGE * gram.diag().mean()
    gram.diagonal().add_(ridge)
    inverse_design = torch.cholesky_solve(x, torch.linalg.cholesky(gram))
    proposed = {}
    for role in exp.FITTED:
        y = residuals[role][:, active].double() * normalized
        proposed[role] = y.T @ inverse_design
    return active, proposed, float(ridge)


def row_bound(proposed, original):
    limits = original.norm(dim=1, keepdim=True) * ROW_LIMIT
    return proposed * (limits / proposed.norm(dim=1, keepdim=True).clamp_min(1e-30)).clamp_max(1.0)


def rounded_dose(original, delta, scale):
    rounded = (original + scale * delta).bfloat16()
    dose = float((rounded.double() - original).square().sum())
    return rounded, dose


def match_dose(original, delta, target):
    low, high = 0.0, 1.0
    for _ in range(24):
        scale = (low + high) / 2
        _, dose = rounded_dose(original, delta, scale)
        if dose <= target:
            low = scale
        else:
            high = scale
    rounded, dose = rounded_dose(original, delta, low)
    return rounded, dose, low


@torch.inference_mode()
def construct(p, gpu):
    source = exp.freeze()
    if OUT.exists():
        receipt = exp.prior.read(OUT)
        verify(LOCK, receipt["fit_protocol_sha256"])
        for model in receipt["artifacts"].values():
            for filename, digest in model["shards"].items():
                verify(Path(model["path"]) / filename, digest)
        return
    torch.cuda.set_device(gpu)
    torch.use_deterministic_algorithms(True)
    device = torch.device(f"cuda:{gpu}")
    invalid = torch.tensor(p["unsupported_alias_ids"], device=device, dtype=torch.long)
    cases = exp.prior.read(exp.CASES)
    with ExitStack() as stack:
        lease = stack.enter_context((exp.WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        tapes = load_tapes(source, stack)
        original = exp.base.reference.Checkpoint(stack, source["sources"]["mixed"])
        original_head = original.tensor(exp.READOUT)
        hidden, weights, targets = fit_tables(cases, tapes, invalid, device)
        active, proposed, ridge = linear_fit(hidden, weights, targets)
        active_cpu = active.cpu()
        original_rows = original_head[active_cpu].to(device).double()
        total_original = sum(float(t.double().square().sum()) for t in original_head.split(4096))
        steps = {role: row_bound(proposed[role], original_rows) for role in exp.FITTED}
        unscaled = {role: rounded_dose(original_rows, steps[role], 1.0)[1] for role in exp.FITTED}
        target = min(total_original * exp.MAX_RELATIVE_DOSE ** 2, *unscaled.values())
        if target <= 0:
            raise ValueError("BF16 erased the available writeback on a comparison arm")
        models, fit = {}, {}
        for role, delta in steps.items():
            values, dose, scale = match_dose(original_rows, delta, target)
            changed = values.view(torch.int16) != original_rows.bfloat16().view(torch.int16)
            fit[role] = {"scale": scale, "squared_dose": dose, "unit_solve_dose": unscaled[role],
                         "relative_head_norm": math.sqrt(dose / total_original),
                         "changed_weight_coordinates": int(changed.sum()),
                         "changed_rows": int(changed.any(dim=1).sum()),
                         "max_actual_relative_row_norm": float(
                             ((values.double() - original_rows).norm(dim=1)
                              / original_rows.norm(dim=1).clamp_min(1e-20)).max())}
            edited = original_head.clone()
            edited[active_cpu] = values.cpu()
            model = exp.physical.write_model(original, {exp.READOUT: edited},
                                             Path(source["sources"]["mixed"]["path"]),
                                             f"prefix_{role}_readout", source["parameters"])
            models[role] = model
        receipts = {r: sha(exp.tape_paths(r)[1]) for r in exp.ROLE_NAMES}
    result = {"fit_protocol_sha256": sha(LOCK), "data_protocol_sha256": sha(exp.LOCK), "tapes": receipts,
              "artifacts": models, "fit_positions": len(hidden), "eligible_readout_rows": int(active.sum()),
              "ridge": ridge, "matched_target_squared_dose": target, "physical_fit": fit}
    write_json(OUT, result)
    for role, spec in models.items():
        write_json(exp.REPORT / f"{role}_model_receipt.json", {"construction_sha256": sha(OUT),
                   "model": {k: spec[k] for k in ("path", "shards")}, "parameters": spec["parameters"]})
    print({"fitted_state_count": len(hidden), "ridge": ridge, "physical": fit}, flush=True)


def kl(target, measured):
    support = target.isfinite()
    diff = torch.where(support, target - measured, 0.)
    return (target.exp() * diff).sum(1)


@torch.inference_mode()
def audit(p, gpu):
    source = exp.freeze()
    result = exp.prior.read(OUT)
    verify(LOCK, result["fit_protocol_sha256"])
    torch.cuda.set_device(gpu)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(f"cuda:{gpu}")
    invalid = torch.tensor(p["unsupported_alias_ids"], device=device, dtype=torch.long)
    records, responsibilities = [], []
    archive = exp.prior.read(exp.CASES)
    with ExitStack() as stack:
        lease = stack.enter_context((exp.WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        tapes = load_tapes(source, stack)
        endpoints = result["artifacts"] | {"mixed": source["sources"]["mixed"]}
        heads = {}
        for role, model in endpoints.items():
            store = exp.base.reference.Checkpoint(stack, model)
            heads[role] = store.tensor(exp.READOUT).to(device)
        for row in archive:
            name = row["path_id"]
            _, old, targets, labels, _, posterior = path_targets(row, tapes, invalid, device)
            h_full = tapes["mixed"].get_tensor(f"{name}.hidden").to(device)
            idx = kept_positions(len(h_full), device)
            live = labels.ne(-1)
            baseline_raw = tapes["mixed"].get_tensor(f"{name}.logits").to(device)
            metrics, max_drift = {}, None
            for role, weight in heads.items():
                raw = torch.nn.functional.linear(h_full, weight)
                if role == "mixed":
                    max_drift = float((raw.float() - baseline_raw.float()).abs().max())
                log = log_probabilities(raw[idx], invalid)
                selected = log[live].gather(1, labels[live, None]).squeeze(1)
                metrics[role] = {"kl_to_prefix_posterior": float(kl(targets["posterior"], log).mean()),
                                 "kl_to_constant_prior": float(kl(targets["static"], log).mean()),
                                 "recorded_action_nll": float(-selected.mean()),
                                 "recorded_action_positions": int(live.sum()),
                                 "same_top_as_old": int(log.argmax(1).eq(old.argmax(1)).sum())}
            responsibilities.append({"path": name, "case": row["case_id"], "domain": row["domain"],
                                     "cohort": row["cohort"], "origins": row["origins"],
                                     "prior_anchor": exp.PRIORS[row["domain"]],
                                     "anchor_posterior_at_checkpoints": {
                                         str(int(i)): float(posterior[pos])
                                         for pos, i in enumerate(idx) if int(i) in (0, 8, 32, 64, 96, 128)
                                     },
                                     "terminal_anchor_posterior": float(posterior[-1])})
            records.append({"path": name, "case": row["case_id"], "domain": row["domain"], "cohort": row["cohort"],
                            "roles": metrics, "max_native_tape_logit_delta": max_drift})

    reports = {}
    keys = ("kl_to_prefix_posterior", "kl_to_constant_prior", "recorded_action_nll")
    for cohort in exp.ACTION_LIMITS:
        reports[cohort] = {}
        for domain in exp.DOMAIN_NAMES:
            rows = [r for r in records if r["cohort"] == cohort and r["domain"] == domain]
            ids = sorted({r["case"] for r in rows})
            reports[cohort][domain] = {arm: {k: statistics.mean(
                statistics.mean(r["roles"][arm][k] for r in rows if r["case"] == case) for case in ids)
                for k in keys} for arm in ("mixed", *exp.FITTED)}
    write_json(exp.REPORT / "native_prefix_audit.json", {"fit_protocol_sha256": sha(LOCK),
               "construction_sha256": sha(OUT), "groups": reports,
               "maximum_native_tape_recompute_delta": max(r["max_native_tape_logit_delta"] for r in records),
               "rows": records, "expert_responsibilities": responsibilities})
    print(reports, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze")
    for action in ("fit", "audit"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    plan = freeze()
    if args.action == "fit":
        construct(plan, args.gpu)
    elif args.action == "audit":
        audit(plan, args.gpu)
