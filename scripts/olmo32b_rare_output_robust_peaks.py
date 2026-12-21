"""Protect worst observed readout responses without changing rank or row support."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_rare_output_row_exchange as baseline
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

anchors, witnesses, first = baseline.anchors, baseline.witnesses, baseline.first
base, shared = first.base, first.shared
REPORT = anchors.REPORT / "robust_peak_response"
OUT = anchors.OUT / "robust_peak_response"
ROLES = ("conditional_robust", "exposure_permuted")
FIT = (("Gloss:", "\nMeaning:", 0), ("Tag:", "\nRelated tag:", 1))
CHECK = (("Field:", "\nValue:", 0),)
HIGH_P, EXTREME = 4, 2
SEED, STRATUM = 58712048, 256
RMS_LIMIT = 0.65
MAX_DOMAIN_KL_CHANGE, MAX_99TH_DENOMINATOR = 0.00005, 0.001
ROUNDS = 4


def freeze(devices):
    lock = REPORT / "protocol.json"
    if lock.exists():
        plan = base.read(lock)
        if plan["devices"] != list(map(str, devices)):
            raise ValueError("Unexpected scoring devices")
        for source, digest in plan["source_sha256"].items():
            if shared.sha256(Path(source)) != digest:
                raise ValueError(f"Frozen source changed {source}")
        return plan
    prior, _ = anchors.freeze()
    stored = base.read(witnesses.PARENT / first.accepted.MANIFEST)
    refs = {
        "global253_same_budget": anchors.REPORT / "transferred_input_ancestors",
        "old_copy_witness": witnesses.REPORT / witnesses.ROLES[0],
        "small_spectral_hybrid": baseline.reference.REPORT / baseline.reference.ROLES[0],
    }
    files = {Path(__file__), Path(baseline.__file__), Path(witnesses.__file__), Path(first.__file__),
             Path(anchors.__file__), Path(shared.__file__), Path(first.multi.__file__),
             Path(baseline.reference.__file__), anchors.REPORT / "protocol.json",
             witnesses.PARENT / first.accepted.MANIFEST, first.PARENT / first.accepted.MANIFEST,
             first.PARENT / "tokenizer.json", shared.REPORT / "protocol.json",
             first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
             Path(__file__).with_name("score_olmo32b_vocab_branch_general.py")}
    for folder in refs.values():
        files |= {folder/"development"/f"{task}.jsonl" for task in shared.TASKS}
        files.add(folder/"fresh_c4.jsonl")
    plan = {
        "source_sha256": {str(f): shared.sha256(f) for f in sorted(files)},
        "devices": list(map(str, devices)), "roles": list(ROLES), "parameters": stored["physical_parameters"],
        "rank": prior["rank"], "tail": prior["tail"], "natural_fit": prior["fit"], "natural_check": prior["check"],
        "fit_input_real_tokens": 8192, "check_input_real_tokens": 8192, "new_real_tokens": 0,
        "template_fit": [list(s) for s in FIT], "template_check": [list(s) for s in CHECK],
        "template_rendering": "Concatenate exact template fragment IDs with the strongest or second strongest "
                              "existing exact ancestor ID. Do not feed the target ID. Skip any prompt whose fixed "
                              "fragments introduce the target. All prompts use the actual BF16 body.",
        "witness_weights": "For each original FIT domain give 1/8 of total pre-robust weight to the four native "
                           "positions with largest posterior, and 1/8 to the two largest signed discrepancies "
                           "of each sign combined. The two non-copy template families get 1/4 each. Within each "
                           "family weight by 0.1 + 0.9 sqrt(min(p/0.001,1)), normalize, and omit invalid contexts.",
        "solver": "Clip the teacher-minus-prior BF16 logit target to ±12. Use the original centered BF16-feature "
                  "covariance with quarter trace ridge for minimum ordinary perturbation. Four dual ridge "
                  "solves with diagonal 0.2 times the weighted Gram diagonal mean. After each solve, weight "
                  "by squared absolute remaining witness error clipped to [0.25,4] in squared-logit units. "
                  "Apply rowwise projected RMS cap in the analytic metric, center the actual BF16 displacement "
                  "with the existing bias, and use original fit to match prior probability mass with a ±1 "
                  "native BF16 bias adjustment. Same norm and same calibration for the exposure-permuted control.",
        "training_peak_picks_per_sign": EXTREME, "training_posterior_picks": HIGH_P,
        "iterations": ROUNDS, "rms_limit": RMS_LIMIT, "seed": SEED,
        "permutation_posterior_stratum": STRATUM,
        "ordinary_guard": {"max_each_domain_mean_delta_full_teacher_kl": MAX_DOMAIN_KL_CHANGE,
                           "max_each_domain_non_target_abs_log_partition_shift_p99": MAX_99TH_DENOMINATOR,
                           "scope": "Independent existing Wiki/PG training CHECK text, never used for fit."},
        "references": {name: str(root) for name, root in refs.items()},
        "gates": prior["gate"],
        "continuation": "Ordinary independent training CHECK, original development two-domain and frozen "
                        "clean C4, then all three original independent holdouts before utility. The 40 "
                        "forensic development targets enter no part of construction, guard, or scoring selection.",
    }
    if len(plan["tail"]) != 8192 or plan["rank"] != 253 or prior["parameters"] != plan["parameters"]:
        raise ValueError("Unexpected previously frozen head support")
    shared.save(lock, plan)
    return plan


def posteriors(logits, full, tail):
    normalizer = full.logsumexp(-1)
    truth = full.index_select(-1, tail)
    probability = (truth - normalizer[:, None]).exp()
    return probability, truth - logits.index_select(-1, tail), normalizer


def natural_witnesses(model, old, frames, tail):
    families, exposures, normalizers = [], [], {}
    for domain, h in frames.items():
        p, error, features, z = [], [], [], []
        for batch in h.split(256):
            probability, residue, normalizer = posteriors(old(batch).float(), model.lm_head(batch).float(), tail)
            p.append(probability)
            error.append(residue)
            z.append(normalizer)
            features.append(F.linear(batch, old.basis).float())
        p, residual, features = torch.cat(p).T, torch.cat(error).T, torch.cat(features)
        exposures.append(p.mean(1))
        normalizers[domain] = torch.cat(z)
        i = p.topk(HIGH_P, dim=1).indices
        far = torch.cat((residual.topk(EXTREME, dim=1).indices,
                         (-residual).topk(EXTREME, dim=1).indices), 1)
        for indices in (i, far):
            families.append((features[indices], residual.gather(1, indices), p.gather(1, indices), 0.125))
        print("FIT native responses", domain, len(h), flush=True)
    return families, torch.stack(exposures).mean(0), normalizers


def synthetic(model, heads, old, tail, tokenizer, templates):
    exact_ids = old.logical_rows.argsort()[:len(old.weight)]
    ranking = old.anchor_gains.float().argsort(dim=1, descending=True, stable=True)
    fits, summaries = [], []
    for left, right, priority in templates:
        device = tail.device
        fragments = [torch.tensor(tokenizer.encode(s, add_special_tokens=False).ids, device=device, dtype=torch.long)
                     for s in (left, right)]
        valid = ~torch.isin(tail, torch.cat(fragments))
        rows = torch.where(valid)[0]
        hint = exact_ids[old.ancestors[rows, ranking[rows, priority]]]
        inputs = torch.cat((fragments[0].expand(len(rows), -1), hint[:, None],
                            fragments[1].expand(len(rows), -1)), 1)
        if (inputs == tail[rows, None]).any():
            raise ValueError("A withheld target ID accidentally entered a synthetic input")
        feature = torch.zeros((len(tail), 1, old.basis.shape[0]), device=device)
        residual = torch.zeros((len(tail), 1), device=device)
        posterior = torch.zeros_like(residual)
        estimates = {name: torch.zeros(len(tail), device=device) for name in heads}
        for selected, tokens in zip(rows.split(128), inputs.split(128), strict=True):
            h = model.model(input_ids=tokens, use_cache=False).last_hidden_state[:, -1]
            if h.dtype != torch.bfloat16:
                raise ValueError("Peak prompts must use native BF16 hidden states")
            full = model.lm_head(h).float()
            y = tail[selected, None]
            true = full.gather(1, y)
            posterior[selected] = (true - full.logsumexp(-1, keepdim=True)).exp()
            feature[selected, 0] = F.linear(h, old.basis).float()
            for name, head in heads.items():
                displacement = (true - head(h).gather(1, y).float()).flatten()
                estimates[name][selected] = displacement
                if name == "prior":
                    residual[selected, 0] = displacement
        fits.append((feature, residual, posterior, 0.25))
        high = valid & (posterior[:, 0] >= 0.001)
        summary = {"template": [left, right, priority], "prompts": len(rows),
                   "positions_per_prompt": inputs.shape[1], "input_tokens": inputs.numel(),
                   "true_p_at_least_0.001": int(high.sum()), "true_p_at_least_0.01": int((posterior >= 0.01).sum()),
                   "arms": {}}
        for name, item in estimates.items():
            p = posterior[valid, 0]
            summary["arms"][name] = {
                "mean_abs_logit_error": float(item[valid].abs().mean()),
                "p_weighted_abs_logit_error": float((item[valid].abs() * p).sum() / p.sum()),
                "p_at_least_0.001_mean_abs_logit_error": float(item[high].abs().mean()) if high.any() else None,
            }
        summaries.append(summary)
        print("Non-copy template", summary, flush=True)
    return fits, summaries


def robust_update(families, mean, matrix):
    ordinary = torch.linalg.cholesky(matrix)
    blocks, target, base_weight = [], [], []
    for feature, response, p, total in families:
        mask = (p > 0).float()
        weights = (0.1 + 0.9 * (p / 0.001).clamp_max(1).sqrt()) * mask
        weights = total * weights / weights.sum(1, keepdim=True).clamp_min(1e-20)
        blocks.append(feature - mean)
        target.append(response.clamp(-12, 12))
        base_weight.append(weights)
    features, target, initial_weight = torch.cat(blocks, 1), torch.cat(target, 1), torch.cat(base_weight, 1)
    result, terminal = [], []
    for x, y, prior_weight in zip(features.split(512), target.split(512), initial_weight.split(512), strict=True):
        z = torch.linalg.solve_triangular(ordinary, x.flatten(0, 1).T.contiguous(),
                                         upper=False).T.reshape_as(x)
        weight = prior_weight
        for _ in range(ROUNDS):
            amplitude = weight.sqrt()
            design = z * amplitude[:, :, None]
            gram = design @ design.mT
            scale = (gram.diagonal(dim1=-2, dim2=-1).mean(1) * 0.2).clamp_min(1e-8)
            gram.diagonal(dim1=-2, dim2=-1).add_(scale[:, None])
            multipliers = torch.linalg.solve(gram, (amplitude * y).unsqueeze(-1))
            delta = (design.mT @ multipliers).squeeze(-1)
            delta *= (RMS_LIMIT / delta.norm(dim=1).clamp_min(1e-12)).clamp_max(1)[:, None]
            error = y - (z @ delta[:, :, None]).squeeze(-1)
            weight = prior_weight * error.square().clamp(0.25, 4.0)
        terminal.append(((error.square() * prior_weight).sum(1), (y.square() * prior_weight).sum(1)))
        result.append(torch.linalg.solve_triangular(ordinary.T.contiguous(), delta.T.contiguous(), upper=True).T)
    displacement = torch.cat(result)
    return displacement, {"weighted_capped_before": float(torch.cat([item[1] for item in terminal]).mean()),
                          "weighted_capped_after_fp32": float(torch.cat([item[0] for item in terminal]).mean())}


def matched_control(update, exposure, covariance):
    canonical = exposure.argsort(stable=True)
    replacement = torch.empty_like(canonical)
    for lo, rows in enumerate(canonical.split(STRATUM)):
        perm = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SEED + lo)).to(rows.device)
        shuffled = rows[perm]
        replacement[shuffled] = shuffled.roll(1)
    dose = witnesses.row_norm(update, covariance)
    return update[replacement] * (dose / dose[replacement].clamp_min(1e-12))[:, None]


def guard(model, heads, frames, targets, tail):
    scores = {role: {} for role in ROLES}
    for domain, value in frames.items():
        by_role = {role: ([], []) for role in ROLES}
        for h, gold in zip(value.split(256), targets[domain].split(256), strict=True):
            full = model.lm_head(h).float()
            origin = heads["prior"](h).float()
            z = origin.logsumexp(-1)
            old = origin[:, tail]
            q = (old - z[:, None]).exp()
            p = (full[:, tail] - full.logsumexp(-1, keepdim=True)).exp()
            nonhit = ~torch.isin(gold, tail)
            for role in ROLES:
                drift = heads[role](h).float()[:, tail] - old
                shift = torch.log1p((q * drift.expm1()).sum(1))
                kl = shift - (p * drift).sum(1)
                by_role[role][0].append(kl)
                by_role[role][1].append(shift[nonhit])
        for role, pair in by_role.items():
            kl, ordinary = map(torch.cat, pair)
            mean = float(kl.mean())
            maximum = float(ordinary.abs().quantile(0.99))
            passes = mean <= MAX_DOMAIN_KL_CHANGE and maximum <= MAX_99TH_DENOMINATOR
            scores[role][domain] = {"causal_positions": len(kl), "non_hit_targets": len(ordinary),
                                     "mean_teacher_kl_change_nats": mean,
                                     "nonhit_abs_log_partition_shift_p99": maximum, "passes": passes}
    return {"domains": scores, "pass_by_role": {role: all(row["passes"] for row in scores[role].values())
                                                for role in ROLES}}


def build(plan, model, device):
    started = monotonic()
    old = witnesses.stored_head(witnesses.PARENT, device)
    tail = torch.tensor(plan["tail"], device=device)
    if not old.logical_rows.argsort()[-len(tail):].equal(tail):
        raise ValueError("Unexpected old compressed IDs")
    tokenizer = Tokenizer.from_file(str(first.PARENT / "tokenizer.json"))
    fit, _ = first.capture(model, plan["natural_fit"])
    mean, matrix = witnesses.compute_gram(fit, old.basis)
    training, exposure, normalizers = natural_witnesses(model, old, fit, tail)
    templates, fit_summary = synthetic(model, {"prior": old}, old, tail, tokenizer, plan["template_fit"])
    update, estimates = robust_update(training + templates, mean, matrix)
    del training, templates
    target_mass = witnesses.log_mass(old, fit, normalizers, tail)
    control = matched_control(update, exposure, matrix)
    parent = base.read(first.PARENT / first.accepted.MANIFEST)
    source = {name: getattr(old, name).detach() for name in ("weight", "basis", "anchor_gains")}
    evidence, heads = {}, {"prior": old}
    for role, displacement in zip(ROLES, (update, control), strict=True):
        coeff = (old.coefficients.float() + displacement).bfloat16()
        actual = coeff.float() - old.coefficients.float()
        bias = (old.bias.float() - actual @ mean).bfloat16()
        weights = {"lm_head." + name: tensor for name, tensor in
                   (source | {"coefficients": coeff, "bias": bias}).items()}
        head = anchors.AnchoredReadout(weights, old.logical_rows, old.ancestors)
        mass = (target_mass - witnesses.log_mass(head, fit, normalizers, tail)).clamp(-1, 1)
        head.bias.copy_((head.bias.float() + mass).bfloat16())
        installed = parent["physical_parameters"] - model.lm_head.weight.numel() + sum(p.numel() for p in head.parameters())
        if installed != plan["parameters"] or not head.bias.isfinite().all() or not coeff.isfinite().all():
            raise ValueError("Wrong BF16 parameter count or nonfinite coefficient fit")
        with patch.object(first, "OUT", OUT):
            receipt = first.export(role, parent, weights, torch.cat((old.logical_rows, old.ancestors.flatten())).int(), installed)
        heads[role] = witnesses.stored_head(OUT / role, device)
        if any(not getattr(heads[role], key).equal(getattr(old, key))
               for key in ("weight", "basis", "anchor_gains", "ancestors", "logical_rows")):
            raise ValueError("The locked basis, exact rows or references changed on reload")
        dose = witnesses.row_norm(actual, matrix)
        evidence[role] = {"manifest": receipt, "physical_count": installed, "mean_rms_after_bf16": float(dose.mean()),
                          "max_rms_after_bf16": float(dose.max()), "mean_abs_mass_offset": float(mass.abs().mean()),
                          "stored_tensor_bytes": sum(p.stat().st_size for p in (OUT / role).glob("*.safetensors"))}
    del fit
    checked, targets = first.capture(model, plan["natural_check"])
    ordinary = guard(model, heads, checked, targets, tail)
    shared.save(REPORT / "ordinary_guard.json", ordinary)
    print("Independent natural ordinary guard", ordinary, flush=True)
    _, check = synthetic(model, heads, old, tail, tokenizer, plan["template_check"])
    result = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "roles": evidence,
              "solve": estimates, "fit_noncopy": fit_summary, "check_noncopy": check,
              "ordinary_guard_sha256": shared.sha256(REPORT / "ordinary_guard.json"),
              "build_plus_independent_probes_seconds": monotonic() - started}
    shared.save(REPORT / "construction.json", result)
    print("BF16 peak protection artifacts", evidence, flush=True)


@torch.inference_mode()
def run(plan, devices):
    with patch.object(first.multi, "ROLE", "static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    qualified = []
    with shared.olmo_layer_rope(model):
        receipt = REPORT / "construction.json"
        if not receipt.exists():
            build(plan, model, devices[0])
        built, ordinary = base.read(receipt), base.read(REPORT / "ordinary_guard.json")
        if (built["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or built["ordinary_guard_sha256"] != shared.sha256(REPORT / "ordinary_guard.json")):
            raise ValueError("Unexpected physical receipt or ordinary CHECK")
        for role in ROLES:
            if not ordinary["pass_by_role"][role]:
                continue
            if built["roles"][role]["manifest"]["manifest_sha256"] != shared.sha256(OUT / role / first.accepted.MANIFEST):
                raise ValueError("The native output artifact differs from its checkpoint")
            path = REPORT / role
            path.mkdir(exist_ok=True)
            model.set_output_embeddings(witnesses.stored_head(OUT / role, devices[0]))
            if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
                raise ValueError("Native model physical count differs after reloading")
            gc.collect()
            torch.cuda.empty_cache()
            with patch.object(first, "REPORT", REPORT):
                first.score(model, role, plan)
            with patch.object(baseline.reference, "REPORT", REPORT):
                baseline.reference.score_comparisons(plan, role)
            if base.read(path / "admission.json")["admitted"]:
                held = base.read(path / "holdout.json")
                if held and all(item["passes_2pct"] for item in held.values()):
                    qualified.append(role)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    direct = {}
    if all(ordinary["pass_by_role"].values()):
        for task in (*shared.TASKS, "fresh_c4"):
            relative = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
            direct[task] = shared.compare(REPORT / ROLES[1] / relative, REPORT / ROLES[0] / relative)
    shared.save(REPORT / "paired_results.json", {"conditional_vs_control": direct, "utility_admitted": qualified})
    if qualified:
        with patch.multiple(baseline, REPORT=REPORT, OUT=OUT):
            baseline.utility(qualified, devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--devices", nargs=2, type=int, default=(1, 3))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Two distinct CUDA devices are required")
    devices = [torch.device(f"cuda:{i}") for i in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        fcntl.flock(locks.enter_context((REPORT / "run.lock").open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(devices)
        print("Frozen robust peak response", shared.sha256(REPORT/"protocol.json"), flush=True)
        if args.stage == "run":
            for index in sorted(args.devices):
                lease = locks.enter_context((base.ROOT.parent / f"cuda{index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(args.devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)


if __name__ == "__main__":
    main()
