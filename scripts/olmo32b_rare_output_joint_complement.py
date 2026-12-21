"""Jointly fit exact output references and a fixed, smaller shared residual basis."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_rare_output_row_exchange as reference
import torch

anchors, witnesses, first = reference.anchors, reference.witnesses, reference.first
base, shared = first.base, first.shared
common = reference.reference.common
REPORT = anchors.REPORT / "joint_anchor_complement"
OUT = anchors.OUT / "joint_anchor_complement"
ROLES = ("sequential_gains", "joint_complement_gains")
RANK = (7 * common.RANK) // 8
STEPS = 16


def freeze(devices):
    lock = REPORT / "protocol.json"
    chosen = list(map(str, devices))
    if lock.exists():
        plan = base.read(lock)
        if plan["devices"] != chosen:
            raise ValueError("Unexpected change of frozen score devices")
        for path, digest in plan["source_sha256"].items():
            if shared.sha256(Path(path)) != digest:
                raise ValueError(f"Frozen dependency changed: {path}")
        return plan
    old, _ = anchors.freeze()
    accepted = first.base.read(common.OUT / common.ROLE / first.accepted.MANIFEST)
    compressed = len(old["tail"])
    width = common.WIDTH
    removed = (common.RANK - RANK) * (width + compressed)
    refs = {
        "qualified_rank1732": common.REPORT / common.ROLE,
        "old_253": anchors.REPORT / "transferred_input_ancestors",
        "risk_row_exchange": reference.REPORT / reference.ROLES[0],
        "robust_peak_trial": anchors.REPORT / "robust_peak_response/conditional_robust",
    }
    paths = {Path(__file__), Path(reference.__file__), Path(common.__file__), Path(anchors.__file__),
             Path(first.__file__), Path(first.multi.__file__), Path(witnesses.__file__), Path(shared.__file__),
             Path(reference.reference.__file__), Path(__file__).with_name("score_olmo32b_vocab_branch_general.py"),
             first.PARENT / first.accepted.MANIFEST, first.PARENT / "tokenizer.json",
             witnesses.PARENT / first.accepted.MANIFEST,
             anchors.REPORT / "protocol.json", shared.REPORT / "protocol.json",
             first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
             common.OUT / common.ROLE / first.accepted.MANIFEST, common.REPORT / common.ROLE / "holdout.json",
             common.REPORT / common.ROLE / "original_utility" / "protocol.json"}
    for folder in refs.values():
        paths |= {folder / "development" / f"{task}.jsonl" for task in shared.TASKS}
        paths.add(folder / "fresh_c4.jsonl")
    plan = {
        "source_sha256": {str(source): shared.sha256(source) for source in sorted(paths)},
        "devices": chosen, "roles": list(ROLES), "rank": RANK, "qualified_reference_rank": common.RANK,
        "parameters_freed": removed, "parameters": accepted["physical_parameters"] - removed,
        "tail": old["tail"], "fit": old["fit"], "check": old["check"], "natural_fit_inputs": 8192,
        "expected_fit_hidden": 8188, "new_natural_inputs": 0, "synthetic_inputs": 0,
        "target_budget": "Keep floor(7/8 * 1732) shared directions. Reserve the demonstrated broad shared "
                         "reconstruction while removing one eighth of the previously qualified shared factors. "
                         "Both arms use exactly the same realized BF16 basis, original tokens and exact references.",
        "sequential_control": "Hold the original gains fitted against the whole teacher row and build the same "
                              "weighted common PCA used by the 1732 baseline. Solve coefficients in that basis.",
        "conditional_fit": "Subtract the projection onto the common rounded BF16 basis from each exact anchor "
                           "weight and each true teacher row in the common whitened metric. With the same kept "
                           "four anchors, fit their four nonnegative gains on these orthogonal components, "
                           "starting from the old gains, using 16 bounded coordinate sweeps in [0,1]. "
                           "Refit the residual coefficients against the rounded basis. Accept a changed row "
                           "only if its realized BF16 coefficient and gain reconstruction do not increase "
                           "this row's regularized whitening-metric squared error; otherwise retain the first arm.",
        "gain_sweeps": STEPS,
        "bias": "Both heads independently match original mean probability mass under the same old FIT state "
                "distribution after the gain and coefficient fits.",
        "independent_check": "Reuse earlier CHECK states only descriptively. Reveal no evaluated text and add "
                             "no calibration. Compare posterior-weighted logit error and maximum per-row posterior "
                             "in this real check across the complete tail and on states with native p>=0.001.",
        "references": {name: str(folder) for name, folder in refs.items()}, "gates": old["gate"],
        "continuation": "Original PG-19/C4 development and existing globally de-duplicated 96 C4 all qualify "
                        "before opening the three original independent holdouts. Original utility only "
                        "after all three holdouts. No keyed historical real targets are used to fit.",
    }
    if compressed != 8192 or RANK != 1515 or removed != 2_888_704:
        raise ValueError("The intended same-count structural budget changed")
    shared.save(lock, plan)
    return plan


def project(rows, basis, gram):
    flat = rows.reshape(-1, rows.shape[-1])
    coordinates = torch.cholesky_solve((flat @ basis.T).T, gram).T
    coordinates = coordinates.reshape(*rows.shape[:-1], basis.shape[0])
    return coordinates, rows - coordinates @ basis


def joint_compensate(old, true, factor, basis, control):
    projected = basis.float() @ factor
    gram = torch.linalg.cholesky(projected @ projected.T)
    gains, coeff, before, after, accepted = [], [], [], [], []
    for truth, physical, first_gain, first_coeff in zip(
            true.split(512), old.ancestors.split(512), old.anchor_gains.split(512),
            control.split(512), strict=True):
        whitened_truth = truth.float() @ factor
        references = (old.weight[physical].flatten(0, 1).float() @ factor).reshape(len(truth), 4, -1)
        _, true_perp = project(whitened_truth, projected, gram)
        _, refs_perp = project(references, projected, gram)
        change = first.multi.fit_gains(true_perp, refs_perp, first_gain.float(), sweeps=STEPS)
        candidate_residual = whitened_truth - (references * change.float()[:, :, None]).sum(1)
        alternative, _ = project(candidate_residual, projected, gram)
        alternative = alternative.bfloat16().contiguous()
        alternative_error = (candidate_residual - alternative.float() @ projected).square().sum(-1)
        base_residual = whitened_truth - (references * first_gain.float()[:, :, None]).sum(1)
        base_error = (base_residual - first_coeff.float() @ projected).square().sum(-1)
        better = alternative_error <= base_error
        gains.append(torch.where(better[:, None], change, first_gain))
        coeff.append(torch.where(better[:, None], alternative, first_coeff))
        before.append(base_error)
        after.append(torch.where(better, alternative_error, base_error))
        accepted.append(better)
    return tuple(torch.cat(items) for items in (gains, coeff, before, after, accepted))


def untouched_native_check(model, checked, heads, tail):
    output = {}
    for domain, states in checked.items():
        peaks, rows = [], {name: [] for name in heads}
        for h in states.split(256):
            exact = model.lm_head(h).float()
            target = exact[:, tail]
            peaks.append((target - exact.logsumexp(-1, keepdim=True)).exp())
            for role, head in heads.items():
                rows[role].append((target - head(h).float()[:, tail]).abs())
        probability = torch.cat(peaks)
        max_p, max_idx = probability.max(0)
        event = probability >= 0.001
        output[domain] = {"states": len(states), "events_p_ge_0.001": int(event.sum()), "arms": {}}
        for role, list_of_errors in rows.items():
            difference = torch.cat(list_of_errors)
            selected = difference.gather(0, max_idx[None, :]).flatten()
            output[domain]["arms"][role] = {
                "mean_abs_error": float(difference.mean()),
                "posterior_weighted_abs_error": float((difference * probability).sum() / probability.sum()),
                "posterior_weighted_row_peak_abs_error": float((selected * max_p).sum() / max_p.sum()),
                "high_p_abs_error": float(difference[event].mean()) if event.any() else None,
            }
    print("Independent natural high posterior responses", output, flush=True)
    return output


def build(plan, model, device):
    start = monotonic()
    manifest = base.read(first.PARENT / first.accepted.MANIFEST)
    old = witnesses.stored_head(witnesses.PARENT, device)
    tail = torch.tensor(plan["tail"], device=device)
    if not old.logical_rows.argsort()[-len(tail):].equal(tail):
        raise ValueError("The compressed row support changed")
    frames, _ = first.capture(model, plan["fit"])
    if sum(map(len, frames.values())) != plan["expected_fit_hidden"]:
        raise ValueError("Changed real calibration footprint")
    _, z = first.posterior(frames, model.lm_head.weight)
    truth = model.lm_head.weight[tail]
    factor = torch.linalg.cholesky(anchors.metric(frames))
    compact0 = (old.weight[old.ancestors].float() * old.anchor_gains.float()[:, :, None]).sum(1)
    whitened = (truth.float() - compact0) @ factor
    with patch.object(common, "RANK", RANK):
        basis, coefficients, base_stats = common.global_factors(whitened, factor)
    del whitened, compact0
    new_gains, joint, before, after, accepted = joint_compensate(old, truth, factor, basis, coefficients)
    new_stats = {
        "old_gain_values_changed": int(new_gains.ne(old.anchor_gains).sum()),
        "old_gain_rows_changed": int(new_gains.ne(old.anchor_gains).any(1).sum()),
        "accepted_lower_or_equal_bf16_rows": int(accepted.sum()),
        "reference_residual_sum": float(before.sum()), "joint_residual_sum": float(after.sum()),
        "reference_error_quantiles": torch.quantile(before, torch.tensor([0.5, .9, .95, .99], device=device)).tolist(),
        "joint_error_quantiles": torch.quantile(after, torch.tensor([0.5, .9, .95, .99], device=device)).tolist(),
        "mean_abs_gain_change": float((new_gains.float() - old.anchor_gains.float()).abs().mean()),
    }
    if not (after <= before).all():
        raise ValueError("Repartition cannot raise the frozen whitened metric after rounding")
    heads = {}
    evidence = {}
    for role, gains, coef in zip(ROLES, (old.anchor_gains, new_gains), (coefficients, joint), strict=True):
        tensors = {"lm_head.weight": old.weight.detach(), "lm_head.basis": basis, "lm_head.coefficients": coef,
                   "lm_head.anchor_gains": gains, "lm_head.bias": torch.zeros_like(old.bias)}
        head = anchors.AnchoredReadout(tensors, old.logical_rows, old.ancestors)
        recorded = anchors.moments(frames, z, truth, head)
        tensors["lm_head.bias"] = first.correction(recorded)[first.ROLES[1]]
        installed = manifest["physical_parameters"] - model.lm_head.weight.numel() + sum(t.numel() for t in tensors.values())
        if installed != plan["parameters"] or any(t.dtype != torch.bfloat16 or not t.isfinite().all() for t in tensors.values()):
            raise ValueError("Wrong weight count or invalid BF16 layer")
        with patch.object(first, "OUT", OUT):
            files = first.export(role, manifest, tensors, torch.cat((old.logical_rows, old.ancestors.flatten())).int(), installed)
        heads[role] = witnesses.stored_head(OUT / role, device)
        if (not heads[role].basis.equal(basis) or not heads[role].weight.equal(old.weight)
                or not heads[role].ancestors.equal(old.ancestors) or not heads[role].logical_rows.equal(old.logical_rows)):
            raise ValueError("One or more of the shared, exact quantities did not survive native reload")
        evidence[role] = {"manifest": files, "parameters": installed,
                          "tensor_bytes": sum(p.stat().st_size for p in (OUT / role).glob("*.safetensors")),
                          "probability_alignment": first.mass_summary(recorded, {"bias": tensors["lm_head.bias"]})}
        print("Persisted BF16 joint-complement checkpoint", role, installed, files, flush=True)
        del recorded
    del frames
    check, _ = first.capture(model, plan["check"])
    evidence_check = untouched_native_check(model, check, heads, tail)
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                "roles": evidence, "baseline_weight_metric": base_stats, "joint_gain_comparison": new_stats,
                "natural_check": evidence_check, "seconds_after_model_load": monotonic() - start})
    print("Actual same-budget complementary fit", new_stats, flush=True)


@torch.inference_mode()
def run(plan, devices):
    with patch.object(first.multi, "ROLE", "static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    qualified = []
    with shared.olmo_layer_rope(model):
        if not (REPORT / "construction.json").exists():
            build(plan, model, devices[0])
        built = base.read(REPORT / "construction.json")
        if built["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("Wrong comparison protocol after physical materialization")
        for role in ROLES:
            folder = OUT / role
            if built["roles"][role]["manifest"]["manifest_sha256"] != shared.sha256(folder / first.accepted.MANIFEST):
                raise ValueError("Changed immutable BF16 package")
            path = REPORT / role
            path.mkdir(exist_ok=True)
            model.set_output_embeddings(witnesses.stored_head(folder, devices[0]))
            if sum(v.numel() for v in model.parameters()) != plan["parameters"]:
                raise ValueError("Native parameter count differs")
            gc.collect()
            torch.cuda.empty_cache()
            with patch.object(first, "REPORT", REPORT):
                first.score(model, role, plan)
            with patch.object(reference.reference, "REPORT", REPORT):
                reference.reference.score_comparisons(plan, role)
            if base.read(path / "admission.json")["admitted"]:
                holdout = base.read(path / "holdout.json")
                if len(holdout) == 3 and all(value["passes_2pct"] for value in holdout.values()):
                    qualified.append(role)
    paired = {}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        paired[task] = shared.compare(REPORT / ROLES[0] / rel, REPORT / ROLES[1] / rel)
    shared.save(REPORT / "paired_results.json", {"joint_vs_sequential": paired, "utility_admitted": qualified})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if qualified:
        with patch.multiple(reference, REPORT=REPORT, OUT=OUT):
            reference.utility(qualified, devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--devices", nargs=2, type=int, default=(1, 3))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Two distinct GPUs are required")
    devices = [torch.device(f"cuda:{i}") for i in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        fcntl.flock(stack.enter_context((REPORT / "run.lock").open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(devices)
        print("Frozen joint anchor complement", shared.sha256(REPORT / "protocol.json"), flush=True)
        if args.stage == "run":
            for index in sorted(args.devices):
                lease = stack.enter_context((base.ROOT.parent / f"cuda{index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(args.devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)


if __name__ == "__main__":
    main()
