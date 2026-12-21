"""Exchange a fixed number of exact and compressed output rows without changing rank."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_rare_output_hybrid_basis as reference
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

anchors, witnesses, first = reference.anchors, reference.witnesses, reference.first
base, shared = first.base, first.shared
REPORT = anchors.REPORT / "risk_row_exchange"
OUT = anchors.OUT / "risk_row_exchange"
ROLES = ("risk_restored", "exposure_matched_random")
EXCHANGES, PEAKS, STRATUM, SEED = 256, 8, 256, 8419032


def freeze(devices):
    path = REPORT / "protocol.json"
    chosen = [str(device) for device in devices]
    if path.exists():
        plan = base.read(path)
        if plan["devices"] != chosen:
            raise ValueError("Unexpected change of scoring devices")
        for source, digest in plan["source_sha256"].items():
            if shared.sha256(Path(source)) != digest:
                raise ValueError(f"Frozen input changed: {source}")
        return plan
    inherited, _ = anchors.freeze()
    prior = base.read(witnesses.PARENT / first.accepted.MANIFEST)
    template = base.read(first.PARENT / first.accepted.MANIFEST)
    old = anchors.REPORT / "transferred_input_ancestors"
    utility = Path(__file__).with_name("score_olmo32b_vocab_branch_general.py")
    paths = {Path(__file__), Path(reference.__file__), Path(first.__file__),
             Path(anchors.__file__), Path(witnesses.__file__), Path(shared.__file__),
             Path(first.multi.__file__), first.PARENT / first.accepted.MANIFEST,
             first.PARENT / "tokenizer.json", witnesses.PARENT / first.accepted.MANIFEST,
             anchors.REPORT / "protocol.json", shared.REPORT / "protocol.json",
             first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
             Path(first.accepted.refit.__code__.co_filename), utility,
             old / "fresh_c4.jsonl", *(old / "development" / f"{task}.jsonl" for task in shared.TASKS)}
    refs = {
        "global253_same_budget": old,
        "qualified_static_435173": first.accepted.REPORT / "static_refit",
        "qualified_global_441020": reference.common.REPORT / reference.common.ROLE,
    }
    for folder in refs.values():
        paths |= {folder / "development" / f"{task}.jsonl" for task in shared.TASKS}
        paths.add(folder / "fresh_c4.jsonl")
    paths.add(Path(first.PARENT / "embedding_indices.safetensors"))
    plan = {
        "source_sha256": {str(source): shared.sha256(source) for source in sorted(paths)},
        "devices": chosen, "roles": list(ROLES), "parameters": prior["physical_parameters"],
        "original_rare_ids": inherited["tail"], "target_exchanges_per_arm": EXCHANGES,
        "rank": inherited["rank"], "fit": inherited["fit"], "fit_input_tokens": 8192,
        "fit_causal_positions": 8188, "new_calibration_tokens": 0, "synthetic_tokens": 0,
        "input_tail_ids_count": len(template["tail_ids"]),
        "eligible_payments": "Intersect original input-compacted ordinary IDs and output-exact IDs. "
                             "Exclude all tokenizer added symbols, actual FIT labels, and every reference ID "
                             "used by any existing input or output tail row.",
        "approximation": "Keep the exact persisted rank-253 basis. For each prospective payment row use its "
                         "four input ancestor IDs, original regularized-covariance nonnegative gain fit, "
                         "BF16-basis least squares, and original equal-domain probability-mass offset. "
                         "Unswapped rows preserve their physical slots, factors, gains, and offsets.",
        "risk": "At each native FIT state, let p be complete-head posterior for this row and d be the candidate "
                "BF16 logit minus exact BF16 logit. Expected one-row KL = log1p(p*expm1(d))-p*d. "
                "For each domain take its eight worst positions and average; take the maximum of the two "
                "domain averages. Add 0.5 * max_FIT(p) * centered ridge-whitened BF16 weight residual "
                "squared norm. The fixed second term adds curvature-weighted protection under ordinary "
                "hidden variation, with the same risk formula for both sides. Stable logical-ID ties.",
        "restoration": "Restore highest-risk 256 old compressed rows. Keep a common set of the 256 lowest-risk "
                       "payment rows in both candidates. Random control samples equally many restored rows "
                       "from each stratum of 256 consecutive IDs ranked by average FIT posterior, excluding "
                       "all selected risk rows. If a stratum is exhausted, randomized nearest strata fill "
                       "the fixed count. Pair control restorations to the risk arm by exposure rank.",
        "peak_positions_per_domain": PEAKS, "posterior_control_stratum_size": STRATUM, "random_seed": SEED,
        "references": {name: str(folder) for name, folder in refs.items()},
        "gates": inherited["gate"],
        "continuation": "Keep the original hard admission. Native development and frozen clean C4 must pass "
                        "before the three independent text holdouts, and all three must pass before utility. "
                        "The previous 40 forensic targets are excluded from all construction inputs.",
    }
    if len(inherited["tail"]) != 8192 or prior["physical_parameters"] != inherited["parameters"]:
        raise ValueError("The expected fixed output checkpoint changed")
    preflight = REPORT / "preflight_failed_protocol.json"
    if preflight.is_file():
        plan["preflight_recovery"] = {"previous_protocol_sha256": shared.sha256(preflight),
                                      "change": "Validate paid-row references against the actual old exact "
                                                "row boundary, not vocabulary size minus payment pool length. "
                                                "No row selection, fitting objective, or evaluation changed."}
    shared.save(path, plan)
    return plan


def eligible_rows(plan, old, target_ids, device):
    manifest = base.read(first.PARENT / first.accepted.MANIFEST)
    original_input = load_file(first.PARENT / "embedding_indices.safetensors", device=str(device))
    input_physical = torch.cat((original_input["parents"].reshape(-1), original_input["extra"].reshape(-1))).long()
    input_ancestors = original_input["layout"].argsort()[input_physical].unique()
    output_ancestors = old.logical_rows.argsort()[old.ancestors.unique()]
    specials = [row["id"] for row in base.read(first.PARENT / "tokenizer.json")["added_tokens"]]
    excluded = torch.cat((input_ancestors, output_ancestors, *target_ids.values(),
                          torch.tensor(specials, device=device, dtype=torch.long))).unique()
    eligible = torch.tensor(manifest["tail_ids"], device=device, dtype=torch.long).sort().values
    eligible = eligible[(old.logical_rows[eligible] < len(old.weight)) & ~torch.isin(eligible, excluded)]
    input_rows = torch.cat((original_input["parents"][:, None], original_input["extra"]), -1).long()
    edge = original_input["layout"].numel() - len(input_rows)
    compact = original_input["layout"][eligible].long() - edge
    if int(compact.min()) < 0 or int(compact.max()) >= len(input_rows):
        raise ValueError("Payment rows must have four compact-input references")
    inherited = old.logical_rows[original_input["layout"].argsort()[input_rows[compact]]]
    if int(inherited.min()) < 0 or int(inherited.max()) >= len(old.weight):
        raise ValueError("Eligible payment uses an old compressed output as an anchor")
    return eligible, inherited, excluded


def geometry(weight, old, tail, eligible, inherited, factor):
    projected = old.basis.float() @ factor
    solve = torch.linalg.cholesky(projected @ projected.T)
    result = {}
    for name, ids in (("old_tail", tail), ("payment", eligible)):
        ancestry = old.ancestors if name == "old_tail" else inherited
        gains, coefficients, losses = [], [], []
        for row, ancestors, logical in zip(torch.arange(len(ids), device=ids.device).split(1024),
                                           ancestry.split(1024), ids.split(1024), strict=True):
            exact = weight[logical].float() @ factor
            referenced = (old.weight[ancestors].flatten(0, 1).float() @ factor).reshape(len(row), 4, -1)
            if name == "old_tail":
                gain = old.anchor_gains[row]
                coefficient = old.coefficients[row]
            else:
                gain = first.multi.fit_gains(exact, referenced, torch.zeros(ancestors.shape, device=ids.device))
            residual = exact - (referenced * gain.float().unsqueeze(-1)).sum(1)
            if name == "payment":
                coefficient = torch.cholesky_solve((residual @ projected.T).T, solve).T.bfloat16().contiguous()
            error = (residual - coefficient.float() @ projected).square().sum(-1)
            gains.append(gain)
            coefficients.append(coefficient)
            losses.append(error)
        result[name] = (ancestry, torch.cat(gains), torch.cat(coefficients), torch.cat(losses))
    return result


def observed_logits(states, weight, old, sets, geo):
    by_domain = {}
    dense_ids = old.logical_rows.argsort()[:len(old.weight)]
    for domain, value in states.items():
        exact = {name: [] for name in sets}
        raw = {name: [] for name in sets}
        normalizers = []
        for batch in value.split(256):
            full = F.linear(batch, weight).float()
            dense = F.linear(batch, old.weight).float()
            features = F.linear(batch, old.basis)
            normalizers.append(full.logsumexp(-1))
            for name, ids in sets.items():
                ancestors, gain, coefficient, _ = geo[name]
                reference_value = dense[:, ancestors]
                if not torch.isfinite(gain).all() or len(dense_ids) != dense.shape[-1]:
                    raise ValueError("Invalid fixed anchors or BF16 gains")
                exact[name].append(full[:, ids])
                combined = F.linear(features, coefficient).float() + (reference_value * gain.float()).sum(-1)
                raw[name].append(combined)
        by_domain[domain] = ({name: torch.cat(exact[name]) for name in sets},
                             {name: torch.cat(raw[name]) for name in sets}, torch.cat(normalizers))
        print("Training-native peak rows", domain, len(value), flush=True)
    return by_domain


def summarize_risk(observed, geo, old):
    moments = [(exact["payment"], raw["payment"].bfloat16().float(), z)
               for exact, raw, z in observed.values()]
    payment_bias = first.correction(moments)[first.ROLES[1]]
    result = {}
    for name, entry in geo.items():
        bias = old.bias if name == "old_tail" else payment_bias
        peaks, mean_parent, max_parent = [], [], []
        for exact, raw, normalizer in observed.values():
            probability = (exact[name] - normalizer[:, None]).exp()
            delta = (raw[name] + bias.float()).bfloat16().float() - exact[name]
            # logaddexp stays finite for a severely inflated approximate row.
            log_p = exact[name] - normalizer[:, None]
            cost = (torch.logaddexp(torch.log1p(-probability), log_p + delta) - probability * delta).clamp_min(0)
            peaks.append(cost.topk(PEAKS, dim=0).values.mean(0))
            mean_parent.append(probability.mean(0))
            max_parent.append(probability.amax(0))
        static = 0.5 * torch.stack(max_parent).amax(0) * entry[3]
        measured = torch.stack(peaks).amax(0)
        result[name] = {"risk": measured + static, "peak_kl": measured, "weighted_residual": static,
                        "fit_average_probability": torch.stack(mean_parent).mean(0),
                        "bias": bias}
        if any(not s.isfinite().all() for s in result[name].values()):
            raise ValueError("Nonfinite FIT risks or paid-row offsets")
    return result


def matched_random(tied_risk_rows, posterior):
    order = posterior.argsort(stable=True).cpu()
    selected = set(tied_risk_rows.cpu().tolist())
    rng = torch.Generator().manual_seed(SEED)
    rest, shortages = [], []
    for i, chunk in enumerate(order.split(STRATUM)):
        available = [j for j in chunk.tolist() if j not in selected]
        need = len(chunk) - len(available)
        shuffled = [available[j] for j in torch.randperm(len(available), generator=rng).tolist()]
        rest.extend(shuffled[:need])
        shortages.extend([i] * max(0, need - len(shuffled)))
    unused = set(order.tolist()) - selected - set(rest)
    rows = {row: pos for pos, row in enumerate(order.tolist())}
    for stratum in shortages:
        pool = sorted(unused)
        pool = [pool[i] for i in torch.randperm(len(pool), generator=rng).tolist()]
        nearest = min(pool, key=lambda row: abs(rows[row] // STRATUM - stratum))
        rest.append(nearest)
        unused.remove(nearest)
    return torch.tensor(rest, device=posterior.device, dtype=torch.long)


def export_swaps(plan, model, old, tail, selected, paid, paid_rows, geometry_paid, bias, role):
    weight = model.lm_head.weight
    old_ids = tail[selected]
    new_ids = paid[paid_rows]
    n_exact = len(old.weight)
    removed_slots = old.logical_rows[new_ids]
    if torch.isin(old.ancestors, removed_slots).any() or torch.isin(geometry_paid[0][paid_rows], removed_slots).any():
        raise ValueError("A swap would remove a reference row")
    layout = old.logical_rows.clone()
    layout[new_ids] = n_exact + selected
    layout[old_ids] = removed_slots
    fitted = {name: getattr(old, name).detach().clone()
              for name in ("weight", "coefficients", "bias", "anchor_gains")}
    ancestry = old.ancestors.clone()
    fitted["weight"][removed_slots] = weight[old_ids]
    for key, value in zip(("anchor_gains", "coefficients", "bias"), (*geometry_paid[1:3], bias), strict=True):
        fitted[key][selected] = value[paid_rows]
    ancestry[selected] = geometry_paid[0][paid_rows]
    fitted["basis"] = old.basis.detach()
    output = {f"lm_head.{name}": tensor for name, tensor in fitted.items()}
    manifest = base.read(first.PARENT / first.accepted.MANIFEST)
    installed = manifest["physical_parameters"] - weight.numel() + sum(t.numel() for t in output.values())
    if installed != plan["parameters"] or not layout.sort().values.equal(torch.arange(len(layout), device=weight.device)):
        raise ValueError("Wrong physical budget or logical ID permutation")
    with patch.object(first, "OUT", OUT):
        receipt = first.export(role, manifest, output, torch.cat((layout, ancestry.flatten())).int(), installed)
    unpacked = witnesses.stored_head(OUT / role, weight.device)
    if (not unpacked.weight[removed_slots].equal(weight[old_ids])
            or not unpacked.logical_rows[new_ids].equal(n_exact + selected)
            or not unpacked.logical_rows[old_ids].equal(removed_slots)
            or not unpacked.basis.equal(old.basis)):
        raise ValueError("Native BF16 restore/replacement did not survive independent reload")
    exact_other = torch.ones(n_exact, device=weight.device, dtype=torch.bool)
    exact_other[removed_slots] = False
    tail_other = torch.ones(len(tail), device=weight.device, dtype=torch.bool)
    tail_other[selected] = False
    if (not unpacked.weight[exact_other].equal(old.weight[exact_other])
            or any(not getattr(unpacked, name)[tail_other].equal(getattr(old, name)[tail_other])
                   for name in ("coefficients", "anchor_gains", "bias", "ancestors"))):
        raise ValueError("An unswapped BF16 row changed")
    return {"parameters": installed, "manifest": receipt, "restored_exact_ids": old_ids.tolist(),
            "new_compact_ids": new_ids.tolist(), "unchanged_exact_row_count": int(exact_other.sum()),
            "unchanged_compact_row_count": int(tail_other.sum()),
            "tensor_file_bytes": sum(f.stat().st_size for f in (OUT / role).glob("*.safetensors")),
            "directory_file_bytes": sum(f.stat().st_size for f in (OUT / role).iterdir() if f.is_file())}


def build(plan, model, device):
    started = monotonic()
    old = witnesses.stored_head(witnesses.PARENT, device)
    tail = torch.tensor(plan["original_rare_ids"], device=device)
    if not tail.equal(old.logical_rows.argsort()[-len(tail):]):
        raise ValueError("Tail IDs failed the original physical manifest")
    states, ids = first.capture(model, plan["fit"])
    if sum(map(len, states.values())) != plan["fit_causal_positions"]:
        raise ValueError("Unexpected FIT input footprint")
    eligible, inherited, excluded = eligible_rows(plan, old, ids, device)
    if len(eligible) < EXCHANGES:
        raise ValueError("Insufficient exact output rows with four eligible original ancestors")
    print("Eligible original exact payment rows", len(eligible), flush=True)
    factor = torch.linalg.cholesky(anchors.metric(states))
    geo = geometry(model.lm_head.weight, old, tail, eligible, inherited, factor)
    observed = observed_logits(states, model.lm_head.weight, old, {"old_tail": tail, "payment": eligible}, geo)
    risks = summarize_risk(observed, geo, old)
    del observed, states, ids
    fit_post = risks["old_tail"]["fit_average_probability"]
    target = risks["old_tail"]["risk"].argsort(descending=True, stable=True)[:EXCHANGES]
    control = matched_random(target, fit_post)
    paid = risks["payment"]["risk"].argsort(stable=True)[:EXCHANGES]
    if len(control.unique()) != EXCHANGES or torch.isin(target, control).any() or torch.isin(eligible[paid], excluded).any():
        raise ValueError("Matched independent restoration or eligible payment pool changed")
    selection = {name: region.to("cpu").tolist() for name, region in
                 (("old_rare_ids", tail), ("all_eligible_payment_ids", eligible),
                  ("selected_risk_ids", tail[target]), ("matched_random_ids", tail[control]),
                  ("common_paid_ids", eligible[paid]))}
    selection["scores"] = {
        name: {key: value.cpu().tolist() for key, value in record.items() if key != "bias"}
        for name, record in risks.items()
    }
    shared.save(REPORT / "fit_selection.json", selection)
    evidence = {}
    for role, chosen in zip(ROLES, (target, control), strict=True):
        aligned = chosen[fit_post[chosen].argsort(stable=True)]
        saved = export_swaps(plan, model, old, tail, aligned, eligible, paid, geo["payment"],
                             risks["payment"]["bias"], role)
        saved["fit_summary"] = {
            "target_mean_post": float(fit_post[chosen].mean()),
            "target_mean_peak_kl": float(risks["old_tail"]["peak_kl"][chosen].mean()),
            "target_mean_whitened_risk": float(risks["old_tail"]["weighted_residual"][chosen].mean()),
            "paid_mean_risk": float(risks["payment"]["risk"][paid].mean()),
        }
        evidence[role] = saved
        print("Exact same-count physical row exchange", role, saved["fit_summary"], flush=True)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "selection_sha256": shared.sha256(REPORT / "fit_selection.json"),
        "eligible_rows": len(eligible), "excluded_rows": len(excluded), "roles": evidence,
        "seconds_after_model_load": monotonic() - started})


def score(plan, model, devices):
    qualified = []
    built = base.read(REPORT / "construction.json")
    if (built["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
            or built["selection_sha256"] != shared.sha256(REPORT / "fit_selection.json")):
        raise ValueError("Wrong frozen fit selection or export")
    for role in ROLES:
        path = OUT / role
        if built["roles"][role]["manifest"]["manifest_sha256"] != shared.sha256(path / first.accepted.MANIFEST):
            raise ValueError("Physical manifest changed before scoring")
        role_report = REPORT / role
        role_report.mkdir(exist_ok=True)
        model.set_output_embeddings(witnesses.stored_head(path, devices[0]))
        if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
            raise ValueError("Model did not reload the exact frozen physical count")
        gc.collect()
        torch.cuda.empty_cache()
        with patch.object(first, "REPORT", REPORT):
            first.score(model, role, plan)
        with patch.object(reference, "REPORT", REPORT):
            reference.score_comparisons(plan, role)
        if base.read(role_report / "admission.json")["admitted"]:
            held = base.read(role_report / "holdout.json")
            if held and all(item["passes_2pct"] for item in held.values()):
                qualified.append(role)
    direct = {}
    for task in (*shared.TASKS, "fresh_c4"):
        relative = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        direct[task] = shared.compare(REPORT / ROLES[1] / relative, REPORT / ROLES[0] / relative)
    shared.save(REPORT / "matched_exchanges.json", {"paired_risk_vs_random": direct, "utility_admitted": qualified})
    return qualified


def utility(qualified, devices):
    import score_olmo32b_vocab_branch_general as original

    for role in qualified:
        result = REPORT / role / "original_utility"
        result.mkdir(exist_ok=True)
        with patch.multiple(original, REPORT=result, RAW=OUT / role / "original_utility_rows",
                            FOLDER=OUT / role, ROLE=role, load_bundle=anchors.load):
            original.run([str(d) for d in devices])


@torch.inference_mode()
def run(plan, devices):
    with patch.object(first.multi, "ROLE", "static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    with shared.olmo_layer_rope(model):
        if not (REPORT / "construction.json").exists():
            build(plan, model, devices[0])
        qualified = score(plan, model, devices)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if qualified:
        utility(qualified, devices)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--devices", nargs=2, type=int, default=(1, 3))
    options = cli.parse_args()
    if len(set(options.devices)) != 2:
        cli.error("Two distinct CUDA devices are required")
    devices = [torch.device(f"cuda:{index}") for index in options.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        session = stack.enter_context((REPORT / "run.lock").open("a"))
        fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(devices)
        print("Frozen row exchanges", shared.sha256(REPORT / "protocol.json"), flush=True)
        if options.stage == "run":
            for index in sorted(options.devices):
                lease = stack.enter_context((base.ROOT.parent / f"cuda{index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)


if __name__ == "__main__":
    main()
