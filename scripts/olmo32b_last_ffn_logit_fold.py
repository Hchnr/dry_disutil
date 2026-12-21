"""Fold deleted final SwiGLU channels against the output distribution on archived training windows."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

import olmo32b_exact_shared_output_rows as rows
import olmo32b_last_ffn_archive_fold as archived
import olmo32b_rank128_c4_low_data as c4
from audit_olmo32b_rank_role_exchange import exact, verified_checkpoint


base, shared, first, anchors, prior = rows.base, rows.shared, rows.first, rows.anchors, rows.prior
REPORT = rows.REPORT.with_name("last_ffn_logit_fold256")
OUT = rows.OUT.with_name(REPORT.name)
ROLE = "rank128_last_ffn_logit_fold256"
PARENT = rows.OUT / rows.ROLE
MANIFEST = rows.MANIFEST
DEPTH, DROP, DONORS, BASIS, TOP = 63, 256, 512, 48, 127
SAVE = DROP * 3 * 5120
TARGET = rows.TARGET - SAVE
SALT = "olmo32b-final-ffn-logit-fold256-archived-training-v1"
STEPS = 48
DOMAIN_NLL_BOUND, DOCUMENT_NLL_BOUND, KL_BOUND = 0.00035, 0.003, 0.00015


def select_windows():
    used = base.read(c4.REPORT / "natural_fit_windows.json")
    prior_windows = base.read(archived.REPORT / "protocol.json")["windows"]
    used = [*used, *(r for ws in prior_windows.values() for r in ws if r["domain"] == "c4_train")]
    documents = {r.get("document", r.get("id")) for r in used}
    hosts = {r["host"] for r in used}
    windows = {"fit": [], "check": []}
    choices = sorted(base.read(c4.SOURCE), key=lambda r: hashlib.sha256(
        f"{SALT}/{r['document']}/{r['position']}".encode()).digest())
    for split in windows:
        for r in choices:
            document = r["document"]
            if document in documents or r["host"] in hosts or len(r["ids"]) != 64:
                continue
            if not document.startswith("official-c4-en-train-00000/"):
                raise ValueError("Only archived official C4 TRAIN rows are supported")
            windows[split].append({"id": document, "domain": "c4_train", "host": r["host"],
                                   "source_sha256": r["normalized_document_sha256"],
                                   "offset": r["position"] - 64, "ids": [*r["ids"], r["target"]]})
            documents.add(document)
            hosts.add(r["host"])
            if len(windows[split]) == 12:
                break
        if len(windows[split]) != 12:
            raise ValueError("Insufficient distinct archived C4 TRAIN hosts")
    books = base.read(archived.archive.PG_ARCHIVE)["training"]["books"]
    for split, offsets in (("fit", (256, 768)), ("check", (1280, 1790))):
        for book in books:
            for offset in offsets:
                ids = book["ids"][offset:offset + 257]
                if len(ids) != 257:
                    raise ValueError("Incomplete PG19 TRAIN window")
                windows[split].append({"id": f"{book['id']}@{offset}", "domain": "pg19_train",
                                       "source_sha256": book["source_sha256"], "offset": offset, "ids": ids})
    return windows


@torch.inference_mode()
def cache_boundaries(devices, path):
    outcome = base.read(rows.REPORT / "outcome.json")
    if outcome != {"selected": rows.ROLE, "independent_pass": True, "original_utility": "pass", "finished": True}:
        raise ValueError("The exact shared-row parent is not qualified")
    windows = select_windows()
    print("Loading qualified shared-row parent", PARENT, flush=True)
    model = rows.load_candidate(PARENT, devices)
    cache = {}
    with shared.olmo_layer_rope(model):
        for split, cases in windows.items():
            cache[split] = {}
            for length in (64, 256):
                group = [r for r in cases if len(r["ids"]) == length + 1]
                with patch.object(archived, "PREFIX", length):
                    records = archived.capture(model, group)
                for key, r in records.items():
                    cache[split][key] = {k: v[:, length // 2:].cpu().contiguous()
                                         if isinstance(v, torch.Tensor) else v for k, v in r.items()}
    torch.save({"windows": windows, "parent_manifest_sha256": shared.sha256(PARENT / MANIFEST),
                "records": cache}, path.with_suffix(".partial"))
    path.with_suffix(".partial").rename(path)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def protocol(cache, devices):
    sources = (Path(__file__), Path(rows.__file__), Path(archived.__file__), Path(prior.previous.exporter.__file__),
               rows.REPORT / "outcome.json", rows.REPORT / "physical_audit.json", shared.REPORT / "protocol.json",
               PARENT / MANIFEST, PARENT / first.INDEX, PARENT / "overlay.json", archived.archive.PG_ARCHIVE,
               c4.SOURCE, c4.REPORT / "natural_fit_windows.json", archived.REPORT / "protocol.json")
    lock = {"source_sha256": {str(p): shared.sha256(p) for p in sources}, "devices": list(map(str, devices)),
            "boundary_cache_sha256": shared.sha256(OUT / "boundaries.pt"), "windows": cache["windows"],
            "parent_physical_parameters": rows.TARGET, "candidate_physical_parameters": TARGET,
            "physical_parameters_removed": SAVE, "removed_final_swiglu_channels": DROP, "selected_donors": DONORS,
            "down_correction_rank": BASIS, "optimizer_steps": STEPS, "posterior_top_count": TOP,
            "new_corpus_scans": 0, "newly_replayed_old_train_positions": sum(len(r["ids"]) - 1 for ws in
                                                                            cache["windows"].values() for r in ws),
            "fit": "Rank removable channels by the worse domain's relative activation energy times down-column norm. "
                   "Initialize a ridge projection onto the selected donors and leading contribution directions. "
                   "Fit a small correction at the last down matrix against parent output KL and domain mean target "
                   "NLL drift. Use the parent top-127, gold for exact inclusion, and residual probability mass in a "
                   "local logit model through the two RMS normalizations. Fold the result into BF16 donor weights.",
            "archive_check": {"max_mean_domain_nll_delta": DOMAIN_NLL_BOUND, "max_document_nll_delta": DOCUMENT_NLL_BOUND,
                              "max_mean_domain_full_vocab_kl": KL_BOUND},
            "after_archive_check": "One candidate with an immutable native checkpoint enters the original 3 development "
                                   "panels, followed by 3 independent panels and original utility if admitted."}
    lock_path = REPORT / "protocol.json"
    if lock_path.exists() and base.read(lock_path) != lock:
        raise ValueError("The pretrained archive or experiment protocol changed")
    if not lock_path.exists():
        shared.save(lock_path, lock)
    return lock


def stack_records(data, home, last):
    columns = {k: torch.cat([r[k].squeeze(0) for r in data.values()])
               for k in ("incoming", "gated", "down", "state", "target")}
    masks = {d: torch.cat([torch.full((r["target"].numel(),), r["domain"] == d) for r in data.values()]).to(last)
             for d in sorted({r["domain"] for r in data.values()})}
    return {k: v.to(home if k in {"state", "target"} else last) for k, v in columns.items()}, masks


def select_geometry(layer, fit, domains):
    down = layer.mlp.down_proj.weight.detach()
    magnitude = down.float().square().sum(0)
    weighted = fit["gated"].float() * archived.inverse_energy(fit["down"]).sqrt()[:, None]
    score = torch.stack([(v.square().mean(0) + torch.quantile(v.square(), 0.95, dim=0)) * magnitude
                         for mask in domains.values() for v in [weighted[mask]]]).amax(0)
    drop = score.argsort(stable=True)[:DROP].sort().values
    keep = torch.arange(down.shape[1], device=down.device)
    keep = keep[~torch.isin(keep, drop)]
    remaining, removed = weighted[:, keep], weighted[:, drop]
    candidate_energy = remaining.square().sum(0).clamp_min(1e-12)
    removed_energy = removed.square().sum(0).clamp_min(1e-12)
    correlation = (remaining.T @ removed).square() / (candidate_energy[:, None] * removed_energy[None, :])
    donors = correlation.mean(-1).argsort(descending=True, stable=True)[:DONORS].sort().values
    weighted_columns = down[:, drop].float().T * removed_energy.sqrt()[:, None]
    _, singular, axes = torch.linalg.svd(weighted_columns, full_matrices=False)
    basis = axes[:BASIS].contiguous()
    energy_fraction = float(singular[:BASIS].square().sum() / singular.square().sum())
    return drop, keep, donors, basis, energy_fraction


def posterior_geometry(head, fit, last):
    states, gold = fit["state"], fit["target"]
    probabilities, gold_slots, destination = [], [], []
    for state, target in zip(states.split(64), gold.split(64), strict=True):
        distribution = head(state).float().log_softmax(-1)
        selected = distribution.topk(TOP + 1).indices
        has_gold = selected[:, :TOP].eq(target[:, None]).any(-1)
        selected[:, -1] = torch.where(has_gold, selected[:, -1], target)
        probabilities.append(distribution.gather(-1, selected).exp().to(last))
        gold_slots.append(selected.eq(target[:, None]).long().argmax(-1).to(last))
        destination.append(head.logical_rows[selected])
    logical = torch.cat(destination)
    logits_rows = head.weight[logical.clamp_max(rows.ROWS - 1)].to(device=last, dtype=torch.float32)
    tail = logical >= rows.ROWS
    ids = logical[tail] - rows.ROWS
    for offset, subset in enumerate(ids.split(1024)):
        readout = head.coefficients[subset].float() @ head.basis.float()
        gains = head.dense_anchor()[subset]
        for which in range(gains.shape[1]):
            readout.add_(head.weight[head.ancestors[subset, which]].float() * gains[:, which, None].float())
        if offset == 0:
            tail_rows = [readout.to(last)]
        else:
            tail_rows.append(readout.to(last))
    if ids.numel():
        logits_rows[tail.to(last)] = torch.cat(tail_rows)
    return torch.cat(probabilities), torch.cat(gold_slots), logits_rows


def normalized_rms(x, weights, epsilon):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon) * weights


def approximate_state(incoming, down, layer, model):
    output = layer.post_feedforward_layernorm
    norm = model.model.norm
    residual = incoming + normalized_rms(down, output.weight.detach().float(), output.variance_epsilon)
    return normalized_rms(residual, norm.weight.detach().to(device=down.device, dtype=torch.float32), norm.variance_epsilon)


def fit_correction(model, cached):
    layer = model.model.layers[DEPTH]
    home, last = model.get_input_embeddings().weight.device, layer.mlp.down_proj.weight.device
    fit, domains = stack_records(cached, home, last)
    with torch.no_grad():
        drop, keep, donors, basis, energy_fraction = select_geometry(layer, fit, domains)
        down = layer.mlp.down_proj.weight.detach()
        changes = {"gate_proj": layer.mlp.gate_proj.weight.detach()[keep].contiguous(),
                   "up_proj": layer.mlp.up_proj.weight.detach()[keep].contiguous()}
        kept = down[:, keep].contiguous()
        x = fit["incoming"]
        gated = layer.mlp.act_fn(F.linear(x, changes["gate_proj"])) * F.linear(x, changes["up_proj"])
        direct = F.linear(gated, kept).float()
        strength = gated[:, donors].float().square().mean(0).sqrt().clamp_min(1e-8)
        features = gated[:, donors].float() / strength
        original = fit["down"].float()
        truth = (original - direct) @ basis.T
        gram = features.T @ features
        gram.diagonal().add_(gram.diagonal().mean() * 0.02)
        initial = torch.linalg.solve(gram, features.T @ truth)
        probabilities, gold_slots, readout = posterior_geometry(model.lm_head, fit, last)
        log_prob = probabilities.clamp_min(1e-20).log()
        log_tail = (1 - probabilities.sum(-1)).clamp_min(1e-10).log()
        incoming = x.float()
        baseline = approximate_state(incoming, original, layer, model)

    def objectives(coef):
        perturbation = approximate_state(incoming, direct + (features @ coef) @ basis, layer, model) - baseline
        shifts = torch.bmm(readout, perturbation.unsqueeze(-1)).squeeze(-1)
        log_mass = torch.logaddexp(torch.logsumexp(log_prob + shifts, dim=-1), log_tail)
        kl = log_mass - (probabilities * shifts).sum(-1)
        drift = log_mass - shifts.gather(-1, gold_slots[:, None]).squeeze(-1)
        return [(kl[mask].mean(), drift[mask].mean()) for mask in domains.values()]

    coef = initial.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([coef], lr=1e-5)
    with torch.no_grad():
        before = {k: [float(x) for x in item] for k, item in zip(domains, objectives(torch.zeros_like(coef)), strict=True)}
        ridge = {k: [float(x) for x in item] for k, item in zip(domains, objectives(coef), strict=True)}
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        terms = objectives(coef)
        data_loss = torch.stack([kl + 200 * torch.relu(drift + 0.000025).square() for kl, drift in terms]).mean()
        regularization = (coef - initial).square().mean() * 20
        (data_loss + regularization).backward()
        optimizer.step()
    with torch.no_grad():
        after = {k: [float(x) for x in item] for k, item in zip(domains, objectives(coef), strict=True)}
        changed_down = kept.clone()
        corrected = kept[:, donors].float() + ((coef / strength[:, None]) @ basis).T
        changed_down[:, donors] = corrected.bfloat16()
        changes["down_proj"] = changed_down
        if not corrected.isfinite().all():
            raise ValueError("Nonfinite final projection weights")
        delta = changed_down[:, donors].float() - kept[:, donors].float()
        print("Fit local posterior objective", before, ridge, after, flush=True)
    return changes, kept, drop, keep[donors], {"fit_values_order": ["projected_KL_nats", "projected_gold_NLL_delta_nats"],
                                             "direct": before, "ridge": ridge, "corrected": after,
                                             "removed_feature_down_spectrum_energy_fraction": energy_fraction,
                                             "donor_weights_changed": int(delta.ne(0).sum()),
                                             "donor_weight_delta_frobenius": float(delta.norm())}


@torch.inference_mode()
def assess(model, cached, changes, direct):
    layer = model.model.layers[DEPTH]
    norm = model.model.norm
    home, last = model.get_input_embeddings().weight.device, layer.mlp.down_proj.weight.device
    records = {}
    for key, row in cached.items():
        x = row["incoming"].to(last)
        old_state = norm((x + layer.post_feedforward_layernorm(row["down"].to(last))).to(home))
        if not exact(old_state, row["state"].to(home)):
            raise ValueError(f"Exact native terminal replay failed for {key}")
        parent = model.lm_head(old_state).float().log_softmax(-1)
        unique_targets = row["target"].to(home).unsqueeze(-1)
        old_gold = parent.gather(-1, unique_targets)
        visible = parent.exp()
        gated = layer.mlp.act_fn(F.linear(x, changes["gate_proj"])) * F.linear(x, changes["up_proj"])
        metrics = {"domain": row["domain"], "tokens": old_gold.numel()}
        for name, down in (("direct", direct), ("logit_fold", changes["down_proj"])):
            state = norm((x + layer.post_feedforward_layernorm(F.linear(gated, down))).to(home))
            new = model.lm_head(state).float().log_softmax(-1)
            metrics[name] = {"nll_delta_nats": float((old_gold - new.gather(-1, unique_targets)).double().mean()),
                             "full_vocab_kl_nats": float((visible * (parent - new)).sum(-1, dtype=torch.float64).mean()),
                             "hidden_mse": float((state.float() - old_state.float()).square().mean())}
        records[key] = metrics
    domains = {}
    for domain in sorted({r["domain"] for r in records.values()}):
        matching = [r for r in records.values() if r["domain"] == domain]
        domains[domain] = {}
        for arm in ("direct", "logit_fold"):
            values = {k: sum(r[arm][k] * r["tokens"] for r in matching) / sum(r["tokens"] for r in matching)
                      for k in matching[0][arm]}
            values["worst_document_nll_delta_nats"] = max(r[arm]["nll_delta_nats"] for r in matching)
            domains[domain][arm] = values
    passed = all(m["logit_fold"]["nll_delta_nats"] <= DOMAIN_NLL_BOUND and
                 m["logit_fold"]["worst_document_nll_delta_nats"] <= DOCUMENT_NLL_BOUND and
                 m["logit_fold"]["full_vocab_kl_nats"] <= KL_BOUND for m in domains.values())
    return {"predevelopment_archive_pass": passed, "per_domain": domains, "per_document": records,
            "exact_parent_terminal_boundary_replay": True}


def build(cache, devices):
    model = rows.load_candidate(PARENT, devices)
    changes, direct, drop, donors, trace = fit_correction(model, cache["records"]["fit"])
    check = assess(model, cache["records"]["check"], changes, direct)
    print("Archive check", check["predevelopment_archive_pass"], check["per_domain"], flush=True)
    check |= {"fit": trace, "drop": drop.tolist(), "donors": donors.tolist(),
              "protocol_sha256": shared.sha256(REPORT / "protocol.json")}
    shared.save(REPORT / "archive_check.json", check)
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    widths[DEPTH] -= DROP
    changed = {f"model.layers.{DEPTH}.mlp.{side}.weight": value.cpu().contiguous()
               for side, value in changes.items()}
    del model, changes, direct
    gc.collect()
    torch.cuda.empty_cache()
    exporter = prior.previous.exporter
    with patch.multiple(exporter, PARENT=PARENT, OUT=OUT, ROLE=ROLE):
        receipt = exporter.export({"parameters": TARGET}, changed, widths)
    receipt["archive_check_sha256"] = shared.sha256(REPORT / "archive_check.json")
    shared.save(REPORT / "construction.json", receipt)


def audit(receipt, check):
    candidate = OUT / ROLE
    old_manifest, new_manifest = (base.read(path / MANIFEST) for path in (PARENT, candidate))
    if old_manifest["files"].keys() != new_manifest["files"].keys() or (
            receipt["manifest_sha256"] != shared.sha256(candidate / MANIFEST)):
        raise ValueError("Published candidate manifest failed verification")
    changed = set(receipt["changed_tensors"])
    touched = set(receipt["rewritten_shards"]) | {"overlay.json", first.INDEX}
    inherited = set(old_manifest["files"]) - touched
    if any(not (PARENT / name).samefile(candidate / name) or old_manifest["files"][name] != new_manifest["files"][name]
           for name in inherited) or any(shared.sha256(candidate / name) != new_manifest["files"][name] for name in touched):
        raise ValueError("Non-target checkpoint assets changed")
    with ExitStack() as scope:
        old, new = (verified_checkpoint(path, scope) for path in (PARENT, candidate))
        if old.index != new.index or old.parameter_count() != rows.TARGET or new.parameter_count() != TARGET:
            raise ValueError("Actual stored tensor counts differ from the target")
        unrelated = {name for shard in receipt["rewritten_shards"] for name in old.shards[shard].keys()} - changed
        if any(not exact(old.tensor(name), new.tensor(name)) for name in unrelated):
            raise ValueError("A neighboring tensor changed")
        prefix = f"model.layers.{DEPTH}.mlp."
        down = old.tensor(prefix + "down_proj.weight")
        all_channels = torch.arange(down.shape[-1])
        kept = all_channels[~torch.isin(all_channels, torch.tensor(check["drop"]))]
        untouched = ~torch.isin(kept, torch.tensor(check["donors"]))
        if not exact(down[:, kept[untouched]], new.tensor(prefix + "down_proj.weight")[:, untouched]):
            raise ValueError("A down column outside the donor selection changed")
        for part in ("gate_proj", "up_proj"):
            name = prefix + part + ".weight"
            if not exact(old.tensor(name)[kept], new.tensor(name)):
                raise ValueError("A retained gate or up row changed")
    shared.save(REPORT / "physical_audit.json", {"parameters": TARGET, "removed_parameters": SAVE,
                "raw_bf16_bytes_removed": 2 * SAVE, "immutable_files": len(inherited),
                "unrelated_bit_exact_shard_tensors": len(unrelated),
                "construction_sha256": shared.sha256(REPORT / "construction.json")})


def load_candidate(folder, devices):
    with patch.object(rows, "TARGET", TARGET):
        return rows.load_candidate(folder, devices)


@torch.inference_mode()
def evaluate(devices):
    checked = base.read(REPORT / "archive_check.json")
    construction = base.read(REPORT / "construction.json")
    if construction["archive_check_sha256"] != shared.sha256(REPORT / "archive_check.json"):
        raise ValueError("The original archive guard changed")
    if not (REPORT / "physical_audit.json").exists():
        audit(construction, checked)
    status = {"archive_check_pass": checked["predevelopment_archive_pass"], "selected": None,
              "independent_pass": False, "original_utility": None, "finished": True}
    if not status["archive_check_pass"]:
        shared.save(REPORT / "outcome.json", status)
        return
    package, own = OUT / ROLE, REPORT / ROLE
    model = load_candidate(package, devices)
    tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
    native = base.read(shared.REPORT / "protocol.json")
    with shared.olmo_layer_rope(model):
        if not (own / "admission.json").exists():
            with patch.object(prior.evaluator, "REPORT", REPORT):
                prior.evaluator.native_development(model, ROLE, tokenizer, native)
        if base.read(own / "admission.json")["admitted"]:
            status["selected"] = ROLE
            if not (own / "holdout.json").exists():
                with patch.object(shared, "REPORT", REPORT):
                    shared.save(own / "holdout.json", shared.evaluate(model, tokenizer, native, ROLE, "holdout"))
            held = base.read(own / "holdout.json")
            status["independent_pass"] = len(held) == 3 and all(v["passes_2pct"] for v in held.values())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if status["independent_pass"]:
        evaluator = prior.evaluator.prior.reference
        with patch.object(anchors, "load", load_candidate), patch.multiple(evaluator, REPORT=REPORT, OUT=OUT):
            evaluator.utility([ROLE], devices)
        outcome = base.read(own / "original_utility/quality_gate_decisions.json")[ROLE]
        status["original_utility"] = outcome["qualification"]
    shared.save(REPORT / "outcome.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "build", "evaluate", "run"))
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", d) for d in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    with ExitStack() as scope:
        for path in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
            lock = scope.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache_path = OUT / "boundaries.pt"
        if args.stage in {"capture", "run"} and not cache_path.exists():
            cache_boundaries(devices, cache_path)
        if args.stage in {"build", "run"} and not (REPORT / "construction.json").exists():
            cache = torch.load(cache_path, weights_only=True)
            if cache["parent_manifest_sha256"] != shared.sha256(PARENT / MANIFEST) or cache["windows"] != select_windows():
                raise ValueError("The cached train boundary inputs changed")
            protocol(cache, devices)
            build(cache, devices)
        if args.stage in {"evaluate", "run"}:
            evaluate(devices)


if __name__ == "__main__":
    main()
