"""Choose one packed last-FFN deletion with book-blocked native BF16 scores."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

import olmo32b_last_ffn_author_windows as data


peak, trial = data.peak, data.trial
base, shared, REPORT, OUT = trial.base, trial.shared, data.REPORT, data.OUT
ROLE = "rank128_last_ffn_author_robust"
POOL, DOSES = 2048, (128, 64)
DOMAINS = "pg19_train", "c4_train"
ARMS = "activation_peak", "pg19_directional", "joint_directional"
FIT_WORST, FIT_MEAN, FIT_KL = 0.0025, 0.00020, 0.00012
CHECK_WORST, CHECK_MEAN, CHECK_KL = 0.0025, 0.00020, 0.00015


def freeze(devices, windows):
    prior = base.read(peak.REPORT / peak.ROLE / "admission.json")
    if prior["admitted"] or not prior["development"]["wiki_c4_validation"]["passes_2pct"] or (
            prior["development"]["wiki_pg19_validation"]["passes_2pct"]):
        raise ValueError("This protocol expects the completed PG19-only development miss")
    sources = (Path(__file__), Path(data.__file__), Path(peak.__file__), Path(trial.__file__),
               REPORT / "training_windows.json", peak.REPORT / peak.ROLE / "admission.json",
               peak.REPORT / "archive_check.json", trial.rows.REPORT / "outcome.json",
               trial.PARENT / trial.MANIFEST, trial.PARENT / trial.first.INDEX,
               shared.REPORT / "protocol.json")
    rule = {"input_sha256": {str(p): shared.sha256(p) for p in sources}, "devices": list(map(str, devices)),
            "parent_physical_parameters": trial.rows.TARGET, "candidate_doses": list(DOSES),
            "candidate_masks": list(ARMS), "protected_activation_pool": POOL, "learned_parameters": 0,
            "new_teacher_forwards": 0, "new_pg19_training_books": data.PG_FIT + data.PG_CHECK,
            "old_c4_training_replays": data.C4_FIT + data.C4_CHECK,
            "total_input_positions": sum(len(r["ids"]) - 1 for part in windows.values() for r in part),
            "masks": "Use the lower 2048 activation peak-plus-mean channels after median-balancing each domain. "
                     "Activation arm deletes by that ranking. For the other arms differentiate native BF16 full-logical "
                     "gold loss through the readout and both RMS norms, calculate each channel's first-order removal "
                     "effect per book or host, and penalize dispersion and upper-quartile drift. Compare PG-only and "
                     "joint PG/C4 channel rankings. Physically copy only the retained rows and columns for each dose.",
            "selection": "Compare all six masks on native BF16 FIT only. Require both domains to stay within the fixed "
                         "mean NLL, worst-document NLL, and mean full-vocabulary KL limits. At the largest passing dose, "
                         "choose the smallest PG book mean + one standard error, then smallest C4 counterpart, then KL. "
                         "Freeze exactly one candidate before forwarding any of the separately frozen TRAIN CHECK texts.",
            "fit_limits": {"worst_document_nll": FIT_WORST, "mean_domain_nll": FIT_MEAN, "mean_full_vocab_kl": FIT_KL},
            "check_limits": {"worst_document_nll": CHECK_WORST, "mean_domain_nll": CHECK_MEAN,
                             "mean_full_vocab_kl": CHECK_KL},
            "further_gates": "Use the complete original cold-development protocol once for the frozen candidate if CHECK "
                             "passes. Enter original held language then general utility only through the original gates."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != rule:
        raise ValueError("The robust-mask protocol changed")
    if not path.exists():
        shared.save(path, rule)
    return rule


def protected_pool(gate, records):
    device = gate.down_proj.weight.device
    magnitude = gate.down_proj.weight.detach().float().square().sum(0)
    grouped = {d: [] for d in DOMAINS}
    for row in records.values():
        activity, down = (row[k].squeeze(0).to(device) for k in ("gated", "down"))
        relative = activity.float().square() * peak.archived.inverse_energy(down)[:, None]
        grouped[row["domain"]].append((relative.amax(0) + relative.mean(0)) * magnitude)
    peaks = [torch.stack(grouped[d]).amax(0) for d in DOMAINS]
    balanced = torch.stack([p / p.median().clamp_min(1e-10) for p in peaks]).amax(0)
    selection = balanced.argsort(stable=True)[:POOL]
    return selection, balanced[selection]


def directional_ranks(model, fit):
    output_layer = model.model.layers[trial.DEPTH]
    home = model.get_input_embeddings().weight.device
    last = output_layer.mlp.down_proj.weight.device
    candidates, activation = protected_pool(output_layer.mlp, fit)
    outgoing = output_layer.mlp.down_proj.weight.detach()[:, candidates].float()
    effects = {d: [] for d in DOMAINS}
    for key, record in fit.items():
        down = record["down"].to(last).float().requires_grad_(True)
        incoming = record["incoming"].to(last)
        state = model.model.norm((incoming + output_layer.post_feedforward_layernorm(down.bfloat16())).to(home))
        if not trial.exact(record["state"].to(home), state.detach()):
            raise ValueError(f"Native derivative replay moved an original state for {key}")
        predicted = model.lm_head(state).float().log_softmax(-1)
        nll = -predicted.gather(-1, record["target"].to(home).unsqueeze(-1)).sum()
        derivative = torch.autograd.grad(nll, down)[0].squeeze(0)
        influence = -(derivative @ outgoing) * record["gated"].to(last).squeeze(0)[:, candidates].float()
        if not influence.isfinite().all():
            raise ValueError(f"Nonfinite channel influence for {key}")
        effects[record["domain"]].append(influence.mean(0))
    scores = {}
    for domain, rows in effects.items():
        stacked = torch.stack(rows)
        scores[domain] = stacked.mean(0) + 0.5 * stacked.std(0) + 0.5 * torch.quantile(stacked, 0.75, dim=0)
    c4, pg = scores["c4_train"], scores["pg19_train"]
    stabilizer = 0.1 * torch.stack((c4.abs().median(), pg.abs().median())).amax() * activation
    priorities = {"activation_peak": activation, "pg19_directional": pg + 0.15 * c4 + stabilizer,
                  "joint_directional": pg + c4 + stabilizer}
    return {name: candidates[values.argsort(stable=True)] for name, values in priorities.items()}


def shorten(model, drop):
    mlp = model.model.layers[trial.DEPTH].mlp
    keep = torch.arange(mlp.intermediate_size, device=drop.device)
    keep = keep[~torch.isin(keep, drop)]
    return {"gate_proj": mlp.gate_proj.weight.detach()[keep].contiguous(),
            "up_proj": mlp.up_proj.weight.detach()[keep].contiguous(),
            "down_proj": mlp.down_proj.weight.detach()[:, keep].contiguous()}


@torch.inference_mode()
def native_scores(model, records, weights):
    layer = model.model.layers[trial.DEPTH]
    norm = model.model.norm
    home = model.get_input_embeddings().weight.device
    last = layer.mlp.down_proj.weight.device
    reports = {arm: {} for arm in weights}
    for key, row in records.items():
        x = row["incoming"].to(last)
        old = norm((x + layer.post_feedforward_layernorm(row["down"].to(last))).to(home))
        if not trial.exact(old, row["state"].to(home)):
            raise ValueError(f"Unmatched original native hidden state for {key}")
        parent = model.lm_head(old).float().log_softmax(-1)
        target = row["target"].to(home).unsqueeze(-1)
        old_gold, parent_prob = parent.gather(-1, target), parent.exp()
        for arm, w in weights.items():
            z = layer.mlp.act_fn(F.linear(x, w["gate_proj"])) * F.linear(x, w["up_proj"])
            state = norm((x + layer.post_feedforward_layernorm(F.linear(z, w["down_proj"]))).to(home))
            new = model.lm_head(state).float().log_softmax(-1)
            reports[arm][key] = {"domain": row["domain"], "tokens": target.numel(),
                                 "nll_delta_nats": float((old_gold - new.gather(-1, target)).double().mean()),
                                 "kl_nats": float((parent_prob * (parent - new)).sum(-1, dtype=torch.float64).mean())}
    return reports


def summarize(sources, mean_limit, worst_limit, kl_limit):
    report = {}
    for arm, documents in sources.items():
        panels = {}
        for domain in DOMAINS:
            items = [r for r in documents.values() if r["domain"] == domain]
            drifts = torch.tensor([r["nll_delta_nats"] for r in items], dtype=torch.float64)
            mean = float(drifts.mean())
            risk = mean + float(drifts.std() / len(items) ** 0.5)
            panels[domain] = {"documents": len(items), "tokens": sum(r["tokens"] for r in items),
                              "mean_nll_delta_nats": mean, "worst_document_nll_delta_nats": float(drifts.max()),
                              "mean_kl_nats": sum(r["kl_nats"] for r in items) / len(items),
                              "nll_mean_plus_se_nats": risk}
        passed = all(r["mean_nll_delta_nats"] <= mean_limit and r["worst_document_nll_delta_nats"] <= worst_limit and
                     r["mean_kl_nats"] <= kl_limit for r in panels.values())
        report[arm] = {"domains": panels, "passed": passed, "documents": documents}
    return report


def choose(report):
    possibilities = [arm for arm in report if report[arm]["passed"]]
    if not possibilities:
        return None

    def priority(arm):
        panels = report[arm]["domains"]
        return (-int(arm.rsplit("/", 1)[1]), panels["pg19_train"]["nll_mean_plus_se_nats"],
                panels["c4_train"]["nll_mean_plus_se_nats"], sum(r["mean_kl_nats"] for r in panels.values()), arm)

    return min(possibilities, key=priority)


def build(devices, windows):
    print("Loading fully qualified exact shared-row parent", flush=True)
    model = trial.rows.load_candidate(trial.PARENT, devices)
    with shared.olmo_layer_rope(model):
        with torch.inference_mode():
            fit = peak.capture(model, windows["fit"])
        ranked = directional_ranks(model, fit)
        masks = {f"{arm}/{width}": ranked[arm][:width].sort().values for arm in ARMS for width in DOSES}
        weights = {name: shorten(model, mask) for name, mask in masks.items()}
        reports = summarize(native_scores(model, fit, weights), FIT_MEAN, FIT_WORST, FIT_KL)
        winner = choose(reports)
        selection = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "selected": winner,
                     "ranked_masks": {name: mask.tolist() for name, mask in masks.items()}, "fit": reports}
        locked = REPORT / "fit_selection.json"
        if locked.exists() and base.read(locked) != selection:
            raise ValueError("The first complete native FIT result changed before CHECK")
        if not locked.exists():
            shared.save(locked, selection)
        print("Native FIT masks", {name: r["domains"] for name, r in reports.items()}, "selected", winner, flush=True)
        if winner is None:
            shared.save(REPORT / "outcome.json", {"fit_mask_selected": False, "archive_check_pass": False,
                                                  "selected": None, "independent_pass": False,
                                                  "original_utility": None, "finished": True})
            return
        chosen = weights[winner]
        drop = masks[winner].tolist()
        del weights, fit, masks
        with torch.inference_mode():
            test = peak.capture(model, windows["check"])
        screened = summarize(native_scores(model, test, {winner: chosen}), CHECK_MEAN, CHECK_WORST, CHECK_KL)[winner]
    check = {"fit_selection_sha256": shared.sha256(locked), "predevelopment_archive_pass": screened["passed"],
             "selected_mask": winner, "drop": drop, "donors": [], "per_domain": screened["domains"],
             "per_document": screened["documents"], "exact_parent_terminal_boundary_replay": True}
    shared.save(REPORT / "archive_check.json", check)
    print("Author-blocked original native CHECK", check["predevelopment_archive_pass"], check["per_domain"], flush=True)
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    widths[trial.DEPTH] -= len(drop)
    changed = {f"model.layers.{trial.DEPTH}.mlp.{side}.weight": w.cpu().contiguous() for side, w in chosen.items()}
    del model, test, chosen
    gc.collect()
    torch.cuda.empty_cache()
    saved = len(drop) * 3 * 5120
    exporter = trial.prior.previous.exporter
    with patch.multiple(exporter, PARENT=trial.PARENT, OUT=OUT, ROLE=ROLE):
        receipt = exporter.export({"parameters": trial.rows.TARGET - saved}, changed, widths)
    shared.save(REPORT / "construction.json", receipt | {"archive_check_sha256": shared.sha256(REPORT / "archive_check.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", n) for n in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    with ExitStack() as scope:
        for path in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
            lease = scope.enter_context(path.open("a"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        windows = data.freeze_data()["windows"]
        freeze(devices, windows)
        if not (REPORT / "construction.json").exists() and not (REPORT / "outcome.json").exists():
            build(devices, windows)
        if not (REPORT / "outcome.json").exists():
            witness = base.read(REPORT / "archive_check.json")
            saved = len(witness["drop"]) * 3 * 5120
            with patch.multiple(trial, REPORT=REPORT, OUT=OUT, ROLE=ROLE, SAVE=saved, TARGET=trial.rows.TARGET - saved):
                trial.evaluate(devices)


if __name__ == "__main__":
    main()
