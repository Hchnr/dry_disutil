"""Recover a real 256-channel cut by robust discrete final-gain rebalancing."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

import olmo32b_peak_gain_train_windows as data


gains, trial, robust = data.gains, data.trial, data.robust
base, shared, REPORT, OUT, PARENT = data.base, data.shared, data.REPORT, data.OUT, data.PARENT
PEAK = robust.peak
ROLE = "rank128_peak_width_rms_rebalance"
PARAMETERS, SAVE = 30_791_392_889, 256 * 3 * 5120
TARGET = PARAMETERS - SAVE
KEY = "model.norm.weight"
DOSES = 8, 16, 32
RISK_PROFILES = {"pg_guard": (2.0, 1.25, 1.0, 0.75), "balanced_guard": (1.25, 1.0, 1.25, 1.0)}
FIT_MEAN, FIT_WORST, FIT_KL = 0.00030, 0.0035, 0.00020
CHECK_MEAN, CHECK_WORST, CHECK_KL = 0.00020, 0.0025, 0.00015


def freeze(windows, devices):
    qualified = base.read(gains.REPORT / "outcome.json")
    peak_check = base.read(PEAK.REPORT / "archive_check.json")
    if qualified != {"selected": gains.ROLE, "independent_pass": True, "original_utility": "pass", "finished": True} or (
            len(peak_check["drop"]) != 256 or not peak_check["predevelopment_archive_pass"]):
        raise ValueError("Expected the new exact parent and the immutable 256-channel direct mask")
    manifest = base.read(PARENT / gains.MANIFEST)
    if manifest["physical_parameters"] != PARAMETERS or KEY not in manifest[gains.DESCRIPTOR]["vectors"]:
        raise ValueError("Missing the qualified physical gain codebook")
    paths = (Path(__file__), Path(data.__file__), Path(gains.__file__), Path(trial.__file__), REPORT / "training_windows.json",
             PARENT / gains.MANIFEST, PARENT / gains.MAP, PEAK.REPORT / "archive_check.json", gains.REPORT / "outcome.json",
             gains.REPORT / "physical_audit.json", shared.REPORT / "protocol.json")
    plan = {"sources_sha256": {str(p): shared.sha256(p) for p in paths}, "devices": list(map(str, devices)),
            "drop": peak_check["drop"], "final_codebook_values": manifest[gains.DESCRIPTOR]["vectors"][KEY]["codebook_values"],
            "parent_parameters": PARAMETERS, "physical_parameters": TARGET, "removed_parameters": SAVE,
            "maximum_changed_entries": list(DOSES), "risk_profiles": {k: list(v) for k, v in RISK_PROFILES.items()},
            "training_model_input_positions": {p: sum(len(r["ids"]) - 1 for r in ws) for p, ws in windows.items()},
            "new_teacher_forwards": 0, "fit_scope": "Final RMS gain only, under the fixed 256-channel mask. Each existing "
            "codebook entry can retain its bits or move by one adjacent finite BF16 value. The address bitmap is fixed. "
            "Use native full-logical document NLL gradients through the existing readout to propose sparse bit updates. "
            "Use greedy robust PG/C4 document risk with two fixed weightings and 8/16/32-entry prefixes. Measure each "
            "proposal on all FIT texts in actual BF16; select one under fixed native guardrails and lock it before CHECK.",
            "fit_bounds": [FIT_MEAN, FIT_WORST, FIT_KL], "check_bounds": [CHECK_MEAN, CHECK_WORST, CHECK_KL],
            "gate": "One frozen candidate enters independent long-prefix TRAIN CHECK comparing exact parent and fixed "
                    "uncorrected width control. Only if accepted with the original fixed bounds proceed through original "
                    "cold development, held language and full utility. No development labels guide FIT."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != plan:
        raise ValueError("The original exact-parent width/gain calibration protocol changed")
    if not path.exists():
        shared.save(path, plan)
    return plan, manifest[gains.DESCRIPTOR]["vectors"][KEY]


def neighboring_values(codebook):
    return torch.stack((torch.nextafter(codebook, torch.full_like(codebook, -torch.inf)),
                        torch.nextafter(codebook, torch.full_like(codebook, torch.inf))), dim=-1)


@torch.inference_mode()
def terminal_boundaries(model, cached, weights):
    layer = model.model.layers[-1]
    norm = model.model.norm
    home = norm.weight.device
    last = layer.mlp.down_proj.weight.device
    recorded = {}
    for name, item in cached.items():
        start = item["incoming"].to(last)
        original = norm((start + layer.post_feedforward_layernorm(item["down"].to(last))).to(home))
        if not trial.exact(original, item["state"].to(home)):
            raise ValueError(f"Native parent terminal boundary diverged for {name}")
        hidden = layer.mlp.act_fn(F.linear(start, weights["gate_proj"])) * F.linear(start, weights["up_proj"])
        cut = (start + layer.post_feedforward_layernorm(F.linear(hidden, weights["down_proj"]))).to(home)
        cut = cut.float()
        normalized = cut * torch.rsqrt(cut.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
        posterior = model.lm_head(original).float().log_softmax(-1)
        chosen = item["target"].to(home).unsqueeze(-1)
        recorded[name] = {"domain": item["domain"], "normalized": normalized, "base": posterior,
                          "probability": posterior.exp(), "target": chosen,
                          "original_gold": posterior.gather(-1, chosen), "previous_cut": norm(cut.bfloat16())}
    return recorded


def actual_readout(model, row, codebook, ref):
    state = (codebook[ref].bfloat16() * row["normalized"]).bfloat16()
    return model.lm_head(state).float().log_softmax(-1)


@torch.inference_mode()
def measured(model, rows, codebooks, ref):
    result = {n: {} for n in codebooks}
    for name, row in rows.items():
        for arm, codebook in codebooks.items():
            actual = actual_readout(model, row, codebook, ref)
            result[arm][name] = {"domain": row["domain"], "tokens": row["target"].numel(),
                                 "nll_delta_nats": float((row["original_gold"] - actual.gather(-1, row["target"])).double().mean()),
                                 "kl_nats": float((row["probability"] * (row["base"] - actual)).sum(-1, dtype=torch.float64).mean())}
    return result


def derivatives(model, fit, initial, ref):
    alternatives = neighboring_values(initial)
    step = alternatives.float() - initial.float()[:, None]
    rows = []
    keys = []
    for name, original in fit.items():
        chosen = initial.clone().float().requires_grad_(True)
        normalized = original["normalized"].clone()
        target = original["target"].clone()
        expected = (chosen.detach()[ref].bfloat16() * normalized).bfloat16()
        if not trial.exact(expected, original["previous_cut"]):
            raise ValueError(f"Custom final RMS math does not exactly match the native cut at {name}")
        predicted = actual_readout(model, {"normalized": normalized}, chosen, ref)
        nll = -predicted.gather(-1, target).mean()
        direction = torch.autograd.grad(nll, chosen)[0]
        if not direction.isfinite().all():
            raise ValueError("Nonfinite native loss direction")
        rows.append(direction[:, None] * step)
        keys.append(name)
    return torch.stack(rows), keys, alternatives


def risk(values, pg_mask, weights):
    pg, c4 = values[pg_mask], values[~pg_mask]
    m_pg, s_pg, m_c4, s_c4 = weights
    return m_pg * pg.mean(0) + s_pg * pg.amax(0) + m_c4 * c4.mean(0) + s_c4 * c4.amax(0)


def proposals(effects, keys, baseline, initial, alternatives):
    device = effects.device
    changed = {"direct": initial}
    history = {"direct": []}
    pg = torch.tensor([baseline[k]["domain"] == "pg19_train" for k in keys], device=device)
    initial_drifts = torch.tensor([baseline[k]["nll_delta_nats"] for k in keys], device=device)
    for name, profile in RISK_PROFILES.items():
        predicted = initial_drifts.clone()
        live = initial.clone()
        available = torch.ones_like(initial, dtype=torch.bool)
        steps = []
        for depth in range(1, max(DOSES) + 1):
            test = risk(predicted[:, None, None] + effects, pg, profile).masked_fill(~available[:, None], torch.inf)
            winner = int(test.argmin())
            index, side = divmod(winner, 2)
            if float(test[index, side]) >= float(risk(predicted, pg, profile)):
                break
            predicted = predicted + effects[:, index, side]
            live[index] = alternatives[index, side]
            available[index] = False
            steps.append({"codebook_index": index, "ulp_step": -1 if side == 0 else 1})
            if depth in DOSES:
                key = f"{name}_{depth}"
                changed[key], history[key] = live.clone(), list(steps)
        if steps and len(steps) not in DOSES:
            key = f"{name}_stopped_{len(steps)}"
            changed[key], history[key] = live.clone(), list(steps)
    return changed, history


def fit_priority(record):
    pg, c4 = (record["domains"][x] for x in robust.DOMAINS)
    return (pg["nll_mean_plus_se_nats"], max(pg["worst_document_nll_delta_nats"], c4["worst_document_nll_delta_nats"]),
            c4["nll_mean_plus_se_nats"], pg["mean_kl_nats"] + c4["mean_kl_nats"])


def build(plan, mapping, windows, devices):
    print("Cold exact-codebook parent for physical width plus final-gain rebalance", flush=True)
    model = gains.load_candidate(PARENT, devices)
    norm = model.model.norm
    initial = norm.weight_exact_codebook.detach().clone()
    ref = gains.addresses((PARENT / gains.MAP).read_bytes(), mapping).to(initial.device)
    device = model.model.layers[-1].mlp.down_proj.weight.device
    short = robust.shorten(model, torch.tensor(plan["drop"], device=device))
    with shared.olmo_layer_rope(model):
        with torch.inference_mode():
            raw_fit = PEAK.capture(model, windows["fit"])
        fit = terminal_boundaries(model, raw_fit, short)
        del raw_fit
        baseline = measured(model, fit, {"direct": initial}, ref)["direct"]
        effects, keys, neighbors = derivatives(model, fit, initial, ref)
        book, interventions = proposals(effects, keys, baseline, initial, neighbors)
        evaluated = {"direct": baseline} | measured(model, fit, {k: v for k, v in book.items() if k != "direct"}, ref)
        metrics = robust.summarize(evaluated, FIT_MEAN, FIT_WORST, FIT_KL)
        valid = [k for k, r in metrics.items() if r["passed"]]
        winner = min(valid, key=lambda n: (fit_priority(metrics[n]), len(interventions[n]), n), default=None)
        lock = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "selected": winner,
                "entries_and_ulp_steps": interventions, "native_fit": metrics}
        path = REPORT / "fit_selection.json"
        if path.exists() and base.read(path) != lock:
            raise ValueError("The first native FIT result changed")
        if not path.exists():
            shared.save(path, lock)
        print("Native gain rebalance FIT", {n: r["domains"] for n, r in metrics.items()}, "winner", winner, flush=True)
        if winner is None:
            shared.save(REPORT / "outcome.json", {"fit_selected": False, "archive_check_pass": False,
                                                  "selected": None, "independent_pass": False,
                                                  "original_utility": None, "finished": True})
            return
        selected = book[winner]
        del fit, baseline, effects, book
        with torch.inference_mode():
            raw_check = PEAK.capture(model, windows["check"])
        check = terminal_boundaries(model, raw_check, short)
        tested = robust.summarize(measured(model, check, {"direct": initial, "rebalanced": selected}, ref),
                                  CHECK_MEAN, CHECK_WORST, CHECK_KL)
    witness = {"fit_selection_sha256": shared.sha256(path), "predevelopment_archive_pass": tested["rebalanced"]["passed"],
               "drop": plan["drop"], "gain_changes": interventions[winner], "selected_fit_arm": winner,
               "fixed_width_and_gain_arms": tested}
    shared.save(REPORT / "archive_check.json", witness)
    print("Gain-exchange book/host CHECK", witness["predevelopment_archive_pass"],
          {n: r["domains"] for n, r in tested.items()}, flush=True)
    widths = [block.mlp.intermediate_size for block in model.model.layers]
    widths[trial.DEPTH] -= len(plan["drop"])
    changes = {f"model.layers.{trial.DEPTH}.mlp.{name}.weight": tensor.cpu().contiguous() for name, tensor in short.items()}
    changes[KEY] = selected.cpu().contiguous()
    del model, short, raw_check, check, selected, initial, norm
    gc.collect()
    torch.cuda.empty_cache()
    exporter = gains.prior.previous.exporter
    with patch.multiple(exporter, PARENT=PARENT, OUT=OUT, ROLE=ROLE):
        receipt = exporter.export({"parameters": TARGET}, changes, widths)
    shared.save(REPORT / "construction.json", receipt | {"archive_check_sha256": shared.sha256(REPORT / "archive_check.json")})


def audit(receipt, check):
    folder = OUT / ROLE
    older, newer = (base.read(p / gains.MANIFEST) for p in (PARENT, folder))
    if (older["files"].keys() != newer["files"].keys() or older[gains.DESCRIPTOR] != newer[gains.DESCRIPTOR] or
            receipt["manifest_sha256"] != shared.sha256(folder / gains.MANIFEST)):
        raise ValueError("Physical layout or load descriptors changed unexpectedly")
    touched = set(receipt["rewritten_shards"]) | {"overlay.json", trial.first.INDEX}
    inherited = set(older["files"]) - touched
    if any(not (PARENT / f).samefile(folder / f) or older["files"][f] != newer["files"][f] for f in inherited):
        raise ValueError("Unchanged input/output anchor or gain map asset differs")
    if any(shared.sha256(folder / f) != newer["files"][f] for f in touched):
        raise ValueError("Changed shard checksum does not match the construction")
    with ExitStack() as scope:
        parent, candidate = (trial.verified_checkpoint(p, scope) for p in (PARENT, folder))
        if parent.index != candidate.index or parent.parameter_count() != PARAMETERS or candidate.parameter_count() != TARGET:
            raise ValueError("The expected physical width saving did not survive archive")
        neighbors = {k for f in receipt["rewritten_shards"] for k in parent.shards[f].keys()} - set(receipt["changed_tensors"])
        if any(not trial.exact(parent.tensor(k), candidate.tensor(k)) for k in neighbors):
            raise ValueError("An unrelated shard tensor changed")
        prefix = f"model.layers.{trial.DEPTH}.mlp."
        axis = torch.arange(parent.tensor(prefix + "gate_proj.weight").shape[0])
        keep = axis[~torch.isin(axis, torch.tensor(check["drop"]))]
        for side in ("gate_proj", "up_proj", "down_proj"):
            key = prefix + side + ".weight"
            old = parent.tensor(key)
            value = old[:, keep] if side == "down_proj" else old[keep]
            if not trial.exact(value, candidate.tensor(key)):
                raise ValueError("A surviving structural coordinate changed")
        before = parent.tensor(KEY)
        after = before.clone()
        neighbors_by_step = neighboring_values(before)
        for item in check["gain_changes"]:
            index = item["codebook_index"]
            after[index] = neighbors_by_step[index, (item["ulp_step"] + 1) // 2]
        if not trial.exact(after, candidate.tensor(KEY)):
            raise ValueError("The archived final RMS codebook exceeded the prescribed BF16 displacement")
    shared.save(REPORT / "physical_audit.json", {"physical_parameters": TARGET, "removed_parameters": SAVE,
                "retained_ffn_bits_exact": True, "gain_dictionary_entries_changed": len(check["gain_changes"]),
                "maximum_bf16_ulp_per_gain": int(bool(check["gain_changes"])), "old_codebook_map_hardlinked": True,
                "immutable_files": len(inherited), "unrelated_tensors_bit_exact": len(neighbors),
                "construction_sha256": shared.sha256(REPORT / "construction.json")})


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
        windows = data.freeze()["windows"]
        plan, mapping = freeze(windows, devices)
        if not (REPORT / "construction.json").exists() and not (REPORT / "outcome.json").exists():
            build(plan, mapping, windows, devices)
        if not (REPORT / "outcome.json").exists():
            with patch.multiple(trial, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT=PARENT, SAVE=SAVE, TARGET=TARGET,
                                audit=audit, load_candidate=gains.load_candidate):
                trial.evaluate(devices)


if __name__ == "__main__":
    main()
