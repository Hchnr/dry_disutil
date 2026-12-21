"""Remove 64 final-block SwiGLU channels after a held-archive BF16 downstream check."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

import olmo32b_input_frequency_rank359 as input_trial
import olmo32b_vo_nonlinear_tiles as archive
from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint

packed = input_trial.packed
base, shared, first, anchors, prior = packed.base, packed.shared, packed.first, packed.anchors, packed.prior
PARENT, PARENT_REPORT = input_trial.PARENT, input_trial.PARENT_REPORT
REPORT = packed.REPORT.with_name("last_ffn_archive_fold64")
OUT = packed.OUT.with_name(REPORT.name)
ROLE = "rank128_last_ffn_fold64"
MANIFEST = packed.MANIFEST
DEPTH = 63
DROP, DONORS, PREFIX, RIDGE = 64, 256, 256, 0.02
SAVE = DROP * 3 * 5120
TARGET = packed.TARGET - SAVE
NLL_LIMIT = 0.0002
MSE_LIMIT = 0.90
LAYERS = ("gate_proj", "up_proj", "down_proj")


def freeze(devices):
    source = packed.REPORT / "outcome.json"
    if base.read(source) != {"selected": packed.ROLE, "independent_pass": True,
                            "original_utility": "pass", "finished": True}:
        raise ValueError("The packed parent must be fully qualified")
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    pg = base.read(archive.PG_ARCHIVE)["training"]["books"]
    c4 = base.read(archive.C4_ARCHIVE)["train"]["c4_matched"]
    splits = {}
    for role, offset, refs in (("fit", 0, c4[:2]), ("check", 1024, c4[2:4])):
        books = [{"domain": "pg19_train", "id": r["id"], "offset": offset,
                  "source_sha256": r["source_sha256"], "ids": r["ids"][offset:offset + PREFIX + 1]}
                 for r in pg]
        web = [{"domain": "c4_train", "id": r["id"], "host": r["canonical_host"],
                "source_sha256": r["original_source_sha256"],
                "ids": tokenizer.encode(r["text"], add_special_tokens=False).ids[:PREFIX + 1]} for r in refs]
        if len(books) != 2 or len(web) != 2 or any(len(r["ids"]) != PREFIX + 1 for r in books + web):
            raise ValueError("Expected the fixed pair of PG training books and two C4 training hosts")
        if any(not r["id"].startswith("official-c4-en-train-00000/") for r in web):
            raise ValueError("Only the locked C4 train split is allowed")
        splits[role] = books + web
    if len({r["host"] for xs in splits.values() for r in xs if r["domain"] == "c4_train"}) != 4:
        raise ValueError("C4 FIT and CHECK must use four distinct train hosts")
    refs = [Path(__file__), Path(packed.__file__), Path(prior.previous.exporter.__file__),
            archive.PG_ARCHIVE, archive.C4_ARCHIVE, PARENT / MANIFEST, PARENT / "overlay.json",
            PARENT / first.INDEX, PARENT / "tokenizer.json", source,
            packed.REPORT / "physical_audit.json", shared.REPORT / "protocol.json",
            first.accepted.GLOBAL / "protocol.json"]
    lock = {
        "sources_sha256": {str(p): shared.sha256(p) for p in refs}, "devices": list(map(str, devices)),
        "windows": splits, "parent": str(PARENT), "layer_zero_based": DEPTH, "channels_removed": DROP,
        "surviving_donor_columns": DONORS, "ridge_to_mean_gram_diagonal": RIDGE,
        "physical_parameters": TARGET, "physical_params_saved": SAVE, "new_corpus_scans": 0,
        "newly_replayed_old_train_positions": 2048, "new_steps_or_teacher_forwards": 0,
        "selection": "Final native MLP only. Rank the 64 weakest gated channels by the maximum over each "
                     "of four FIT documents of (mean and 95th percentile mean-normalized per-position energy), "
                     "weighted by down column norm. Select 256 surviving donors based on correlations with removed "
                     "gate outputs under per-input inverse down-output-energy weighting. One ridge solve predicts "
                     "removed BF16 gate features from surviving features. Fold those columns into existing down "
                     "weights, round BF16 once, preserve retained gate/up and all other tensors.",
        "gate": "Replay correct native BF16 final FFN plus post-FFN RMS, final RMS and full logical LM head from "
                "archived CHECK boundary. Verify exact native parent replay first. Do not inspect original "
                "development unless mean compensated hidden MSE <=0.90 matched direct and mean compensated full "
                "logit KL <= matched direct in both held train domains; additionally held domain mean positive gold "
                "NLL drift <=0.0002 nat per target. After archive admission, use the original complete developer, "
                "independent, and utility gates unchanged.",
    }
    path = REPORT / "protocol.json"
    if path.exists():
        if base.read(path) != lock:
            raise ValueError("The archived final-layer experiment changed")
    else:
        shared.save(path, lock)
    return lock


def capture(model, windows):
    module = model.model.layers[DEPTH].mlp
    data, current = {}, {}
    home = model.get_input_embeddings().weight.device
    def record(name, tensor):
        if name in current:
            raise ValueError("A fixed archive window was captured twice")
        current[name] = tensor.detach()
    with ExitStack() as stack:
        stack.callback(module.register_forward_pre_hook(lambda _, a: record("incoming", a[0])).remove)
        stack.callback(module.down_proj.register_forward_pre_hook(lambda _, a: record("gated", a[0])).remove)
        stack.callback(module.down_proj.register_forward_hook(lambda _, _a, y: record("down", y)).remove)
        for case in windows:
            ids = torch.tensor([case["ids"]], device=home, dtype=torch.long)
            result = model.model(input_ids=ids[:, :-1].contiguous(), use_cache=False).last_hidden_state
            if result.shape[1] != PREFIX or any(current[k].dtype != torch.bfloat16 for k in ("incoming", "gated", "down")):
                raise ValueError("Expected actual native BF16 end-of-body replay")
            data[case["id"]] = current | {"target": ids[:, 1:].contiguous(), "state": result.detach(),
                                         "domain": case["domain"]}
            current = {}
            print("Training-side FFN boundary capture", case["domain"], case["id"], flush=True)
    return data


def inverse_energy(raw):
    return raw.float().square().sum(-1).clamp_min(1e-8).reciprocal()


def solve(mlp, fit):
    norm = mlp.down_proj.weight.detach().float().square().sum(0)
    strengths, weighted = [], []
    for row in fit.values():
        gate = row["gated"].squeeze(0).float()
        y = row["down"].squeeze(0)
        x = gate * inverse_energy(y).sqrt()[:, None]
        p = x.square()
        strengths.append(0.5 * (p.mean(0) + torch.quantile(p, 0.95, dim=0)) * norm)
        weighted.append(x)
    score = torch.stack(strengths).amax(0)
    drop = score.argsort(stable=True)[:DROP].sort().values
    width = score.numel()
    keep = torch.arange(width, device=drop.device)
    keep = keep[~torch.isin(keep, drop)]
    features = torch.cat(weighted)
    removed = features[:, drop]
    candidate = features[:, keep]
    norm_feature = candidate.square().sum(0).clamp_min(1e-12)
    norm_removed = removed.square().sum(0).clamp_min(1e-12)
    cross = (candidate.T @ removed).square() / (norm_feature[:, None] * norm_removed[None, :])
    donor = cross.mean(1).argsort(descending=True, stable=True)[:DONORS].sort().values
    S = candidate[:, donor]
    system = S.T @ S
    system.diagonal().add_(RIDGE * system.diagonal().mean().clamp_min(1e-10))
    weights = torch.linalg.solve(system, S.T @ removed)
    old = mlp.down_proj.weight.detach()
    control = old[:, keep].contiguous()
    fold = weights @ old[:, drop].float().T
    down = control.clone()
    down[:, donor] = (down[:, donor].float() + fold.T).bfloat16()
    changed = {"gate_proj": mlp.gate_proj.weight.detach()[keep].contiguous(),
               "up_proj": mlp.up_proj.weight.detach()[keep].contiguous(), "down_proj": down}
    if not all(w.isfinite().all() for w in changed.values()):
        raise ValueError("Invalid physically shortened BF16 MLP weights")
    return drop, keep, donor, changed, control, {
        "selected_fit_energy_score_min": float(score[drop].min()),
        "selected_fit_energy_score_max": float(score[drop].max()),
        "donor_bf16_down_elements_changed": int(down[:, donor].ne(control[:, donor]).sum()),
        "donor_bf16_down_squared_delta": float((down[:, donor].float() - control[:, donor].float()).square().sum()),
    }


def average(rows, field, mode, domain):
    return sum(report[mode][field] for report in rows.values() if report["domain"] == domain) / (
        sum(report["domain"] == domain for report in rows.values()))


def check(model, hold, live, direct):
    layer = model.model.layers[DEPTH]
    norm = model.model.norm
    primary = model.get_input_embeddings().weight.device
    rows = {}
    for id_, row in hold.items():
        incoming = row["incoming"]
        the_old = norm((incoming + layer.post_feedforward_layernorm(row["down"])).to(primary))
        if not exact(the_old, row["state"]):
            raise ValueError(f"Terminal block replay is not the exact original BF16 path for {id_}")
        activated = layer.mlp.act_fn(F.linear(incoming, live["gate_proj"])) * F.linear(incoming, live["up_proj"])
        old_post = model.lm_head(the_old).float().log_softmax(-1)
        posterior = old_post.exp()
        baseline_nll = -old_post.gather(-1, row["target"][..., None]).mean()
        current = {"domain": row["domain"]}
        for name, W in (("direct", direct), ("folded", live["down_proj"])):
            out = norm((incoming + layer.post_feedforward_layernorm(F.linear(activated, W))).to(primary))
            logp = model.lm_head(out).float().log_softmax(-1)
            changed = out.float() - the_old.float()
            mse = float(changed.square().mean())
            kl = float((posterior * (old_post - logp)).sum(-1, dtype=torch.float64).mean().clamp_min(0))
            nll = float(-logp.gather(-1, row["target"][..., None]).mean() - baseline_nll)
            current[name] = {"hidden_mse": mse, "native_full_vocab_kl_nats": kl, "native_gold_nll_delta_nats": nll}
            del logp
        rows[id_] = current
    metrics = {
        d: {name: {k: average(rows, k, name, d) for k in ("hidden_mse", "native_full_vocab_kl_nats",
                                                         "native_gold_nll_delta_nats")}
            for name in ("direct", "folded")}
        for d in sorted({r["domain"] for r in rows.values()})
    }
    passed = all(d["folded"]["hidden_mse"] <= MSE_LIMIT * d["direct"]["hidden_mse"] and
                 d["folded"]["native_full_vocab_kl_nats"] <= d["direct"]["native_full_vocab_kl_nats"] and
                 d["folded"]["native_gold_nll_delta_nats"] <= NLL_LIMIT for d in metrics.values())
    return {"predevelopment_archive_pass": passed, "exact_parent_terminal_boundary_replay": True,
            "per_domain": metrics, "per_document": rows}


def build(plan, devices):
    model = packed.load_packed(PARENT, devices)
    with shared.olmo_layer_rope(model):
        fit = capture(model, plan["windows"]["fit"])
        drop, keep, donor, arrays, direct, detail = solve(model.model.layers[DEPTH].mlp, fit)
        del fit
        held = capture(model, plan["windows"]["check"])
        witnessed = check(model, held, arrays, direct)
        del held
    shared.save(REPORT / "archive_check.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "fit": detail,
        "drop": drop.tolist(), "surviving_donors_in_original_coordinates": keep[donor].tolist(), **witnessed,
    })
    widths = [l.mlp.intermediate_size for l in model.model.layers]
    widths[DEPTH] -= DROP
    changed = {f"model.layers.{DEPTH}.mlp.{side}.weight": array.cpu().contiguous() for side, array in arrays.items()}
    del model, arrays, direct, drop, keep, donor
    gc.collect()
    torch.cuda.empty_cache()
    exporter = prior.previous.exporter
    path = OUT / ROLE
    if not path.exists():
        with patch.multiple(exporter, PARENT=PARENT, OUT=OUT, ROLE=ROLE):
            exporter.export({"parameters": TARGET}, changed, widths)
    index = base.read(path / first.INDEX)["weight_map"]
    for key, value in changed.items():
        with safe_open(path / index[key], framework="pt", device="cpu") as shard:
            if not exact(value, shard.get_tensor(key)):
                raise ValueError("Native FFN archive approximation changed physically")
    shared.save(REPORT / "construction.json", {"manifest_sha256": shared.sha256(path / MANIFEST),
                "archive_check_sha256": shared.sha256(REPORT / "archive_check.json"),
                "changed_tensors": sorted(changed), "rewritten_shards": sorted({index[k] for k in changed})})
    print("Frozen final FFN archive gate", witnessed["predevelopment_archive_pass"], witnessed["per_domain"], flush=True)


def audit(record, screen):
    path = OUT / ROLE
    with ExitStack() as scope, patch.object(prior.previous, "PARENT", PARENT):
        old = verified_checkpoint(PARENT, scope)
        current = verified_checkpoint(path, scope)
        unchanged, count = remaining_tensors(path, old, current, record)
        n = current.parameter_count()
        if n != TARGET or old.parameter_count() - n != SAVE:
            raise ValueError("Physical FFN channel count failed")
        down_key = f"model.layers.{DEPTH}.mlp.down_proj.weight"
        original_down = old.tensor(down_key)
        keep = torch.arange(original_down.shape[1])
        keep = keep[~torch.isin(keep, torch.tensor(screen["drop"]))]
        donors = torch.isin(keep, torch.tensor(screen["surviving_donors_in_original_coordinates"]))
        if not exact(original_down[:, keep[~donors]], current.tensor(down_key)[:, ~donors]):
            raise ValueError("Changed a down column outside the preselected donor pool")
        for part in LAYERS[:2]:
            key = f"model.layers.{DEPTH}.mlp.{part}.weight"
            if not exact(old.tensor(key)[keep], current.tensor(key)):
                raise ValueError("Changed the active BF16 gate/up weights")
    shared.save(REPORT / "physical_audit.json", {"parameters": n, "saved": SAVE,
                "unaffected_shard_tensors_bit_exact": count, "immutable_files": unchanged,
                "construction_sha256": shared.sha256(REPORT / "construction.json")})


@torch.inference_mode()
def run(plan, devices):
    outcome = REPORT / "outcome.json"
    if outcome.exists() and base.read(outcome)["finished"]:
        return
    path = REPORT / "construction.json"
    if not path.exists():
        build(plan, devices)
    record = base.read(path)
    screen = base.read(REPORT / "archive_check.json")
    if (record["archive_check_sha256"] != shared.sha256(REPORT / "archive_check.json") or
            record["manifest_sha256"] != shared.sha256(OUT / ROLE / MANIFEST)):
        raise ValueError("A sealed FFN physical or archive check changed")
    if not (REPORT / "physical_audit.json").exists():
        audit(record, screen)
    if not screen["predevelopment_archive_pass"]:
        shared.save(outcome, {"archive_check_pass": False, "selected": None, "independent_pass": False,
                              "original_utility": None, "finished": True})
        return
    package = OUT / ROLE
    self_report = REPORT / ROLE
    model = packed.load_packed(package, devices)
    tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
    native = base.read(shared.REPORT / "protocol.json")
    with shared.olmo_layer_rope(model):
        if not (self_report / "admission.json").exists():
            with patch.object(prior.evaluator, "REPORT", REPORT):
                prior.evaluator.native_development(model, ROLE, tokenizer, native)
        accepted = base.read(self_report / "admission.json")["admitted"]
        independent = {}
        if accepted:
            if not (self_report / "holdout.json").exists():
                with patch.object(shared, "REPORT", REPORT):
                    shared.save(self_report / "holdout.json", shared.evaluate(model, tokenizer, native, ROLE, "holdout"))
            independent = base.read(self_report / "holdout.json")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(input_trial, REPORT=REPORT, ROLE=ROLE):
        input_trial.language_pairs(native, independent)
    passed = len(independent) == 3 and all(v["passes_2pct"] for v in independent.values())
    final = None
    if passed:
        with patch.object(anchors, "load", packed.load_packed), patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([ROLE], devices)
        final = base.read(self_report / "original_utility/quality_gate_decisions.json")[ROLE]["qualification"]
    shared.save(outcome, {"archive_check_pass": True, "selected": ROLE if accepted else None,
                          "independent_pass": passed, "original_utility": final, "finished": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    stage = parser.parse_args().stage
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = freeze(devices)
    print("Frozen final FFN archive protocol", shared.sha256(REPORT / "protocol.json"), TARGET, flush=True)
    if stage == "run":
        with ExitStack() as scope:
            for d in devices:
                fd = scope.enter_context((base.ROOT.parent / f"cuda{d.index}.lease").open("r+"))
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)
