"""Forward-only, fixed-budget, worst-window FFN thinning of the qualified 32B checkpoint."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from safetensors import safe_open
from torch import nn
from tokenizers import Tokenizer

import olmo32b_last_ffn_archive_fold as previous
import olmo32b_rank128_c4_low_data as archived
from audit_olmo32b_rank_role_exchange import exact, remaining_tensors, verified_checkpoint


packed, base, shared, first, anchors, prior = (previous.packed, previous.base, previous.shared,
                                               previous.first, previous.anchors, previous.prior)
PARENT, MANIFEST = previous.PARENT, previous.MANIFEST
REPORT = previous.REPORT.with_name("ffn_window_minimax64")
OUT = previous.OUT.with_name(REPORT.name)
ROLE = "rank128_ffn_window_minimax64"
BANDS = (tuple(range(48, 52)), tuple(range(52, 56)), tuple(range(56, 60)), tuple(range(60, 64)))
BLOCK, NOMINEES, WIDTH = 16, 3, 5120
SAVE = BLOCK * len(BANDS) * WIDTH * 3
TARGET = packed.TARGET - SAVE
STAGES = ("fit", "check")
DOMAINS = ("pg19_train", "c4_train")
LIMITS = {"domain_mean_nll": 0.0001, "worst_document_nll": 0.001, "domain_mean_kl": 0.00003}
PARTS = ("gate_proj", "up_proj", "down_proj")
SALT = "ffn-window-minimax64-prospective-v1"


def archive_windows():
    c4_source = archived.SOURCE
    parent_c4 = archived.REPORT / "natural_fit_windows.json"
    earlier_fold = previous.REPORT / "protocol.json"
    earlier_direct = previous.REPORT.with_name("last_ffn_archive_direct64") / "protocol.json"
    c4_used = base.read(parent_c4)
    old_fit = base.read(earlier_fold)["windows"]
    c4_old = [r for stage in old_fit.values() for r in stage if r["domain"] == "c4_train"]
    c4_old += [r for r in base.read(earlier_direct)["windows"] if r["domain"] == "c4_train"]
    excluded_ids = {r["document"] for r in c4_used} | {r["id"] for r in c4_old}
    excluded_hosts = {r["host"] for r in c4_used + c4_old}
    excluded_hashes = {r["normalized_document_sha256"] for r in c4_used} | {r["source_sha256"] for r in c4_old}
    windows = {stage: {domain: [] for domain in DOMAINS} for stage in STAGES}
    pg_source = previous.archive.PG_ARCHIVE
    pg = base.read(pg_source)["training"]["books"]
    if len(pg) != 2:
        raise ValueError("Expected two archived official PG training books")
    for stage, offsets in zip(STAGES, ((1280, 1408), (1536, 1664)), strict=True):
        for r in pg:
            for offset in offsets:
                ids = r["ids"][offset:offset + 129]
                if len(ids) != 129:
                    raise ValueError("Archived PG window is incomplete")
                windows[stage]["pg19_train"].append({"id": f"{r['id']}/{offset}", "book": r["id"],
                                                        "offset": offset, "source_sha256": r["source_sha256"],
                                                        "ids": ids})
    c4 = base.read(c4_source)

    def order(row):
        return hashlib.sha256(f"{SALT}/{row['document']}/{row['position']}".encode()).digest()

    selected = []
    for r in sorted(c4, key=order):
        document, host, digest = r["document"], r["host"], r["normalized_document_sha256"]
        if document in excluded_ids or host in excluded_hosts or digest in excluded_hashes or len(r["ids"]) != 64:
            continue
        if not document.startswith("official-c4-en-train-00000/"):
            raise ValueError("Expected official C4 train archive only")
        selected.append({"id": document, "host": host, "source_sha256": digest,
                         "offset": r["position"] - 64, "ids": [*r["ids"], r["target"]]})
        excluded_ids.add(document)
        excluded_hosts.add(host)
        excluded_hashes.add(digest)
        if len(selected) == 16:
            break
    if len(selected) != 16:
        raise ValueError("Expected sixteen unused C4 document identities and hosts")
    for i, stage in enumerate(STAGES):
        windows[stage]["c4_train"] = selected[i * 8:(i + 1) * 8]
    return windows, (pg_source, c4_source, parent_c4, earlier_fold, earlier_direct)


def freeze(devices):
    qualified = packed.REPORT / "outcome.json"
    if (base.read(qualified) != {"selected": packed.ROLE, "independent_pass": True,
                                "original_utility": "pass", "finished": True} or
            base.read(PARENT / MANIFEST)["physical_parameters"] != packed.TARGET):
        raise ValueError("Parent must be the qualified packed 32B checkpoint")
    windows, archives = archive_windows()
    sources = [Path(__file__), Path(previous.__file__), Path(packed.__file__),
               Path(prior.previous.exporter.__file__), qualified, PARENT / MANIFEST, PARENT / first.INDEX,
               PARENT / "overlay.json", PARENT / "tokenizer.json", shared.REPORT / "protocol.json", *archives]
    plan = {"sources_sha256": {str(path): shared.sha256(path) for path in sources},
            "devices": list(map(str, devices)), "parent": str(PARENT), "windows": windows,
            "bands": [list(band) for band in BANDS], "channels_per_band": BLOCK, "nominees_per_band": NOMINEES,
            "physical_parameters": TARGET, "channels_removed": BLOCK * len(BANDS), "saved_parameters": SAVE,
            "model_input_positions_per_split": 1024, "new_text_scans": 0, "teacher_forwards": 0, "backward_passes": 0,
            "selection": "On one original parent FIT traversal per domain at most, rank channels using the worst "
                         "per-window top-eight mean token energy of the real gate times down column norm squared, "
                         "normalized per token by native down projection output squared norm. Select the bottom 16 "
                         "in each layer. Within each depth band, keep the best three layers by worst FIT window native "
                         "post-FFN RMS output relative MSE from removing their summed contribution from the captured "
                         "parent down output (subtraction is a nomination proxy). Process four bands in increasing "
                         "depth, always testing actual shortened BF16 projections together with the existing winning "
                         "earlier bands. Select minimum of max across individual FIT windows of positive mean gold NLL "
                         "change plus mean full vocabulary KL to the original parent, then maximum document KL, then "
                         "lower index. Fixed equal-budget comparison independently takes the first local nominee of "
                         "each band, and sees CHECK only as a mechanism control. No CHECK result may alter candidates.",
            "archive_gate": {"limits_nat_per_position": LIMITS, "aggregation": "Check candidate against exact frozen "
                             "parent on all independent CHECK windows, require each domain mean gold NLL and full "
                             "vocabulary KL, and each individual window mean gold NLL, to be within the limits."},
            "qualification": "Only on CHECK pass, cold native reload, all three original development panels plus "
                             "complete cache/uncached generation parity. Then original independent language panels "
                             "if admitted, and complete trusted original 60 Wiki and 5,934 utility items if passed."}
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("Locked minimax protocol changed")
    else:
        shared.save(lock, plan)
    return plan


def grouped(ids, model):
    device = model.get_input_embeddings().weight.device
    return torch.tensor([row["ids"] for row in ids], device=device, dtype=torch.long)


def readout(model, tokens):
    out = model.model(input_ids=tokens[:, :-1].contiguous(), use_cache=False).last_hidden_state
    return model.lm_head(out).float().log_softmax(-1)


def nominations(model, windows):
    layers = model.model.layers
    activations, scores, captured = {}, {}, {}
    for domain in DOMAINS:
        with ExitStack() as stack:
            for i in (i for band in BANDS for i in band):
                mlp = layers[i].mlp
                stack.callback(mlp.down_proj.register_forward_hook(
                    lambda _, args, output, i=i: captured.__setitem__(i, (args[0].detach(), output.detach()))).remove)
            readout_parent = readout(model, grouped(windows[domain], model))
        for i, (h, d) in captured.items():
            weight = layers[i].mlp.down_proj.weight
            denom = d.float().square().sum(-1).clamp_min(1e-6)
            token_energy = h.float().square().div_(denom[..., None])
            tail = token_energy.topk(8, dim=1).values.mean(1).amax(0)
            scores[i] = torch.maximum(scores.get(i, torch.zeros_like(tail)), tail)
            activations.setdefault(i, {})[domain] = (h, d)
        captured = {}
        yield domain, readout_parent
    nominees = {}
    for band in BANDS:
        for i in band:
            layer = layers[i]
            weights = layer.mlp.down_proj.weight
            score = scores[i] * weights.float().square().sum(0)
            drop = score.argsort(stable=True)[:BLOCK].sort().values
            rms = layer.post_feedforward_layernorm
            errs = {}
            for domain in DOMAINS:
                h, d = activations[i][domain]
                # Nomination proxy only. Interventions below recompute the shortened BF16 GEMM.
                removed = h[..., drop].float() @ weights[:, drop].float().T
                p = rms(d).float()
                q = rms((d.float() - removed).bfloat16()).float()
                errs[domain] = ((p - q).square().mean((1, 2)) / p.square().mean((1, 2)).clamp_min(1e-12)).tolist()
            nominees[i] = {"drop": drop.tolist(), "per_window_local_relative_mse": errs,
                           "max_local_relative_mse": max(max(v) for v in errs.values())}
    yield "nominees", nominees


def sliced(mlp, remove):
    indices = torch.arange(mlp.intermediate_size, device=mlp.gate_proj.weight.device)
    keep = indices[~torch.isin(indices, torch.tensor(remove, device=indices.device))]
    return (mlp.gate_proj.weight[keep].detach().contiguous(), mlp.up_proj.weight[keep].detach().contiguous(),
            mlp.down_proj.weight[:, keep].detach().contiguous())


def install(stack, mlp, matrices):
    for attr, weight in zip(PARTS, matrices, strict=True):
        result = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype, device="meta")
        result.weight = nn.Parameter(weight, requires_grad=False)
        stack.enter_context(patch.object(mlp, attr, result.eval()))
    stack.enter_context(patch.object(mlp, "intermediate_size", matrices[0].shape[0]))


def comparison(model, windows, parent, matrices):
    per_window, domains = {}, {}
    with ExitStack() as stack:
        for i, weights in matrices.items():
            install(stack, model.model.layers[i].mlp, weights)
        for domain in DOMAINS:
            tokens = grouped(windows[domain], model)
            q = readout(model, tokens)
            p, posterior = parent[domain]
            labels = tokens[:, 1:, None]
            nll = (p.gather(-1, labels) - q.gather(-1, labels)).mean((1, 2), dtype=torch.float64)
            kl = (posterior * (p - q)).sum(-1, dtype=torch.float64).mean(-1).clamp_min(0)
            domains[domain] = {"mean_nll": float(nll.mean()), "mean_kl": float(kl.mean()),
                               "max_document_nll": float(nll.max()), "max_document_kl": float(kl.max())}
            for row, dn, k in zip(windows[domain], nll.tolist(), kl.tolist(), strict=True):
                per_window[row["id"]] = {"domain": domain, "nll": dn, "kl": k}
    worst = max(max(0, row["nll"]) + row["kl"] for row in per_window.values())
    return {"objective": worst, "worst_document_kl": max(r["kl"] for r in per_window.values()),
            "domains": domains, "per_window": per_window}


def select(model, fit):
    references = dict(nominations(model, fit))
    stats = references.pop("nominees")
    parents = {k: (v, v.exp()) for k, v in references.items()}
    selected, control, scores = {}, {}, []
    for band in BANDS:
        ranks = sorted(band, key=lambda i: (stats[i]["max_local_relative_mse"], i))[:NOMINEES]
        matrices = {i: sliced(model.model.layers[i].mlp, stats[i]["drop"]) for i in ranks}
        trials = {i: comparison(model, fit, parents, selected | {i: matrices[i]}) for i in ranks}
        winner = min(ranks, key=lambda i: (trials[i]["objective"], trials[i]["worst_document_kl"], i))
        selected[winner] = matrices[winner]
        control[ranks[0]] = matrices[ranks[0]]
        scores.append({"band": list(band), "local_order_top3": ranks, "winner": winner, "trials": trials})
        print("FIT band", band, "local", ranks, "native", winner, "objectives",
              {i: trials[i]["objective"] for i in ranks}, flush=True)
    return selected, control, stats, scores


def archive_check(model, windows, selected, control):
    parents = {}
    for domain in DOMAINS:
        p = readout(model, grouped(windows[domain], model))
        parents[domain] = (p, p.exp())
    a = comparison(model, windows, parents, selected)
    b = comparison(model, windows, parents, control) if set(selected) != set(control) else a
    d = a["domains"]
    accepted = all(v["mean_nll"] <= LIMITS["domain_mean_nll"] and v["mean_kl"] <= LIMITS["domain_mean_kl"] and
                   v["max_document_nll"] <= LIMITS["worst_document_nll"] for v in d.values())
    return {"predevelopment_archive_pass": accepted, "minimax": a, "local_proxy_control": b}


def build(plan, devices):
    started = perf_counter()
    model = packed.load_packed(PARENT, devices)
    with shared.olmo_layer_rope(model):
        candidate, control, stats, scores = select(model, plan["windows"]["fit"])
        chosen = {i: stats[i]["drop"] for i in candidate}
        ctrl = {i: stats[i]["drop"] for i in control}
        shared.save(REPORT / "frozen_selection.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                    "chosen": chosen, "proxy_control": ctrl, "local_screen": stats, "cumulative_native_fit": scores})
        check = archive_check(model, plan["windows"]["check"], candidate, control)
        shared.save(REPORT / "archive_check.json", {"selection_sha256": shared.sha256(REPORT / "frozen_selection.json"),
                    **check})
        print("CHECK", check["predevelopment_archive_pass"], check["minimax"]["domains"], flush=True)
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    weights = {}
    for i, pieces in candidate.items():
        widths[i] -= BLOCK
        for part, value in zip(PARTS, pieces, strict=True):
            weights[f"model.layers.{i}.mlp.{part}.weight"] = value.cpu().contiguous()
    del model, candidate, control, pieces
    gc.collect()
    torch.cuda.empty_cache()
    exporter = prior.previous.exporter
    checkpoint = OUT / ROLE
    if not checkpoint.exists():
        with patch.multiple(exporter, PARENT=PARENT, OUT=OUT, ROLE=ROLE):
            exporter.export({"parameters": TARGET}, weights, widths)
    index = base.read(checkpoint / first.INDEX)["weight_map"]
    for name, value in weights.items():
        with safe_open(checkpoint / index[name], framework="pt", device="cpu") as shard:
            if not exact(value, shard.get_tensor(name)):
                raise ValueError("Disk weights differ from actual native CHECK weights")
    shared.save(REPORT / "construction.json", {"manifest_sha256": shared.sha256(checkpoint / MANIFEST),
                "archive_check_sha256": shared.sha256(REPORT / "archive_check.json"),
                "changed_tensors": sorted(weights), "rewritten_shards": sorted({index[k] for k in weights}),
                "build_wall_seconds": perf_counter() - started, "ffn_widths": widths})


def audit():
    record = base.read(REPORT / "construction.json")
    selection = base.read(REPORT / "frozen_selection.json")
    screen = base.read(REPORT / "archive_check.json")
    checkpoint = OUT / ROLE
    if (selection["protocol_sha256"] != shared.sha256(REPORT / "protocol.json") or
            screen["selection_sha256"] != shared.sha256(REPORT / "frozen_selection.json") or
            record["archive_check_sha256"] != shared.sha256(REPORT / "archive_check.json") or
            record["manifest_sha256"] != shared.sha256(checkpoint / MANIFEST)):
        raise ValueError("Lock, training screen, or physical manifest changed")
    with ExitStack() as stack, patch.object(prior.previous, "PARENT", PARENT):
        old = verified_checkpoint(PARENT, stack)
        new = verified_checkpoint(checkpoint, stack)
        files, other_tensors = remaining_tensors(checkpoint, old, new, record)
        n = new.parameter_count()
        if n != TARGET or old.parameter_count() - n != SAVE:
            raise ValueError("Physical parameter accounting changed")
        for i, drop in selection["chosen"].items():
            forms = {part: f"model.layers.{i}.mlp.{part}.weight" for part in PARTS}
            width = old.tensor(forms["gate_proj"]).shape[0]
            indices = torch.arange(width)
            keep = indices[~torch.isin(indices, torch.tensor(drop))]
            for part, key in forms.items():
                parent = old.tensor(key)
                expected = parent[:, keep] if part == "down_proj" else parent[keep]
                if not exact(expected, new.tensor(key)):
                    raise ValueError("Live BF16 weight values changed")
    complete = lambda path: sum(f.stat().st_size for f in path.iterdir() if f.is_file())
    shared.save(REPORT / "physical_audit.json", {"construction_sha256": shared.sha256(REPORT / "construction.json"),
                "parameters": n, "saved_parameters": SAVE, "saved_tensor_bytes": SAVE * 2,
                "unchanged_files": files, "untouched_rewritten_shard_tensors": other_tensors,
                "parent_bundle_bytes": complete(PARENT), "candidate_bundle_bytes": complete(checkpoint)})


@torch.inference_mode()
def run(plan, devices):
    if (REPORT / "outcome.json").exists() and base.read(REPORT / "outcome.json")["finished"]:
        return
    if not (REPORT / "construction.json").exists():
        build(plan, devices)
    if not (REPORT / "physical_audit.json").exists():
        audit()
    # Inherit the unchanged original native release path after the locked archive gate.
    with patch.multiple(previous, REPORT=REPORT, OUT=OUT, ROLE=ROLE):
        previous.run(plan, devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    stage = parser.parse_args().stage
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = freeze(devices)
    print("Frozen width-aware FFN minimax", shared.sha256(REPORT / "protocol.json"), TARGET, flush=True)
    if stage == "run":
        with ExitStack() as scope:
            for device in devices:
                handle = scope.enter_context((base.ROOT.parent / f"cuda{device.index}.lease").open("r+"))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)
