"""Fold a calibrated deleted SwiGLU response into an unchanged multilingual FFN mask."""

import argparse
import csv
import gc
import gzip
import json
import math
import shutil
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256 as digest
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_anchored_ffn import REPORT as ANCHOR, REVISION, earlier_708, host, old_c4_hosts_and_texts
from score_qwen15b_ffn_ridge_fold import calibration
from score_qwen15b_multilingual_ffn import ENGLISH, OPUS_TEST, REPORT as BALANCED_REPORT, SETTINGS, VALIDATION
from score_qwen15b_multilingual_ffn import check_rows, formal, language, text_keys
from score_qwen15b_multilingual_subspace import dataset
from score_qwen15b_vocab_subspace import ASSETS, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = ANCHOR.parent / "qwen15b_multilingual_ffn_fold"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_fold_ffn")
ARM, CONTROL, TEACHER = "folded", "balanced_response", "teacher"
BLIND_HASH = "00b164e59df49df5dc1df170db99bb0d9207a6329cb9272ed8b6ef7a55058359"
DONORS, RIDGE, COLUMN_CAP, BODY_CAP = 256, .10, .03, .003


def next_holdout(args, first, second, tok, train_text):
    opus, recipes = {}, {}
    for lang, spec in read(VALIDATION)["cohorts"].items():
        source, old_path = Path(spec["path"]), Path(first["old_opus"][lang]["path"])
        if sha256(source) != spec["sha256"] or sha256(old_path) != first["old_opus"][lang]["sha256"]:
            raise ValueError("Changed original OPUS split files")
        prior = {v["id"] for v in first["new_opus"][lang]["selection"]}
        prior.update(v["id"] for v in second["opus_new"][lang]["holdout"])
        rows = list(read_jsonl(source))
        forbidden = set(train_text[lang]).union(*(text_keys(v["text"]) for v in read_jsonl(old_path)),
                                                *(text_keys(v["text"]) for v in rows if v["id"] in prior))
        ordered = sorted(rows, key=lambda r: digest(f"qwen-fold-ffn-opus-v1/{r['id']}".encode()).digest())
        windows = []
        for row in ordered:
            if row["id"] in prior or forbidden.intersection(text_keys(row["text"])):
                continue
            ids = tok.encode(row["text"], add_special_tokens=False).ids[:512]
            if len(ids) >= 32:
                windows.append((row["id"], ids))
            if len(windows) == 48:
                break
        if len(windows) < 24:
            raise ValueError("Fewer than 24 distinct unused original OPUS documents")
        opus[lang] = windows
        recipes[lang] = {"path": str(source), "sha256": spec["sha256"],
                         "docs": [{"id": key, "hash": token_hash(ids), "tokens": len(ids) - 1} for key, ids in windows]}
    source = args.work / "c4_validation_shard05.gz"
    if sha256(source) != BLIND_HASH:
        raise ValueError("The unused C4 validation shard05 changed")
    blocked, blocked_text, source_hashes = old_c4_hosts_and_texts()
    for row in (*second["c4_new"]["train"], *second["c4_new"]["blind_validation"]):
        blocked.add(row["host"])
        blocked_text.add(row["text_sha256"])
    with gzip.open(source, "rt", encoding="utf-8") as file:
        contents = [(i, json.loads(line)) for i, line in enumerate(file)]
    contents.sort(key=lambda r: digest(f"qwen-fold-ffn-c4-v1/{r[0]}".encode()).digest())
    web, records = [], []
    for i, row in contents:
        domain = host(row)
        hashed = digest(row["text"].strip().encode()).hexdigest()
        if not domain or domain in blocked or hashed in blocked_text:
            continue
        tokens = tok.encode(row["text"], add_special_tokens=False).ids[:2048]
        if len(tokens) < 1024:
            continue
        blocked.add(domain)
        blocked_text.add(hashed)
        name = f"c4-val-fold-05-{i:06d}"
        records.append({"id": name, "host": domain, "source_text_sha256": hashed,
                        "hash": token_hash(tokens), "tokens": len(tokens) - 1})
        web.append((name, tokens))
        if len(web) == 128:
            break
    if len(web) != 128:
        raise ValueError("Incomplete independent host-disjoint C4 sample")
    recipes["blind_c4"] = {"path": str(source), "sha256": BLIND_HASH, "docs": records, "prior_sources": source_hashes,
        "url": f"https://huggingface.co/datasets/allenai/c4/resolve/{REVISION}/en/c4-validation.00005-of-00008.json.gz"}
    return recipes, {**opus, "blind_c4": web}


def freeze(args):
    prior, second = read(BALANCED_REPORT / "plan.json"), read(ANCHOR / "plan.json")
    construction = read(BALANCED_REPORT / "construction.json")
    tok = Tokenizer.from_file(str(Path(prior["source"]) / "tokenizer.json"))
    groups, _, _, train_text = dataset(tok, read(ENGLISH / "plan.json"))
    groups["en"] = groups["en"][:2]
    _, wiki = calibration(Path(prior["source"]))
    groups["wiki_en"] = wiki[:8]
    if any(token_hash(w) != prior["training"]["token_sha256"][lang] for lang, w in groups.items()):
        raise ValueError("Changed original 5,120 training positions")
    source = Path(next(path for path in second["c4_new"]["files"] if path.endswith("prefix.gz")))
    if sha256(source) != second["c4_new"]["files"][str(source)]:
        raise ValueError("Changed pinned official C4 train prefix")
    rows = second["c4_new"]["train"]
    selected = {int(r["id"].rsplit("-", 1)[1]): r for r in rows}
    groups["web_c4"] = []
    with gzip.open(source, "rt", encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i in selected:
                row = json.loads(line)
                tokens = tok.encode(row["text"], add_special_tokens=False).ids[:512]
                if token_hash(tokens) != selected[i]["token_sha256"]:
                    raise ValueError("Changed exact C4 training window")
                groups["web_c4"].append(tokens)
            if len(groups["web_c4"]) == len(selected):
                break
    if len(groups["web_c4"]) != len(selected):
        raise ValueError("4 official C4 train documents are required")
    fit, probe = {}, {}
    for domain, docs in groups.items():
        reserve = 2 if domain == "wiki_en" else 1
        fit[domain], probe[domain] = docs[:-reserve], docs[-reserve:]
    spec, new_data = next_holdout(args, prior, second, tok, train_text)
    files = [BALANCED_REPORT / p for p in ("plan.json", "construction.json", "old_opus/per_document.csv")]
    files += [ANCHOR / p for p in ("plan.json", "construction.json", "new_blind/per_document.csv")]
    files += [Path(__file__), Path("scripts/score_qwen15b_multilingual_ffn.py"), VALIDATION, OPUS_TEST]
    return {**prior, "device": args.device, "work": str(args.work),
            "parameters": {**prior["parameters"], ARM: prior["parameters"][CONTROL]},
            "balanced_source": str(Path(prior["work"]) / CONTROL), "balanced_files": construction["files"][CONTROL],
            "heldout_selection": spec, "references": {str(p): sha256(p) for p in files},
            "window_audit": {name: {k: {"positions": sum(map(len, rows)), "sha256": token_hash(rows)} for k,rows in values.items()}
                             for name, values in (("fit", fit), ("audit_only", probe))},
            "fit": {"donor_count": DONORS, "ridge_fraction": RIDGE, "column_cap": COLUMN_CAP, "layer_cap": BODY_CAP,
                    "rule": "on balanced student's actual normalized FFN inputs, predict teacher removed SwiGLU "
                    "activations from 256 existing kept columns, chosen by average normalized cross-correlation "
                    "against removed outputs; solve standardized ridge with eight equally weighted training domains "
                    "and inverse target RMS per domain, then fold into the existing BF16 down weights only",
                    "audit_acceptance": "native BF16 held-aside local loss improves at least 5% on C4, at least 6 "
                    "of 8 training domains improve, no domain loses >1%, and total relative audit error falls >=3%"}}, fit, probe, new_data


@torch.inference_mode()
def capture(model, removed_weights, groups):
    output = [[] for _ in model.model.layers]
    pending = {}
    with ExitStack() as stack:
        for i, layer in enumerate(model.model.layers):
            gate, up, _ = removed_weights[i]

            def input_hook(mod, args, idx=i, g=gate, u=up):
                pending[idx] = mod.act_fn(linear(args[0], g)) * linear(args[0], u)

            def down_hook(_module, args, idx=i):
                kept = args[0].flatten(0, 1).contiguous()
                removed = pending.pop(idx).flatten(0, 1).contiguous()
                output[idx].append((kept, removed))

            stack.callback(layer.mlp.register_forward_pre_hook(input_hook).remove)
            stack.callback(layer.mlp.down_proj.register_forward_pre_hook(down_hook).remove)
        for domain, rows in groups.items():
            model.model(input_ids=torch.tensor(rows, device=model.device), use_cache=False)
            print("Fold native training probe", domain, sum(map(len, rows)), flush=True)
    if pending or any(len(layer) != len(groups) for layer in output):
        raise ValueError("Incomplete actual balanced student SwiGLU traces")
    return output


@torch.inference_mode()
def correction(fit, audit, old, dropped_down, labels):
    project = dropped_down.float()
    up = project.square().sum(0)
    scores = torch.zeros(old.size(1), device=old.device)
    for h, x in fit:
        h, x = h.float(), x.float()
        scale = h.norm(dim=0)[:, None] * x.norm(dim=0)[None, :]
        corr = (h.T @ x) / scale.clamp_min(1e-15)
        scores += (corr.square() * up).sum(1)
    ids = scores.argsort(descending=True, stable=True)[:DONORS].sort().values
    features = [h.index_select(1, ids).float() for h, _ in fit]
    variance = torch.stack([h.square().mean(0) for h in features]).mean(0).sqrt().clamp_min(1e-9)
    gram = torch.zeros((DONORS, DONORS), device=old.device)
    rhs = torch.zeros((DONORS, project.size(1)), device=old.device)
    for hidden, (_, removed) in zip(features, fit, strict=True):
        x = hidden / variance
        y = removed.float()
        target_scale = ((y @ project.T).square().sum() / len(y)).clamp_min(1e-8)
        gram += (x.T @ x) / (len(y) * target_scale)
        rhs += (x.T @ y) / (len(y) * target_scale)
    gram.diagonal().add_(RIDGE * gram.diagonal().mean())
    coefficient = torch.linalg.solve(gram, rhs)
    correction = project @ (coefficient / variance[:, None]).T
    kept = old.index_select(1, ids)
    column_ratio = COLUMN_CAP * kept.float().norm(dim=0) / correction.norm(dim=0).clamp_min(1e-15)
    correction *= column_ratio.clamp_max(1)
    correction *= (BODY_CAP * old.float().norm() / correction.norm().clamp_min(1e-15)).clamp_max(1)
    updated = old.clone()
    updated[:, ids] = (kept.float() + correction).to(torch.bfloat16)
    ratios, metrics = [], {}
    for domain, (h, x) in zip(labels, audit, strict=True):
        expected = linear(h, old).float() + linear(x, dropped_down).float()
        baseline = linear(x, dropped_down).float().square().sum().clamp_min(1e-20)
        after = (linear(h, updated).float() - expected).square().sum()
        relative_error = float(after / baseline)
        ratios.append(relative_error)
        metrics[domain] = relative_error
    good = (metrics["web_c4"] <= .95 and max(ratios) <= 1.01 and sum(r < 1 for r in ratios) >= 6
            and sum(ratios) / len(ratios) <= .97)
    modified = (kept.view(torch.int16) != updated[:, ids].contiguous().view(torch.int16)).any(dim=0)
    return (updated if good else old), {"written": good, "audit_ratio_by_domain": metrics,
         "real_bf16_changed_existing_columns": int(modified.sum()) if good else 0, "max_temporary_fit_coefficients": coefficient.numel()}


@torch.inference_mode()
def build(args, plan, fit, probe):
    baseline = Path(plan["balanced_source"])
    if any(hash_weight(baseline / name) != h for name, h in plan["balanced_files"].items()):
        raise ValueError("Frozen balanced FFN physical file changed")
    model = model_for(args, CONTROL)
    source = Path(plan["source"])
    masks = read(BALANCED_REPORT / "construction.json")["masks"][CONTROL]
    removed = []
    with safe_open(source / "model.safetensors", framework="pt") as original:
        for i, cut in enumerate(masks):
            cfg = f"model.layers.{i}.mlp"
            values = [original.get_tensor(f"{cfg}.{key}_proj.weight") for key in ("gate", "up", "down")]
            removed.append(tuple(value.index_select(dim, torch.tensor(cut)).to(args.device)
                                 for value, dim in zip(values, (0, 0, 1), strict=True)))
    train, validation = capture(model, removed, fit), capture(model, removed, probe)
    state = load_file(baseline / "model.safetensors")
    notes = []
    for i, block in enumerate(model.model.layers):
        new, stats = correction(train[i], validation[i], block.mlp.down_proj.weight, removed[i][2], list(fit))
        notes.append({"layer": i, **stats})
        if stats["written"]:
            state[f"model.layers.{i}.mlp.down_proj.weight"] = new.cpu()
        train[i] = validation[i] = None
    audit = {"plan_sha256": sha256(args.report / "plan.json"), "layers": notes,
             "written_layers": sum(row["written"] for row in notes), "gradients": 0}
    save(args.report / "training_audit.json", audit)
    print("Balanced mask fold accepted layers", audit["written_layers"], flush=True)
    del model, train, validation
    gc.collect()
    torch.cuda.empty_cache()
    if not audit["written_layers"]:
        return None
    path = args.work / ARM
    path.mkdir(exist_ok=True)
    for name in (*ASSETS, *[v for v in FILES if v != "model.safetensors"], "vocabulary.safetensors"):
        shutil.copyfile(baseline / name, path / name)
    storage = path / "model.safetensors"
    pending = storage.with_suffix(".partial")
    save_file(state, pending, metadata={"format": "pt"})
    pending.replace(storage)
    with safe_open(storage, framework="pt") as body, safe_open(path / "vocabulary.safetensors", framework="pt") as vocab:
        count = sum(math.prod(f.get_slice(k).get_shape()) for f in (body, vocab) for k in f.keys())
        if count != plan["parameters"][ARM] or not all(body.get_tensor(k).view(torch.int16).equal(v.view(torch.int16))
                                                      for k, v in state.items()):
            raise ValueError("Changed saved BF16 positions or exact budget")
    mapping = read(path / "mapping.json")
    mapping.update(plan_sha256=sha256(args.report / "plan.json"), model_sha256=hash_weight(storage))
    save(path / "mapping.json", mapping)
    record = {"plan_sha256": sha256(args.report / "plan.json"), "same_masks": True, "parameters": count,
              "files": {ARM: {k: hash_weight(path / k) for k in (*FILES, "vocabulary.safetensors")}},
              "training_audit_sha256": sha256(args.report / "training_audit.json")}
    save(args.report / "construction.json", record)
    return record


def score(args, plan, data, shared=False):
    directory = args.report / ("shared_opus" if shared else "new_blind")
    directory.mkdir(exist_ok=True)
    source = Path(plan["source"])
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    prior = earlier_708() if shared else {key: {} for key in data}
    roles = (ARM,) if shared else (TEACHER, CONTROL, ARM)
    for role in roles:
        model = load_checkpoint(source, args.device) if role == TEACHER else model_for(args, role)
        for key in prior:
            if shared:
                task = f"wiki_opus_{key}"
                packed = args.work / "shared"
                packed.mkdir(exist_ok=True)
                link = packed / f"{task}.jsonl"
                previous = Path(plan["old_opus"][key]["path"])
                if not link.exists():
                    link.symlink_to(previous.resolve())
                if sha256(link) != plan["old_opus"][key]["sha256"]:
                    raise ValueError("Changed the original OPUS source or its replay")
                inputs = task_inputs(packed, task, tok, SETTINGS, SETTINGS, None)
            else:
                limit = 2048 if key == "blind_c4" else 512
                inputs = list(batches([p for name, ids in data[key] for p in wiki_windows(name, ids, limit)], SETTINGS["tokens_per_batch"]))
            prior[key][role] = score_task(model, inputs, SETTINGS["logits_chunk"], True)
            if len(prior[key][role]) != (plan["old_opus"][key]["documents"] if shared else len(data[key])):
                raise ValueError("One fixed blind set is incomplete")
            print("Fold holdout forward", role, key, len(prior[key][role]), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary, per_doc = [], []
    for key, rows in prior.items():
        for ref in (TEACHER, CONTROL):
            check_rows(rows[ARM], rows[ref])
            ppl, delta, lo, hi = relative(rows[ARM], rows[ref])
            summary.append({"cohort": key, "reference": ref, "items": len(rows[ARM]), "ppl": ppl,
                            "relative_percent": delta, "lower": lo, "upper": hi})
        per_doc.extend({"cohort": key, "id": r["id"], "tokens": r["tokens"],
                        **{f"{role}_nll": values[i]["nll"] for role, values in rows.items()}}
                       for i, r in enumerate(rows[ARM]))
    csv_save(directory / "summary.csv", summary)
    csv_save(directory / "per_document.csv", per_doc)


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan, fit, probe, data = freeze(args)
    path = args.report / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Changed frozen fold rule, masks or evaluation documents")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    control = args.work / CONTROL
    if not control.exists():
        control.symlink_to(Path(plan["balanced_source"]).resolve(), target_is_directory=True)
    build_path = args.report / "construction.json"
    physical = read(build_path) if build_path.exists() else build(args, plan, fit, probe)
    if physical is None:
        return
    if physical["plan_sha256"] != sha256(path) or any(hash_weight(args.work / ARM / name) != h
                                                    for name, h in physical["files"][ARM].items()):
        raise ValueError("Changed the fixed closed-form candidate")
    score(args, plan, data)
    score(args, plan, data, shared=True)
    eligible = language(args, plan, "development", [ARM])
    if eligible:
        language(args, plan, "independent", eligible)
    formal(args, plan, physical, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    run(parser.parse_args())
