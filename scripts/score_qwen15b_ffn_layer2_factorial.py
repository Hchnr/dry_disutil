"""Isolate stock BF16 layer-two channel swaps on the untouched OPUS/C4 cohorts."""

import argparse
import gc
import gzip
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_anchored_ffn import REPORT as ANCHOR
from score_qwen15b_multilingual_ffn import REPORT as BALANCED, SETTINGS, check_rows
from score_qwen15b_multilingual_ffn_fold import REPORT as FOLD
from score_qwen15b_vocab_subspace import ASSETS, FILES, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = ANCHOR.parent / "qwen15b_ffn_layer2_factorial"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_ffn_layer2_factorial")
SOURCE_ROLES = ("balanced", "anchored")
NEW_ROLES = ("only_layer2", "other_layers")
ROLES = (*SOURCE_ROLES, *NEW_ROLES)
KEYS = [f"model.layers.1.mlp.{part}_proj.weight" for part in ("gate", "up", "down")]


def freeze(args):
    balanced, anchor, guard = (read(path / "plan.json") for path in (BALANCED, ANCHOR, FOLD))
    a, b = read(BALANCED / "construction.json"), read(ANCHOR / "construction.json")
    if read(FOLD / "training_audit.json")["written_layers"] or (FOLD / "new_blind/summary.csv").exists():
        raise ValueError("The specified fresh cohorts must still be unopened")
    train_swaps = b["swaps"]
    pair = train_swaps[1]["swapped_restored_and_closed"]
    supports = a["masks"]["balanced_response"]
    if (len(pair) != 13 or sum(len(row["swapped_restored_and_closed"]) for row in train_swaps) != 50
            or set(b["masks"][1]) != (set(supports[1]) - {x for x, _ in pair}) | {y for _, y in pair}):
        raise ValueError("Changed original 13 physical layer 2 swap pairs")
    refs = [path / name for path in (BALANCED, ANCHOR, FOLD) for name in ("plan.json",)]
    refs += [BALANCED / "construction.json", ANCHOR / "construction.json", FOLD / "training_audit.json", Path(__file__)]
    plan = {"teacher": balanced["source"], "teacher_files": balanced["source_sha256"],
            "device": args.device, "work": str(args.work), "physical_parameters": 1519797248, "ffn_width": 8896,
            "swaps_layer2": pair, "swap_counts": {"balanced": 0, "anchored": 50, "only_layer2": 13, "other_layers": 37},
            "source_models": {"balanced": str(Path(balanced["work"]) / "balanced_response"),
                              "anchored": str(Path(anchor["work"]) / "anchored")},
            "source_model_files": {"balanced": a["files"]["balanced_response"], "anchored": b["files"]["anchored"]},
            "models": {"only_layer2": {"stock": "balanced", "layer2": "anchored"},
                       "other_layers": {"stock": "anchored", "layer2": "balanced"}},
            "data": guard["heldout_selection"], "settings": SETTINGS,
            "references": {str(v): sha256(v) for v in refs},
            "paired_contrasts": ["teacher", "balanced", "anchored", "other_layers", "only_layer2",
                                 "anchored+balanced vs only_layer2+other_layers (interaction in mean NLL)"]}
    return plan


def fixed_inputs(plan):
    tok = Tokenizer.from_file(str(Path(plan["teacher"]) / "tokenizer.json"))
    output = {}
    for key, recipe in plan["data"].items():
        source = Path(recipe["path"])
        if sha256(source) != recipe["sha256"]:
            raise ValueError("Changed any closed frozen validation source")
        expected = {row["id"]: row for row in recipe["docs"]}
        size = 2048 if key == "blind_c4" else 512
        if key == "blind_c4":
            with gzip.open(source, "rt", encoding="utf-8") as file:
                docs = {name: json.loads(line)["text"] for i, line in enumerate(file)
                        if (name := f"c4-val-fold-05-{i:06d}") in expected}
        else:
            docs = {row["id"]: row["text"] for row in read_jsonl(source) if row["id"] in expected}
        if docs.keys() != expected.keys():
            raise ValueError("Missing already-frozen physical source documents")
        prepared = []
        for item, record in expected.items():
            ids = tok.encode(docs[item], add_special_tokens=False).ids[:size]
            if token_hash(ids) != record["hash"] or len(ids) - 1 != record["tokens"]:
                raise ValueError("Changed exact pre-frozen checkout tokens or document boundary")
            prepared.extend(wiki_windows(item, ids, size))
        output[key] = list(batches(prepared, plan["settings"]["tokens_per_batch"]))
    return output


def build(args, plan):
    states = {}
    for role, value in plan["source_models"].items():
        source = Path(value)
        if any(hash_weight(source / name) != h for name, h in plan["source_model_files"][role].items()):
            raise ValueError("The original stock FFN checkpoints must remain byte-exact")
        states[role] = load_file(source / "model.safetensors")
        link = args.work / role
        if not link.exists():
            link.symlink_to(source.resolve(), target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError("Setup changed the physical stock checkpoint")
    if plan["source_model_files"]["balanced"]["vocabulary.safetensors"] != plan["source_model_files"]["anchored"]["vocabulary.safetensors"]:
        raise ValueError("Vocabulary BF16 factors must be unchanged across the factorial")
    false_keys = [key for key in states["balanced"]
                  if not states["balanced"][key].view(torch.int16).equal(states["anchored"][key].view(torch.int16))]
    if any(".mlp." not in key for key in false_keys) or not set(KEYS).issubset(false_keys):
        raise ValueError("Original byte changes extend outside expected FFN tensors")
    result = {}
    for role, recipe in plan["models"].items():
        stock = Path(plan["source_models"][recipe["stock"]])
        target_state = {**states[recipe["stock"]], **{key: states[recipe["layer2"]][key] for key in KEYS}}
        path = args.work / role
        path.mkdir(exist_ok=True)
        for name in (*ASSETS, "config.json", "mapping.json", "vocabulary.safetensors"):
            shutil.copyfile(stock / name, path / name)
        out = path / "model.safetensors"
        temporary = out.with_suffix(".partial")
        save_file(target_state, temporary, metadata={"format": "pt"})
        temporary.replace(out)
        with safe_open(out, framework="pt") as physical, safe_open(path / "vocabulary.safetensors", framework="pt") as extra:
            actual = sum(math.prod(f.get_slice(k).get_shape()) for f in (physical, extra) for k in f.keys())
            if (actual != plan["physical_parameters"] or set(physical.keys()) != set(target_state)
                    or any(not physical.get_tensor(k).view(torch.int16).equal(v.view(torch.int16)) for k, v in target_state.items())):
                raise ValueError("Changed any physical BF16 value at export")
        mapping = read(path / "mapping.json")
        mapping.update(plan_sha256=sha256(args.report / "plan.json"), model_sha256=hash_weight(out))
        save(path / "mapping.json", mapping)
        result[role] = {k: hash_weight(path / k) for k in (*FILES, "vocabulary.safetensors")}
        print("Stock physical FFN factorial", role, actual, result[role]["model.safetensors"], flush=True)
    record = {"plan_sha256": sha256(args.report / "plan.json"), "files": result, "teacher": plan["teacher"],
              "changed_tensors_vs_each_stock": KEYS, "parameters": plan["physical_parameters"]}
    save(args.report / "construction.json", record)
    return record


def score(args, plan):
    todo = fixed_inputs(plan)
    stages = (("priority_c4_ru", ("blind_c4", "ru")), ("other_opus", ("en", "ar", "hi", "ja", "zh")))
    for stage, names in stages:
        outcomes = defaultdict(dict)
        for role in ("teacher", *ROLES):
            target = args.work / "raw" / stage / f"{role}.json"
            if target.exists():
                scores = read(target)
            else:
                model = load_checkpoint(Path(plan["teacher"]), args.device) if role == "teacher" else model_for(args, role)
                wanted = 1543714304 if role == "teacher" else plan["physical_parameters"]
                if (sum(p.numel() for p in model.parameters()) != wanted or model.dtype != torch.bfloat16
                        or model.config.vocab_size != 151936 or any(layer.mlp.down_proj.in_features !=
                            (8960 if role == "teacher" else plan["ffn_width"]) for layer in model.model.layers)):
                    raise ValueError("Loaded candidate lost its original native BF16 entry point or intended width")
                scores = {}
                for key in names:
                    scores[key] = score_task(model, todo[key], plan["settings"]["logits_chunk"], True)
                    if len(scores[key]) != len(plan["data"][key]["docs"]):
                        raise ValueError("Incomplete fixed-slice physical BF16 results")
                    print("Layer2 native totals", stage, role, key, len(scores[key]), flush=True)
                target.parent.mkdir(exist_ok=True, parents=True)
                save(target, scores)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            for key, values in scores.items():
                outcomes[key][role] = values
        result, items = [], []
        for key, values in outcomes.items():
            for a, b in ((*[(arm, "teacher") for arm in ROLES], ("only_layer2", "balanced"),
                        ("anchored", "other_layers"), ("other_layers", "balanced"), ("anchored", "only_layer2"),
                        ("anchored", "balanced"))):
                check_rows(values[a], values[b])
                _, delta, lo, hi = relative(values[a], values[b])
                result.append({"cohort": key, "model": a, "reference": b, "items": len(values[a]), "relative_percent": delta,
                               "lower": lo, "upper": hi})
            combined = []
            for a, b in (("anchored", "balanced"), ("only_layer2", "other_layers")):
                check_rows(values[a], values[b])
                combined.append([{**x, "nll": x["nll"] + y["nll"]} for x, y in zip(values[a], values[b], strict=True)])
            _, delta, lo, hi = relative(*combined)
            result.append({"cohort": key, "model": "interaction", "reference": "additive_in_nll", "items": len(combined[0]),
                           "relative_percent": delta, "lower": lo, "upper": hi})
            items += [{"cohort": key, "id": row["id"], "tokens": row["tokens"],
                       **{f"{role}_nll": v[i]["nll"] for role, v in values.items()}}
                      for i, row in enumerate(values["teacher"])]
        folder = args.report / stage
        folder.mkdir(exist_ok=True)
        csv_save(folder / "summary.csv", result)
        csv_save(folder / "per_document.csv", items)


def run(args):
    args.work.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    plan = freeze(args)
    path = args.report / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Changed fixed layers, transformation, or previously unopened cohorts")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    marker = args.report / "construction.json"
    record = read(marker) if marker.exists() else build(args, plan)
    if record["plan_sha256"] != sha256(path) or any(hash_weight(args.work / arm / name) != h
                                                  for arm, files in record["files"].items() for name, h in files.items()):
        raise ValueError("Changed one of the exact counterfactual physical variants")
    if any(hash_weight(Path(plan["teacher"]) / name) != h for name, h in plan["teacher_files"].items()):
        raise ValueError("Changed original full official teacher")
    score(args, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    run(parser.parse_args())
