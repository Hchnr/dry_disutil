"""Select equal-width Qwen FFN masks from separate multilingual training traces."""

import argparse
import csv
import gc
import math
import shutil
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as csv_save
from report_query_quality_gate import run as quality_report
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_ffn_kl_fold import verified
from score_qwen15b_ffn_ridge_fold import calibration, retain
from score_qwen15b_multilingual_subspace import OPUS_TEST, REPORT as PREVIOUS, dataset, normalized
from score_qwen15b_vocab_subspace import ASSETS, FILES, HIDDEN, LAYERS, collect, hash_weight, model_for, read, token_hash
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import interval, paired_accuracy, read_run
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import batches, score_task, wiki_windows

REPORT = PREVIOUS.parent / "qwen15b_multilingual_ffn"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_multilingual_ffn")
ENGLISH = PREVIOUS.parent / "qwen15b_vocab_subspace"
VALIDATION = Path("data/opus100_envelope_validation/manifest.json")
BASELINE, TEACHER = "same_vocab_english_ffn", "teacher"
ARMS = ("pooled_activation", "balanced_response")
CUT, DOCS, MAX_TOKENS = 64, 96, 512
SETTINGS = {"context_length": 2048, "tokens_per_batch": 8192, "logits_chunk": 1024}
GATE = {"max_relative_upper_percent": .5, "macro_relative_point_percent": -1.0, "min_improved_domains": 3}


def text_keys(text):
    return {normal for line in text.splitlines() if len(normal := normalized(line)) >= 16}


def fresh_opus(training, tokenizer):
    prior, new = read(OPUS_TEST), read(VALIDATION)
    if new["split"] != "validation" or new["revision"] != prior["revision"]:
        raise ValueError("Expected a formally separate OPUS official validation split")
    windows, choices = {}, {}
    for lang, spec in new["cohorts"].items():
        data, older = Path(spec["path"]), Path(prior["cohorts"][lang]["path"])
        for name, path, expected in (("new", data, spec["sha256"]),
                                     ("old", older, prior["cohorts"][lang]["sha256"])):
            if sha256(path) != expected:
                raise ValueError(f"Changed the {name} original OPUS corpus")
        forbidden = set(training[lang]).union(*(text_keys(row["text"]) for row in read_jsonl(older)))
        docs = sorted(read_jsonl(data), key=lambda row: digest(f"qwen-ffn-opus-independent-v1/{row['id']}".encode()).digest())
        notes, tokens, exclusion = [], [], 0
        for row in docs:
            if forbidden.intersection(text_keys(row["text"])):
                exclusion += 1
                continue
            ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:MAX_TOKENS]
            if len(ids) < 32:
                continue
            notes.append({"id": row["id"], "targets": len(ids) - 1, "tokens_sha256": token_hash(ids)})
            tokens.append((row["id"], ids))
            if len(tokens) == DOCS:
                break
        if len(tokens) != DOCS:
            raise ValueError("Could not find all distinct truly independent OPUS samples")
        choices[lang] = {"path": str(data), "sha256": spec["sha256"], "selection": notes,
                         "matching_line_docs_skipped_before_cutoff": exclusion}
        windows[lang] = tokens
    return choices, windows


def freeze(args):
    previous = read(PREVIOUS / "plan.json")
    construction = read(PREVIOUS / "construction.json")
    source = Path(previous["source"])
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    groups, _, data_specs, train_text = dataset(tok, read(ENGLISH / "plan.json"))
    # The old vocabulary fit used four WikiText docs as well. For FFN tracing use
    # the original eight fixed rank documents as a separate English domain.
    groups["en"] = groups["en"][:2]
    rank_spec, rank_windows = calibration(source)
    groups["wiki_en"] = rank_windows[:8]
    fresh_spec, fresh = fresh_opus(train_text, tok)
    references = [PREVIOUS / name for name in ("plan.json", "construction.json", "opus/full_teacher_summary.csv",
                   "opus/per_document.csv", "opus/full_teacher_per_document.csv", "general_quality/protocol.json")]
    references += [ENGLISH / "opus_exposure/protocol.json", VALIDATION, OPUS_TEST, Path(__file__),
                   Path("scripts/score_qwen15b_vocab_subspace.py"), Path("src/drydistill/qwen_vocab_subspace.py"),
                   Path("src/drydistill/eval_score.py")]
    previous_root = Path(previous["work"])
    old_language = {}
    for stage in ("development", "independent", "formal"):
        for folder in sorted((previous_root / "scores" / stage).iterdir()):
            path = folder / "subspace"
            files = ("collected.json", f"{folder.name}.jsonl")
            if all((path / name).exists() for name in files):
                old_language[f"{stage}/{folder.name}"] = {"path": str(path),
                    "hashes": {name: sha256(path / name) for name in files}}
    return {**{key: previous[key] for key in ("source", "source_sha256", "teacher_parameters", "development",
                                             "independent", "paired_ratio_upper", "comparison_cache")},
            "parameters": {**dict.fromkeys(ARMS, construction["parameters"]["subspace"]),
                           BASELINE: construction["parameters"]["subspace"]},
            "old_model": str(previous_root / "subspace"), "old_files": construction["weights"]["subspace"],
            "old_language": old_language, "device": args.device, "work": str(args.work),
            "training": {"opus_official_train": data_specs, "wiki_rank_replay": rank_spec["segments"][:8],
                         "positions": {lang: sum(map(len, docs)) for lang, docs in groups.items()},
                         "token_sha256": {lang: token_hash(docs) for lang, docs in groups.items()}},
            "selection": {"cut": CUT, "pooled": "pool token activation squares times down-column squared norm",
                          "balanced": "divide each token's activation squares by squared residual-stream norm; "
                          "normalize each domain by its lowest 64 channels' mean score; choose the 64 channels "
                          "with the lowest maximum normalized domain score; stable original channel tie-break"},
            "new_opus": fresh_spec, "new_opus_max_tokens": MAX_TOKENS, "new_opus_gate": GATE,
            "old_opus": read(OPUS_TEST)["cohorts"], "references": {str(path): sha256(path) for path in references}}, groups, fresh


@torch.inference_mode()
def trace(net, windows, device):
    pooled, guarded, hidden = {}, {}, {}
    with ExitStack() as stack:
        for layer, block in enumerate(net.model.layers):
            norm = block.mlp.down_proj.weight.float().square().sum(0)

            def activation(_module, args, idx=layer):
                hidden[idx] = args[0]

            def outgoing(_module, _args, result, idx=layer, energy=norm):
                squares = hidden.pop(idx).float().square()
                residual = result[0] if isinstance(result, tuple) else result
                denominator = residual.float().square().sum(dim=-1).clamp_min(1e-12)
                pooled[idx] = squares.mean(dim=(0, 1)) * energy
                guarded[idx] = (squares / denominator.unsqueeze(-1)).mean(dim=(0, 1)) * energy

            stack.callback(block.mlp.down_proj.register_forward_pre_hook(activation).remove)
            stack.callback(block.register_forward_hook(outgoing).remove)
        ids = torch.tensor(windows, device=device)
        net.model(input_ids=ids, use_cache=False)
    if hidden or len(pooled) != LAYERS:
        raise ValueError("Some FFN channels did not produce an original BF16 trace")
    return (torch.stack([values[i] for i in range(LAYERS)]).double().cpu() for values in (pooled, guarded))


@torch.inference_mode()
def export(args, plan, groups):
    old = Path(plan["old_model"])
    if any(hash_weight(old / name) != h for name, h in plan["old_files"].items()):
        raise ValueError("Frozen matched-vocabulary English FFN checkpoint changed")
    model = load_checkpoint(Path(plan["source"]), args.device)
    raw, normalized_risk = [], []
    for lang, windows in groups.items():
        p, q = trace(model, windows, args.device)
        raw.append(p)
        normalized_risk.append(q)
        print("FFN train traces", lang, sum(map(len, windows)), flush=True)
    del model
    torch.cuda.empty_cache()
    raw = torch.stack(raw)
    case = torch.stack(normalized_risk)
    norm = case.sort(dim=-1).values[..., :CUT].mean(-1, keepdim=True).clamp_min(1e-25)
    risk = case / norm
    pool_weight = torch.tensor([sum(map(len, item)) for item in groups.values()], dtype=torch.float64)
    score = [(raw * pool_weight[:, None, None]).sum(0) / pool_weight.sum(), risk.amax(0)]
    masks = {arm: score[i].argsort(dim=-1, stable=True)[:, :CUT].sort(dim=-1).values for i, arm in enumerate(ARMS)}
    previous = read(ENGLISH / "construction.json")
    old_mask = torch.tensor(previous["ffn_deleted_original_indices"])
    audit = []
    for i in range(LAYERS):
        audit.append({"layer": i + 1, **{arm: int(torch.isin(kept[i], old_mask[i]).sum()) for arm, kept in masks.items()},
                      "same_between_new_arms": int(torch.isin(masks[ARMS[0]][i], masks[ARMS[1]][i]).sum()),
                      "normalized_mean_removed_risk": {role: dict(zip(groups, risk[:, i, cut[i]].mean(-1).tolist(), strict=True))
                          for role, cut in {BASELINE: old_mask, **masks}.items()}})
    state = load_file(old / "model.safetensors")
    source = Path(plan["source"])
    build = {}
    for arm in ARMS:
        path = args.work / arm
        path.mkdir(exist_ok=True)
        tensors = {**state}
        with safe_open(source / "model.safetensors", framework="pt") as dense:
            for i, cuts in enumerate(masks[arm]):
                for projection, dim in (("gate", 0), ("up", 0), ("down", 1)):
                    name = f"model.layers.{i}.mlp.{projection}_proj.weight"
                    tensors[name] = dense.get_tensor(name).index_select(dim, retain(cuts))
        for file in (*ASSETS, "config.json", "vocabulary.safetensors", "mapping.json"):
            shutil.copyfile(old / file, path / file)
        file = path / "model.safetensors"
        pending = file.with_suffix(".partial")
        save_file(tensors, pending, metadata={"format": "pt"})
        pending.replace(file)
        with safe_open(file, framework="pt") as weights, safe_open(path / "vocabulary.safetensors", framework="pt") as vocab:
            actual = sum(math.prod(store.get_slice(name).get_shape()) for store in (weights, vocab) for name in store.keys())
            if (actual != plan["parameters"][arm] or set(weights.keys()) != set(state) or
                    any(not weights.get_tensor(key).view(torch.int16).equal(v.view(torch.int16)) for key, v in tensors.items())):
                raise ValueError("Unexpected weight serialization or exact budget change")
        if hash_weight(path / "vocabulary.safetensors") != plan["old_files"]["vocabulary.safetensors"]:
            raise ValueError("The multilingual vocabulary factors must stay exactly identical")
        mapping = read(path / "mapping.json")
        mapping.update(model_sha256=hash_weight(file), plan_sha256=sha256(args.report / "plan.json"))
        save(path / "mapping.json", mapping)
        build[arm] = {name: hash_weight(path / name) for name in (*FILES, "vocabulary.safetensors")}
        del tensors
        loaded = model_for(args, arm)
        example = torch.tensor(groups["ru"][0][:19], device=args.device).unsqueeze(0)
        out = loaded(example, use_cache=True, logits_to_keep=1)
        if out.logits.shape != (1, 1, 151936) or not out.logits.isfinite().all() or sum(p.numel() for p in loaded.parameters()) != actual:
            raise ValueError("The native original-shaped vocab and KV probe failed")
        del loaded
        gc.collect()
        torch.cuda.empty_cache()
        print("Physical multilingual FFN", arm, actual, build[arm]["model.safetensors"], flush=True)
    save(args.report / "construction.json", {"plan_sha256": sha256(args.report / "plan.json"),
         "files": build, "parameters": plan["parameters"], "old_ffn": old_mask.tolist(),
         "masks": {arm: pick.tolist() for arm, pick in masks.items()}, "traces": audit})


def check_rows(a, b):
    if [(v["id"], v["tokens"], v.get("label")) for v in a] != [(v["id"], v["tokens"], v.get("label")) for v in b]:
        raise ValueError("Changed evaluation document/item targets")


def old_scores():
    scores = defaultdict(lambda: {TEACHER: {}, BASELINE: {}})
    for filename, role, key in (("full_teacher_per_document.csv", TEACHER, "teacher_nll"),
                                ("per_document.csv", BASELINE, "multilingual_nll")):
        with (PREVIOUS / "opus" / filename).open() as file:
            for row in csv.DictReader(file):
                scores[row["language"]][role][row["id"]] = {
                    "id": row["id"], "tokens": int(row["tokens"]), "nll": float(row[key])}
    return scores


def load_normal(args, role, plan):
    if role == TEACHER:
        return load_checkpoint(Path(plan["source"]), args.device)
    return model_for(args, role)


def score_opus(args, plan, fresh, stage):
    directory = args.report / stage
    directory.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(Path(plan["source"]) / "tokenizer.json"))
    scores = defaultdict(dict)
    if stage == "old_opus":
        historical = old_scores()
        for lang, rows in historical.items():
            for role, values in rows.items():
                scores[lang][role] = [values[key] for key in sorted(values)]
    roles = ARMS if stage == "old_opus" else (TEACHER, BASELINE, *ARMS)
    for role in roles:
        target = args.work / "scores" / stage / f"{role}.json"
        if target.exists():
            for lang, value in read(target).items():
                scores[lang][role] = value
            continue
        model = load_normal(args, role, plan)
        output = {}
        for lang in fresh:
            if stage == "new_opus":
                sequences = [part for name, ids in fresh[lang] for part in wiki_windows(name, ids, MAX_TOKENS)]
                inputs = list(batches(sequences, SETTINGS["tokens_per_batch"]))
            else:
                spec = plan["old_opus"][lang]
                data = Path(spec["path"])
                packed = args.work / "opus_old_data"
                packed.mkdir(exist_ok=True)
                task = f"wiki_opus_{lang}"
                link = packed / f"{task}.jsonl"
                if not link.exists():
                    link.symlink_to(data.resolve())
                if sha256(link) != spec["sha256"]:
                    raise ValueError("Original OPUS independent scores no longer pair")
                inputs = task_inputs(packed, task, tok, SETTINGS, SETTINGS, None)
            result = score_task(model, inputs, SETTINGS["logits_chunk"], True)
            if len(result) != (DOCS if stage == "new_opus" else plan["old_opus"][lang]["documents"]):
                raise ValueError("Incomplete original BF16 OPUS evidence")
            scores[lang][role] = output[lang] = result
            print("FFN language score", stage, role, lang, len(result), flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        save(target, output)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary, per_doc, decisions = [], [], {}
    for lang, outcomes in scores.items():
        for arm in ARMS:
            for other in (TEACHER, BASELINE, *(role for role in ARMS if role != arm)):
                check_rows(outcomes[other], outcomes[arm])
                ppl, delta, low, high = relative(outcomes[arm], outcomes[other])
                summary.append({"language": lang, "model": arm, "reference": other, "items": len(outcomes[arm]),
                                "ppl": ppl, "relative_percent": delta, "lower": low, "upper": high})
        per_doc += [{"language": lang, "id": row["id"], "tokens": row["tokens"],
                     **{f"{role}_nll": values[i]["nll"] for role, values in outcomes.items()}}
                    for i, row in enumerate(outcomes[TEACHER])]
    for arm in ARMS:
        rows = [row for row in summary if row["model"] == arm and row["reference"] == BASELINE]
        macro = float(np.mean([row["relative_percent"] for row in rows]))
        max_upper = max(row["upper"] for row in rows)
        improved = sum(row["upper"] < 0 for row in rows)
        decisions[arm] = {"relative_macro_percent": macro, "max_upper_percent": max_upper, "improved_languages": improved,
                          "against_teacher_all_upper_le_2": all(row["upper"] <= 2 for row in summary
                            if row["model"] == arm and row["reference"] == TEACHER),
                          "advance": (max_upper <= GATE["max_relative_upper_percent"]
                                      and macro <= GATE["macro_relative_point_percent"]
                                      and improved >= GATE["min_improved_domains"])}
    csv_save(directory / "summary.csv", summary)
    csv_save(directory / "per_document.csv", per_doc)
    save(directory / "decisions.json", decisions)
    return [arm for arm in ARMS if decisions[arm]["advance"]]


def language(args, plan, stage, arms):
    out = args.report / stage
    out.mkdir(exist_ok=True)
    rows, details = [], []
    for spec in plan[stage].values():
        task = spec["task"]
        a, b = ("teacher_cache", "teacher_files") if stage == "development" else ("cached_teacher_reference", "cached_teacher_hashes")
        teacher = verified({"path": spec[a], "hashes": spec[b]})
        refs = {TEACHER: read_run(teacher)[1][task],
                BASELINE: read_run(verified(plan["old_language"][f"{stage}/{task}"]))[1][task]}
        results = {arm: collect(args, plan, arm, stage, spec, teacher) for arm in arms}
        for arm, scores in results.items():
            for ref, baseline in refs.items():
                check_rows(scores, baseline)
                ppl, delta, lo, hi = relative(scores, baseline)
                rows.append({"task": task, "model": arm, "reference": ref, "ppl": ppl, "relative_percent": delta,
                             "lower": lo, "upper": hi, "items": len(scores)})
        details.extend({"task": task, "id": item["id"], "tokens": item["tokens"],
                        **{f"{role}_nll": value[i]["nll"] for role, value in (refs | results).items()}}
                        for i, item in enumerate(refs[TEACHER]))
    passed = [arm for arm in arms if all(row["upper"] <= 2 for row in rows if row["model"] == arm and row["reference"] == TEACHER)]
    csv_save(out / "summary.csv", rows)
    csv_save(out / "per_document.csv", details)
    save(out / "decisions.json", {"passed": passed, "summary_sha256": sha256(out / "summary.csv")})
    return passed


def formal(args, plan, build, arms):
    prior = read(PREVIOUS / "general_quality/protocol.json")
    directory = args.report / "general_quality"
    directory.mkdir(exist_ok=True)
    path = directory / "protocol.json"
    lock = {**prior, "model_paths": {"teacher": plan["source"], **{arm: str(args.work / arm) for arm in arms}},
            "frozen_files": {"teacher": prior["frozen_files"]["teacher"],
                             **{arm: {name: {"sha256": val} for name, val in build["files"][arm].items()} for arm in arms}},
            "plan_sha256": sha256(args.report / "plan.json"), "construction_sha256": sha256(args.report / "construction.json")}
    if path.exists() and read(path) != lock:
        raise ValueError("The original English quality protocol changed")
    if not path.exists():
        save(path, lock)
    output = args.work / "scores" / "formal"
    paired, macro = [], defaultdict(list)
    rng = np.random.default_rng(20261218)
    for task, spec in lock["datasets"].items():
        teacher = verified(plan["comparison_cache"]["formal"][task][TEACHER])
        old = read_run(verified(plan["old_language"][f"formal/{task}"]))[1][task]
        if not (output / task / TEACHER).exists():
            shutil.copytree(teacher, output / task / TEACHER)
        for arm in arms:
            scores = collect(args, plan, arm, "formal", {**spec, "task": task}, teacher)
            check_rows(scores, old)
            if task == "wiki_test":
                _, delta, low, high = relative(scores, old)
            else:
                a, b = ([r["correct"] for r in v] for v in (scores, old))
                delta, sample = 100 * (np.mean(a) - np.mean(b)), paired_accuracy(a, b, 10_000, rng)
                low, high = interval(sample)
                macro[arm].append((delta, sample))
            paired.append({"task": task, "model": arm, "relative": delta, "lower": low, "upper": high, "items": len(scores)})
    for arm, records in macro.items():
        lo, hi = interval(np.mean([sample for _, sample in records], axis=0))
        paired.append({"task": "accuracy_macro", "model": arm, "relative": float(np.mean([delta for delta, _ in records])),
                       "lower": lo, "upper": hi, "items": 14256})
    quality_report(SimpleNamespace(protocol=path, output=directory, results=output))
    csv_save(directory / "paired_same_vocabulary.csv", paired)


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan, training, fresh = freeze(args)
    lock = args.report / "plan.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("Changed the preset multilingual training, data, or mask rule")
    if not lock.exists():
        save(lock, plan)
    if args.action == "freeze":
        return
    baseline = args.work / BASELINE
    if not baseline.exists():
        baseline.symlink_to(Path(plan["old_model"]).resolve(), target_is_directory=True)
    if baseline.resolve() != Path(plan["old_model"]).resolve():
        raise ValueError("Changed the matched FFN physical baseline")
    constructed = args.report / "construction.json"
    if not constructed.exists():
        export(args, plan, training)
    build = read(constructed)
    if build["plan_sha256"] != sha256(lock) or any(hash_weight(args.work / arm / name) != digest
            for arm, files in build["files"].items() for name, digest in files.items()):
        raise ValueError("Changed new diagnostics' physical checkpoint")
    advancing = score_opus(args, plan, fresh, "new_opus")
    score_opus(args, plan, fresh, "old_opus")
    if advancing:
        passed = language(args, plan, "development", advancing)
        if passed:
            language(args, plan, "independent", passed)
            formal(args, plan, build, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    run(parser.parse_args())
