"""Evaluate frozen equal-size merges outside GSM8K under matched generation budgets."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fusion_hard_math as math
from scripts import eval_olmo31_history_preserving_code_merge as merge
from scripts import eval_olmo31_sparse_branch_repair as code
from scripts import eval_olmo31_standard_merges as standards
from scripts import eval_olmo31_teacher_skew_long_budget as old
from scripts import eval_olmo31_two_row_apps_gate as apps
from scripts import olmo31_apps_stdio_cases as stdio
from scripts.eval_math_delta_gsm1k import tokens_with_numbers_masked
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = old.REPORT.parent / "transfer_budget"
WORK = old.WORK.parent / "transfer_budget"
LOCK = REPORT / "protocol.json"
ROLES = (*old.ROLES, "ties")
SEED = 202612191252
SALT = "drydistill/equal-size/heldout-math-apps-budget"
LIMITS = {"math": 2048, "code": 768}
SHORT = {"math": 512, "code": 384}
QUOTAS = {3: 64, 4: 48, 5: 48}
CODE_QUOTAS = {"callable/introductory": 56, "callable/interview": 56, "stdin/introductory": 48, "stdin/interview": 48}
BATCH = {"math": 16, "code": 24}
read = old.read


def model_refs(previous):
    models = dict(previous["models"])
    ties = standards.REPORT / "ties.json"
    item = read(ties)
    path = Path(item["path"])
    verify(path / "config.json", item["config_sha256"])
    verify(path / "tokenizer.json", item["tokenizer_sha256"])
    if item["parameters"] != previous["parameters"]:
        raise ValueError("TIES did not preserve the original physical parameter count")
    models["ties"] = {"path": str(path), "receipt": str(ties), "shards": {"model.safetensors": item["weights_sha256"]}}
    return models


def math_rows(tok, settings):
    history, seen, templates, phrases = math.history_keys()
    counts, removed = Counter(), Counter()
    files = {math.DATA / f"{key}.parquet": digest for key, digest in math.SOURCES.items()}
    inventory = []
    for file, digest in files.items():
        verify(file, digest)
        entries = pq.read_table(file, columns=["problem", "level", "solution"]).to_pylist()
        inventory.extend((f"{file.stem}/{i:04d}", item) for i, item in enumerate(entries))
    if len(inventory) != 5000:
        raise ValueError("The MATH release inventory changed")
    cases = []
    for key, item in sorted(inventory, key=lambda pair: sha256(f"{SALT}/math/{pair[0]}".encode()).digest()):
        level = int(item["level"].split()[-1])
        if level not in QUOTAS or counts[level] >= QUOTAS[level]:
            continue
        question = item["problem"]
        words = math.diagnostic.words(question)
        template, pieces = tokens_with_numbers_masked(words), math.diagnostic.grams(words)
        if words in seen or template in templates or pieces & phrases:
            removed["historical_or_local_overlap"] += 1
            continue
        answer = math.gold(item["solution"])
        if answer is None:
            removed["nonrational_gold"] += 1
            continue
        text = prompt({"task": "gsm_diag", "question": question}, settings)[0]
        cases.append({"id": key, "question": question, "level": level, "gold": str(answer),
                      "prompt": text, "input_ids": tok.encode(text, add_special_tokens=False).ids})
        counts[level] += 1
        seen.add(words)
        templates.add(template)
        phrases.update(pieces)
    if counts != Counter(QUOTAS):
        raise ValueError(f"Hard MATH quota was not met: {counts}")
    return cases, set(history) | set(files), dict(removed)


def code_rows(tok):
    selection = merge.selection
    author = selection.original
    verify(author.SRC, author.SOURCE_SHA)
    history, by_file = selection.prior_sources()
    for p in (apps.LOCK, merge.LOCK, selection.PRIOR, selection.REPORT / "cohorts.json"):
        catalog = read(p)
        rows = [row for row in math.independent.question_fields(catalog)]
        specific = catalog.get("cases", catalog.get("test", {}).get("code", []))
        ids = {item["source"]["source_id"] for item in specific if "source" in item}
        history[p] = rows
        by_file.setdefault(p, set()).update(ids)
    known_ids = set().union(*by_file.values())
    entries = author.jsonl(author.SRC)
    if len(entries) != 5000 or len({int(r["id"]) for r in entries}) != 5000:
        raise ValueError("The APPS authors' source changed")
    published = [row for row in entries if int(row["id"]) in known_ids]
    blocked_urls = {selection.url_key(row["url"]) for row in published}
    seen = {alias for texts in history.values() for question in texts for alias in author.aliases(question)
            if len(alias) >= 5}
    templates = {author.shape(value) for value in seen}
    phrases = set().union(*(author.grams(value) for value in seen))
    eligible = [row for row in entries if row["difficulty"] in {"introductory", "interview"} and int(row["id"]) not in known_ids
                and selection.url_key(row["url"]) not in blocked_urls and not author.SECURITY.search(row["question"])
                and not any(author.equivalent_known(v, seen, templates, phrases) for v in author.aliases(row["question"]))]
    eligible.sort(key=lambda row: sha256(f"{SALT}/code/{row['id']}".encode()).digest())
    cases, counts = [], Counter()

    def reference(row):
        try:
            spec = json.loads(row["input_output"])
        except (TypeError, ValueError):
            return None
        if not isinstance(spec, dict):
            return None
        if spec.get("fn_name"):
            case, _ = author.case_from(row, tok)
            if case is not None:
                case["source"]["interface"] = "callable"
            return case
        return stdio.case_from(row, tok, author, SALT)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(eligible), 24):
            for case in pool.map(reference, eligible[start:start + 24]):
                if case is None:
                    continue
                kind = "callable" if case["source"]["interface"] == "callable" else "stdin"
                difficulty = kind + "/" + case["source"]["difficulty"]
                if counts[difficulty] == CODE_QUOTAS[difficulty]:
                    continue
                url = selection.url_key(case["source"]["problem_url"])
                words = author.normalized(case["question"])
                if url in blocked_urls or author.equivalent_known(words, seen, templates, phrases):
                    continue
                ids = tok.encode(case["prompt"], add_special_tokens=False).ids
                cases.append(case | {"input_ids": ids})
                counts[difficulty] += 1
                seen.add(words)
                templates.add(author.shape(words))
                phrases.update(author.grams(words))
                blocked_urls.add(url)
                if counts == Counter(CODE_QUOTAS):
                    break
            if counts == Counter(CODE_QUOTAS):
                break
    if len(cases) < 40:
        raise ValueError(f"Insufficient newly held-out APPS tasks: {counts}")
    archived = read(apps.LOCK)["cases"]
    if len(archived) != 80 or {r["id"] for r in archived} & {r["id"] for r in cases}:
        raise ValueError("The two APPS cohorts must be distinct")
    cases = [r | {"cohort": "new"} for r in cases] + [r | {"cohort": "archived_held_out"} for r in archived]
    return cases, set(history) | {author.SRC, Path(author.__file__), Path(selection.__file__), Path(stdio.__file__)}, {
        "historical_ids": len(known_ids), "eligible_before_reference": len(eligible), "new_cases": dict(counts),
        "archived_and_previously_scored_held_out": len(archived),
        "assertions": sum(len(case["tests"]) for case in cases), "source_revision": author.REV}


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for path, digest in p["sources"].items():
            verify(Path(path), digest)
        return p
    previous = old.checked()
    models = model_refs(previous)
    location = Path(previous["settings"]["config"]["tokenizer"])
    tok = Tokenizer.from_file(str(location))
    mathematical, math_sources, exclusions = math_rows(tok, previous["settings"]["config"])
    programs, code_sources, code_audit = code_rows(tok)
    queue = {"math": mathematical, "code": programs}
    sources = math_sources | code_sources | {Path(__file__), location, old.LOCK, apps.LOCK, math.LOCK,
        Path(math.__file__), Path(merge.__file__), Path(code.__file__), Path(old.__file__),
        Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
        Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
        Path("src/drydistill/generation.py"), Path("scripts/math_rollout_transfer.py")}
    for role, model in models.items():
        root = Path(model["path"])
        runtime_tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        sources.update((Path(model["receipt"]), root / "tokenizer.json", root / "config.json"))
        for rows in queue.values():
            for case in rows:
                if runtime_tokenizer.encode(case["prompt"], add_special_tokens=False).ids != case["input_ids"]:
                    raise ValueError(f"Paired tokenizer mismatch: {role}/{case['id']}")
    p = {"sources": {str(x): sha(x) for x in sorted(sources)}, "models": models, "parameters": previous["parameters"],
         "dataset": queue, "math_excluded_before_filled_quotas": exclusions, "apps_audit": code_audit,
         "max_new": LIMITS, "clipped_budget": SHORT, "batch": BATCH, "stops": previous["settings"]["config"]["stops"],
         "smoke": previous["native_canaries"], "bootstrap": {"seed": SEED, "rounds": 10000},
         "primary": "Equal mean of rational MATH exact explicit answer plus generated EOS and APPS execution "
                    "against author assertions on cases held out from the authors' train release. Standard-input tasks return "
                    "standard output as a string. Previously scored held-out code is tagged separately. Compare fixed fusion to the stronger "
                    "full teacher chosen inside each paired replicate and separately to fixed-recipe whole-model TIES. "
                    "Upper budgets 2048 and 768. Smaller-budget results are same-trajectory truncations. The project "
                    "deduplication is not evidence about teacher pretraining contamination.",
         "other_models": "Previously constructed teacher-directed and reverse-only checkpoints are untouched. "
                         "No new map, coefficients, task selection or score criterion are fitted to these cases."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("transfer frozen", sha(LOCK), Counter(q["level"] for q in mathematical), code_audit, flush=True)
    return p


def correct(domain, row, output):
    if domain == "code":
        result = code.verdict(row, output)
        return result == "pass", result
    value = math.final_rational(output)
    return value is not None and str(value) == row["gold"], str(value) if value is not None else None


@torch.inference_mode()
def run(role, index):
    p = freeze()
    spec = p["models"][role]
    root = Path(spec["path"])
    for part, digest in spec["shards"].items():
        verify(root / part, digest)
    model = load_model(root, f"cuda:{index}")
    if sum(x.numel() for x in model.parameters()) != p["parameters"]:
        raise ValueError(f"Physical parameter count changed: {role}")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    WORK.mkdir(parents=True, exist_ok=True)
    for domain in ("code", "math"):
        path = WORK / f"{role}_{domain}.json"
        if path.exists():
            evidence(p, role, domain)
            continue
        queue = [(row, row["input_ids"], p["max_new"][domain]) for row in p["dataset"][domain]]
        context = ((max(len(ids) + limit for _, ids, limit in queue) + 127) // 128) * 128
        start = monotonic()
        outputs = []
        with decoder_layer_rope():
            dec = Decoder(model, batch=p["batch"][domain], context=context)
            smoke = merge.native_probe(dec, p["smoke"], role)
            witness = WitnessTokenizer(tok)
            for item, text, n, finish in dec.generate(queue, p["stops"], witness, lambda *_: False):
                ids = list(witness.ids)
                if len(ids) != n or set(p["stops"]).intersection(ids) or tok.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError(f"Native trajectory receipt mismatch: {role}/{item['id']}")
                outcome, answer = correct(domain, item, text)
                short = p["clipped_budget"][domain]
                if n < short:
                    clipped, closed = outcome, finish == "eos"
                else:
                    clipped, _ = correct(domain, item, tok.decode(ids[:short], skip_special_tokens=False))
                    closed = False
                outputs.append({"id": item["id"], "tokens": ids, "finish": finish, "correct": outcome,
                                "answer_or_verdict": answer, "clipped_correct": clipped, "clipped_eos": closed})
                if len(outputs) % 32 == 0:
                    print(role, domain, len(outputs), len(queue), round(monotonic() - start, 1), flush=True)
        write_json(path, {"protocol_sha256": sha(LOCK), "role": role, "domain": domain, "model": spec,
                          "canaries": smoke, "runtime_context": context, "seconds": monotonic() - start, "rows": outputs})
        evidence(p, role, domain)
        print(role, domain, "complete", sha(path), flush=True)


def evidence(p, role, domain):
    saved = read(WORK / f"{role}_{domain}.json")
    verify(LOCK, saved["protocol_sha256"])
    if (saved["role"], saved["domain"], saved["model"]) != (role, domain, p["models"][role]):
        raise ValueError("The scored physical checkpoint differs from the registry")
    if Counter(row["id"] for row in saved["rows"]) != Counter(row["id"] for row in p["dataset"][domain]):
        raise ValueError(f"Evaluation IDs changed for {role}/{domain}")
    return {row["id"]: row for row in saved["rows"]}


def report():
    p = freeze()
    rng = np.random.default_rng(p["bootstrap"]["seed"])
    scores, samples, metrics = {}, {}, {}
    for d, cases in p["dataset"].items():
        scores[d] = {r: evidence(p, r, d) for r in ROLES}
        samples[d] = rng.integers(len(cases), size=(p["bootstrap"]["rounds"], len(cases)))
    for long in (True, False):
        points, draws, counts = {}, {}, {}
        for d, cases in p["dataset"].items():
            point, draw, count = {}, {}, {}
            for role, cases_by_id in scores[d].items():
                rows = [cases_by_id[q["id"]] for q in cases]
                values = np.array([r["correct"] if long else r["clipped_correct"] for r in rows], dtype=bool)
                if d == "math":
                    values &= [r["finish"] == "eos" if long else r["clipped_eos"] for r in rows]
                count[role] = int(values.sum())
                point[role] = values.mean() * 100
                draw[role] = values[samples[d]].mean(1) * 100
            counts[d], points[d], draws[d] = count, point, draw
        combined = {r: np.mean([part[r] for part in points.values()]) for r in ROLES}
        together = {r: np.mean([part[r] for part in draws.values()], axis=0) for r in ROLES}
        refs = {"best_teacher": old.TEACHERS, "ties": ("ties",), "teacher_skew": ("teacher_skew",), "reverse": ("reverse_skew",)}
        for d in points:
            points[d]["fixed_vs_best_source_pp"] = points[d]["fixed_masked"] - max(points[d][t] for t in old.TEACHERS)
        metrics["upper" if long else "clipped"] = {"counts": counts, "point_by_domain_pp": points,
            "math_and_code_equal_mean_pp": combined, "fixed_paired_comparison": {key: {
                "pp": float(combined["fixed_masked"] - max(combined[r] for r in group)),
                "ci95_pp": np.quantile(together["fixed_masked"] - np.maximum.reduce([together[r] for r in group]),
                                     (.025, .975)).tolist()} for key, group in refs.items()}}
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "results": metrics,
        "native_raw_sha256": {r: {d: sha(WORK / f"{r}_{d}.json") for d in scores} for r in ROLES}})
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    parser.add_argument("role", nargs="*")
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "report":
        report()
    elif args.role and args.device is not None and set(args.role).issubset(ROLES):
        lease = Path(f"/tmp/dry_disutil_20261218/cuda{args.device}.lease")
        with lease.open("r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(4)
            torch.cuda.set_device(args.device)
            for model_role in args.role:
                run(model_role, args.device)
                torch.cuda.empty_cache()
    else:
        parser.error("run requires one or more roles and --device")
