"""Replicate the existing native attention-null merge on an unseen paired panel."""

import argparse
import fcntl
import gc
import hashlib
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import eval_olmo3_compiled_framing_holdout as prior
from scripts import olmo3_attention_null_holdout_programs as author
from scripts.ifeval_run import sha, verify, write_json

base, reserved, apps = prior.base, prior.reserved, prior.apps
REPORT = base.REPORT / "native_attention_code_null_holdout"
WORK = base.WORK / "native_attention_code_null_holdout"
LOCK = REPORT / "protocol.json"
CASES = WORK / "new_cases.json"
ORIGINAL = base.REPORT / "native_attention_code_null"
PARENT = base.REPORT / "weight_only_row_transport" / "anchor_alias_rows" / "interpolate_75.json"
TARGET = {"math": 48, "code": 28}
SUBJECTS = ("algebra", "counting_and_probability", "intermediate_algebra", "number_theory")
CAPS = {"math": 2048, "code": 1536}
SEED = 202612203401
RESAMPLES = 20000
ROLES = ("null", "interp75", "anchor")


def key(group, item):
    return hashlib.sha256(f"attention-null-new-holdout-v1/{group}/{item}".encode()).digest()


def quarantine():
    seen, _, _, meta = reserved.history()
    subjects = set(SUBJECTS)
    old_ids = set()
    for f in meta:
        path = Path(f)
        if path.suffix == ".json":
            old_ids.update(f"{kind}/{i}" for kind, i in reserved.MATH_ID.findall(path.read_text()) if kind in subjects)
    shadows = {apps.shape(words) for words in seen}
    grams = set().union(*(apps.grams(word) for word in seen))
    hard_inputs = {
        "initial_32": (base.LOCK, base.freeze()["rows"]),
        "reserved_80": (reserved.PRIVATE, base.read(reserved.PRIVATE)),
        "framing_56": (prior.CASES, base.read(prior.CASES)),
    }
    verify(reserved.PRIVATE, base.read(reserved.LOCK)["sealed_cases_sha256"])
    verify(prior.CASES, base.read(prior.LOCK)["private_case_sha256"])
    for _, old_rows in hard_inputs.values():
        for _, rows in old_rows.items():
            for row in rows:
                old_ids.add(row["id"])
                base.remember(row["question"], seen, shadows, grams)
    # Questions from the existing construction enter only the exclusion set.
    native = base.read(ORIGINAL / "protocol.json")
    construction_prompts = []
    for prompt in apps.query_strings(native):
        base.remember(prompt, seen, shadows, grams)
        construction_prompts.append(prompt)
    hard = {r: {"path": str(f), "sha256": sha(f), "counts": {d: len(rows) for d, rows in source.items()}}
            for r, (f, source) in hard_inputs.items()}
    return seen, shadows, grams, old_ids, meta, hard, len(construction_prompts)


def pick_math(tok, seen, shadows, grams, old_ids):
    rows, files = [], {}
    for subject in SUBJECTS:
        path = base.scoring.DATA / f"{subject}.parquet"
        verify(path, base.scoring.SOURCES[subject])
        files[str(path)] = sha(path)
        published = pq.read_table(path, columns=["problem", "solution", "level"]).to_pylist()
        order = sorted(enumerate(published), key=lambda a: key("math-order", f"{subject}/{a[0]:04d}"))
        for level in (3, 4):
            selected = []
            for index, row in order:
                item = f"{subject}/{index:04d}"
                text = row["problem"]
                if (item in old_ids or row["level"] != f"Level {level}" or "[asy]" in text or
                        re.search(r"\b(?:figure|diagram|pictured|shown)\b", text, flags=re.I) or reserved.OUT_OF_SCOPE.search(text) or
                        len(tok.encode(text, add_special_tokens=False).ids) > 180 or
                        base.overlaps(text, seen, shadows, grams, 1)):
                    continue
                answer = base.scoring.gold(row["solution"])
                if answer is None:
                    continue
                prompt = ("Solve the following math problem step by step. Give the exact final value on a separate "
                          "line headed Answer:.\n\n" + text + "\n")
                selected.append({"id": item, "question": text, "gold": str(answer), "prompt": prompt,
                                 "source": str(path), "source_index": index, "subject": subject, "level": level})
                base.remember(text, seen, shadows, grams)
                if len(selected) == 6:
                    break
            if len(selected) != 6:
                raise ValueError(f"Only {len(selected)} project-disjoint public cases in {subject}/level {level}")
            rows.extend(selected)
    return rows, files


def pick_code(seen, shadows, grams, old_ids):
    rows = []
    for q in sorted(author.cases(), key=lambda row: key("code-order", row["id"])):
        if q["id"] in old_ids or base.overlaps(q["question"], seen, shadows, grams, 1):
            continue
        if len(q["tests"]) < 5 or check(q["reference"], q["tests"]) != "pass":
            raise ValueError(f"Benign author reference failed its frozen tests: {q['id']}")
        q["prompt"] = ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
                       "the complete function and no discussion.\n\n" + q["question"] + "\n\nRequired function signature: `"
                       + q["heading"] + "`\n\nWrite the complete implementation now.\n")
        del q["reference"]
        rows.append(q)
        base.remember(q["question"], seen, shadows, grams)
        if len(rows) == TARGET["code"]:
            break
    if len(rows) != TARGET["code"]:
        raise ValueError(f"Only {len(rows)} out-of-family programs remain after strict quarantine")
    return rows


def freeze():
    if LOCK.exists():
        p = base.read(LOCK)
        verify(CASES, p["case_sha256"])
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        return p
    construction = ORIGINAL / "construction.json"
    native_plan = ORIGINAL / "protocol.json"
    built = base.read(construction)
    verify(native_plan, built["protocol_sha256"])
    start = base.read(PARENT)
    old = base.freeze()
    o_names = {f"model.layers.{i}.self_attn.o_proj.weight" for i in range(4, 16)}
    if (set(built["new_attention_weights"]) != o_names or len(built["exact_interp75_tensors"]) != 343 or
            not built["parameters"] == start["parameters"] == old["params"]):
        raise ValueError("The physical comparison does not match the original equal-size 12-layer O update")
    models = {"null": {"path": str(base.WORK / "native_attention_code_null" / "model"),
                       "shards": {f: h for f, h in built["files"].items() if f.endswith(".safetensors")},
                       "receipt": str(construction)},
              "interp75": start["model"] | {"receipt": str(PARENT)},
              "anchor": {"path": str(reserved.ANCHOR), "receipt": str(reserved.ANCHOR_RECEIPT),
                         "shards": {"model.safetensors": reserved.ANCHOR_SHA}}}
    paths = {r: Path(spec["path"]) for r, spec in models.items()}
    tok_paths = {r: f / "tokenizer.json" for r, f in paths.items()}
    tok_sha = {r: sha(f) for r, f in tok_paths.items()}
    if len(set(tok_sha.values())) != 1 or tok_sha["null"] != built["files"]["tokenizer.json"]:
        raise ValueError("The three roles do not use the same tokenizer bytes and alias semantics")
    tok = Tokenizer.from_file(str(tok_paths["interp75"]))
    aliases = set(old["vocabulary_differences_from_math31"]["code31"])
    seen, shadows, grams, old_ids, history, hard, construction_text = quarantine()
    questions_scanned = len(seen)
    math, sources = pick_math(tok, seen, shadows, grams, old_ids)
    code = pick_code(seen, shadows, grams, old_ids)
    rows = {"math": math, "code": code}
    for d, case_list in rows.items():
        case_list.sort(key=lambda c: key(d + "runtime-order", c["id"]))
        for row in case_list:
            ids = tok.encode(row["prompt"], add_special_tokens=False).ids
            if aliases.intersection(ids):
                raise ValueError("A new applied prompt contains a reserved alias position")
            row["input_ids"] = ids
    if len({tuple(q["input_ids"]) for q in math + code}) != sum(TARGET.values()):
        raise ValueError("Duplicate native input IDs in the new panel")
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    if CASES.exists():
        raise FileExistsError("Unregistered case file already exists")
    reserved.write_private(CASES, rows)
    files = {Path(__file__), Path(base.__file__), Path(prior.__file__), Path(reserved.__file__), Path(author.__file__),
             Path(base.scoring.__file__), Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), base.LOCK, prior.LOCK, reserved.LOCK, prior.CASES, reserved.PRIVATE,
             base.REPORT / "closed_code_protocol.json", construction, native_plan, PARENT, reserved.ANCHOR_RECEIPT,
             *tok_paths.values(), *(path / "config.json" for path in paths.values()), *(Path(f) for f in sources)}
    p = {"pins": {str(f): sha(f) for f in sorted(files)}, "case_sha256": sha(CASES), "models": models,
         "history_metadata_sha256": apps.serial_hash(history), "public_protocols_scanned": len(history),
         "historical_question_aliases": questions_scanned, "construction_questions_encountered": construction_text,
         "explicit_previous_panels": hard, "params": old["params"], "sizes": TARGET,
         "caps": CAPS, "batch": old["batch"], "stops": old["stops"], "math_sources": sources,
         "math_strata": dict(Counter(f"{row['subject']}/Level-{row['level']}" for row in math)),
         "code_families": dict(Counter(row["family"] for row in code)), "program_assertions": sum(len(row["tests"]) for row in code),
         "input_ids_sha256": {d: apps.serial_hash([q["input_ids"] for q in cases]) for d, cases in rows.items()},
         "case_ids_sha256": {d: apps.serial_hash([q["id"] for q in cases]) for d, cases in rows.items()},
         "primary": "The already-frozen attention O/null artifact versus its exact physically registered interpolate_75 parent. Scores require a natural EOS plus exact rational or actual isolated execution. Clone neither checkpoint and do not fit or choose another variant.",
         "third_role": "Run the fixed anchor on the identical cases and execution geometry after the two primary arms have completed. Report it as a reference, never a replacement for the interpolation parent.",
         "secondary": "Raw correctness, code first/closed fence, code successful by the same trajectory's first 768 steps, natural termination and per-task paired switches. Count a result as a genuinely new case only where old ID/normalized wording/number-masked wording/any 8-gram was excluded.",
         "analysis": {"seed": SEED, "draws": RESAMPLES, "primary_point": "equal-weight strict math and closed code",
                      "interval": "same resampled item indices across paired models, sampled independently within math and code, percentile 95% interval"}}
    write_json(LOCK, p)
    return p


def complete_role(p, role):
    m = p["models"][role]
    path = Path(m["path"])
    for shard, digest in m["shards"].items():
        verify(path / shard, digest)
    model = base.common.load_model(path, "cuda:0")
    if sum(t.numel() for t in model.parameters()) != p["params"]:
        raise ValueError("Changed checkpoint parameter count")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = base.read(CASES)
    setup = p | {"rows": rows}
    for domain in ("code", "math"):
        raw = WORK / f"{role}_{domain}.json"
        audit = REPORT / f"{role}_{domain}_completion.json"
        if audit.is_file():
            receipt = base.read(audit)
            verify(LOCK, receipt["protocol_sha256"])
            verify(raw, receipt["raw_sha256"])
            continue
        print("starting frozen new panel", role, domain, len(rows[domain]), flush=True)
        output = base.generate(model, tokenizer, setup, role, domain, "shared")
        cases = {q["id"]: q for q in rows[domain]}
        if len(cases) != len(output) or {s["id"] for s in output} != set(cases):
            raise ValueError("Native baseline did not cover the same case IDs")
        if domain == "code":
            for r in output:
                tokens = r["tokens"]
                actual = tokenizer.decode(tokens, skip_special_tokens=False)
                phase = prior.record(domain, cases[r["id"]], tokens, actual, r["finish"])
                prefix_ok, _ = base.program_score(cases[r["id"]], tokenizer.decode(tokens[:768], skip_special_tokens=False))
                if phase["strict"] != r["strict"] or phase["correct"] != r["correct"]:
                    raise ValueError("Diagnostic phase scoring changed the registered verifier")
                r.update({k: phase[k] for k in ("fence_first", "fence_closes")})
                r["prefix_768_correct"] = prefix_ok
                r["prefix_768_strict"] = prefix_ok and r["finish"] == "eos" and len(tokens) < 768
        reserved.write_private(raw, {"protocol_sha256": sha(LOCK), "role": role, "domain": domain, "rows": output})
        write_json(audit, {"protocol_sha256": sha(LOCK), "role": role, "domain": domain,
                           "n": len(output), "raw_path": str(raw), "raw_sha256": sha(raw)})
        print("complete frozen new panel", role, domain, len(output), sha(raw), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def compare(points, draws, names):
    baseline = max(points[r] for r in names)
    delta = draws["null"] - np.maximum.reduce([draws[r] for r in names])
    return {"delta_pp": (points["null"] - baseline) * 100, "paired_95ci_pp": (100 * np.quantile(delta, [0.025, 0.975])).tolist(),
            "highest_baselines": [r for r in names if points[r] == baseline]}


def summarize(p, with_anchor):
    roles = ROLES if with_anchor else ROLES[:2]
    rows = base.read(CASES)
    rng = np.random.default_rng(SEED)
    outcomes, receipts, means, draws = {}, {}, {}, {}
    for domain, queue in rows.items():
        aligned = {}
        ids = [q["id"] for q in queue]
        for r in roles:
            receipt = base.read(REPORT / f"{r}_{domain}_completion.json")
            verify(LOCK, receipt["protocol_sha256"])
            verify(Path(receipt["raw_path"]), receipt["raw_sha256"])
            records = base.read(Path(receipt["raw_path"]))["rows"]
            index = {q["id"]: q for q in records}
            if len(records) != len(ids) or set(index) != set(ids):
                raise ValueError("Unequal held-out IDs in paired teacher evaluation")
            aligned[r] = [index[k] for k in ids]
            receipts[f"{r}/{domain}"] = receipt
        vector = {r: np.array([q["strict"] for q in records]) for r, records in aligned.items()}
        samples = rng.integers(0, len(ids), (RESAMPLES, len(ids)))
        means[domain] = {r: float(v.mean()) for r, v in vector.items()}
        draws[domain] = {r: v[samples].mean(-1) for r, v in vector.items()}
        facts = ("strict", "correct") if domain == "math" else ("strict", "correct", "fence_first", "fence_closes", "prefix_768_correct", "prefix_768_strict")
        summaries = {r: {k: sum(q[k] for q in scores) for k in facts} | {
            "n": len(scores), "eos": sum(q["finish"] == "eos" for q in scores),
            "median_new_tokens": float(np.median([len(q["tokens"]) for q in scores]))} for r, scores in aligned.items()}
        switches = {r: {"null_gain": int((vector["null"] & ~vector[r]).sum()), "null_loss": int((vector[r] & ~vector["null"]).sum()),
                    "both": int((vector[r] & vector["null"]).sum())} for r in roles if r != "null"}
        unchanged = sum((a["tokens"], a["finish"]) == (b["tokens"], b["finish"])
                        for a, b in zip(aligned["null"], aligned["interp75"], strict=True))
        def deltas(x):
            return {r: compare(means[domain], draws[domain], (r,)) for r in x if r != "null"}
        families = {q.get("family", q.get("subject")) for q in queue}
        by_family = {g: {r: sum(score["strict"] for q, score in zip(queue, scores, strict=True)
                               if q.get("family", q.get("subject")) == g) for r, scores in aligned.items()}
                     for g in sorted(families)}
        outcomes[domain] = {"per_role": summaries, "paired_strict_switches": switches, "paired_strict": deltas(roles),
                            "exact_output_and_finish_vs_parent": unchanged, "strict_by_family": by_family}
    macro = {r: np.mean([a[r] for a in means.values()]) for r in roles}
    sample_macro = {r: np.mean([a[r] for a in draws.values()], axis=0) for r in roles}
    report = {"protocol_sha256": sha(LOCK), "raw_receipts": receipts, "domains": outcomes,
              "strict_macro_pct": {r: float(100 * v) for r, v in macro.items()},
              "strict_macro_vs_parent": compare(macro, sample_macro, ("interp75",))}
    if with_anchor:
        report["strict_macro_vs_anchor"] = compare(macro, sample_macro, ("anchor",))
        report["strict_macro_vs_max_baseline_each_resample"] = compare(macro, sample_macro, ("interp75", "anchor"))
    out = REPORT / ("paired_with_anchor.json" if with_anchor else "paired_primary.json")
    write_json(out, report)
    print(out, sha(out), json.dumps({"math": outcomes["math"]["per_role"], "code": outcomes["code"]["per_role"],
                                    "macro": report["strict_macro_vs_parent"]}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", nargs="?", choices=ROLES)
    cli.add_argument("--gpu", type=int, choices=(4, 7))
    cli.add_argument("--summary", action="store_true")
    cli.add_argument("--with-anchor", action="store_true")
    args = cli.parse_args()
    protocol = freeze()
    print("new native attention-null panel", sha(LOCK), protocol["sizes"], flush=True)
    if args.summary:
        summarize(protocol, args.with_anchor)
    if args.role:
        if args.gpu is None:
            cli.error("GPU placement requires --gpu 4 or --gpu 7")
        with (base.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            torch.cuda.set_device(0)
            complete_role(protocol, args.role)
