"""Test the single existing five-row compiled OLMo checkpoint on fresh tasks."""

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
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_think_complementarity as base
from scripts import eval_olmo3_think_reserved_panel as reserved
from scripts import olmo3_compiled_framing_holdout_programs as author
from scripts import prepare_olmo31_branch_supervision as apps
from scripts.ifeval_run import sha, verify, write_json

REPORT = base.REPORT / "compiled_framing_holdout"
WORK = base.WORK / "compiled_framing_holdout"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
BUILD = base.REPORT / "compiled_code_framing"
ARTIFACT = BUILD / "compiled_framing.json"
DRAFTS = ("prealgebra", "intermediate_algebra", "precalculus", "geometry")
ROLES = ("compiled", "anchor", "think")
CAP = {"math": 2048, "code": 1536}
LIMIT = {"math": 32, "code": 24}
SEED = 2026122007
OPEN = re.compile(r"^[ \t]*```(?:python|py)?[ \t]*\r?\n", re.M | re.I)
CLOSED = re.compile(r"^[ \t]*```[ \t]*$", re.M)


def key(kind, text):
    return hashlib.sha256(f"compiled-framing/fresh/v1/{kind}/{text}".encode()).digest()


def inventory():
    seen, _, _, history = reserved.history()
    math_ids = set()
    for name in history:
        f = Path(name)
        if f.suffix != ".json":
            continue
        math_ids.update(f"{topic}/{i}" for topic, i in reserved.MATH_ID.findall(f.read_text()) if topic in DRAFTS)
    shapes = {apps.shape(value) for value in seen}
    grams = set().union(*(apps.grams(value) for value in seen))
    # Prior holdout inputs are permanently exposed. Read their IDs and questions only, not outcome rows.
    verify(reserved.PRIVATE, base.read(reserved.LOCK)["sealed_cases_sha256"])
    original = base.read(reserved.PRIVATE)
    for d, cases in original.items():
        for case in cases:
            base.remember(case["question"], seen, shapes, grams)
            if d == "math":
                math_ids.add(case["id"])
    del original
    old = base.read(BUILD / "protocol.json")
    for side in ("code_fit", "math_guard"):
        for q in old[side]:
            for text in apps.query_strings(q):
                base.remember(text, seen, shapes, grams)
            if q.get("id"):
                math_ids.add(q["id"])
    return seen, shapes, grams, math_ids, history


def math_panel(tok, seen, shapes, grams, excluded):
    rows, source = [], {}
    for topic in DRAFTS:
        f = base.scoring.DATA / f"{topic}.parquet"
        verify(f, base.scoring.SOURCES[topic])
        source[str(f)] = sha(f)
        data = pq.read_table(f, columns=["problem", "solution", "level"]).to_pylist()
        ranked = sorted(enumerate(data), key=lambda row: key("math", f"{topic}/{row[0]:04d}"))
        for level in (3, 4):
            selected = []
            for index, case in ranked:
                name = f"{topic}/{index:04d}"
                text = case["problem"]
                if (name in excluded or case["level"] != f"Level {level}" or "[asy]" in text or
                        re.search(r"\b(?:figure|diagram|pictured|shown)\b", text, flags=re.I) or
                        reserved.OUT_OF_SCOPE.search(text) or len(tok.encode(text, add_special_tokens=False).ids) > 180 or
                        base.overlaps(text, seen, shapes, grams, 1)):
                    continue
                answer = base.scoring.gold(case["solution"])
                if answer is None:
                    continue
                prompt = ("Solve the following math problem step by step. Give the exact final value on a separate "
                          "line headed Answer:.\n\n" + text + "\n")
                selected.append({"id": name, "subject": topic, "level": level, "question": text,
                                 "source": str(f), "source_index": index, "gold": str(answer), "prompt": prompt})
                base.remember(text, seen, shapes, grams)
                if len(selected) == 4:
                    break
            if len(selected) != 4:
                raise ValueError(f"Only {len(selected)} independent public math items for {topic}/level {level}")
            rows.extend(selected)
    return rows, source


def code_panel(seen, shapes, grams):
    rows = []
    for q in sorted(author.cases(), key=lambda row: key("code", row["id"])):
        if base.overlaps(q["question"], seen, shapes, grams, 2):
            continue
        if len(q["tests"]) < 5 or check(q["reference"], q["tests"]) != "pass":
            raise ValueError(f"Author reference failed isolated assertions: {q['id']}")
        q["prompt"] = ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
                       "the complete function and no discussion.\n\n" + q["question"] + "\n\nRequired function signature: `"
                       + q["heading"] + "`\n\nWrite the complete implementation now.\n")
        del q["reference"]
        rows.append(q)
        base.remember(q["question"], seen, shapes, grams)
        if len(rows) == LIMIT["code"]:
            break
    if len(rows) != LIMIT["code"]:
        raise ValueError(f"The code quarantine left only {len(rows)} valid author tasks")
    return rows


def freeze():
    if LOCK.is_file():
        p = base.read(LOCK)
        for path, digest in p["pins"].items():
            verify(Path(path), digest)
        verify(CASES, p["private_case_sha256"])
        return p
    previous = base.freeze()
    specimen = base.read(ARTIFACT)
    if specimen["parameters"] != previous["params"] or len(specimen["independent_recovery"]["only_edited_rows"]) != 5:
        raise ValueError("The physical artifact is not the frozen five-row checkpoint")
    compiled = specimen["model"] | {"receipt": str(ARTIFACT)}
    models = {"compiled": compiled, "anchor": {"path": str(reserved.ANCHOR), "receipt": str(reserved.ANCHOR_RECEIPT),
                "shards": {"model.safetensors": reserved.ANCHOR_SHA}}, "think": previous["models"]["think"]}
    tok_files = {r: Path(q["path"]) / "tokenizer.json" for r, q in models.items()}
    tokenizers = {r: Tokenizer.from_file(str(f)) for r, f in tok_files.items()}
    tok = tokenizers["anchor"]
    if len({tuple(x.id_to_token(t) for t in previous["stops"]) for x in tokenizers.values()}) != 1:
        raise ValueError("Natural stops differ across comparison tokenizers")
    aliases = {j for j in range(tok.get_vocab_size()) if any(t.id_to_token(j) != tok.id_to_token(j) for t in tokenizers.values())}
    seen, shapes, grams, math_ids, archive = inventory()
    old_count = len(seen)
    math, files = math_panel(tok, seen, shapes, grams, math_ids)
    code = code_panel(seen, shapes, grams)
    rows = {"math": math, "code": code}
    for d, cases in rows.items():
        cases.sort(key=lambda row: key(d + "-run-order", row["id"]))
        for q in cases:
            ids = tok.encode(q["prompt"], add_special_tokens=False).ids
            if aliases.intersection(ids) or any(t.encode(q["prompt"], add_special_tokens=False).ids != ids for t in tokenizers.values()):
                raise ValueError("Nonidentical reserved input coordinates")
            q["input_ids"] = ids
    all_cases = math + code
    if len({tuple(q["input_ids"]) for q in all_cases}) != sum(LIMIT.values()):
        raise ValueError("Duplicate input in new held-out panel")
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    if CASES.exists():
        raise FileExistsError("Unregistered private evidence already exists; check initial freeze integrity")
    reserved.write_private(CASES, rows)
    paths = {Path(__file__), Path(author.__file__), Path(base.__file__), Path(reserved.__file__),
             Path(base.scoring.__file__), Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
             base.LOCK, base.REPORT / "closed_code_protocol.json", reserved.LOCK, ARTIFACT,
             BUILD / "protocol.json", BUILD / "reproduction_audit.json", *tok_files.values(),
             *(Path(q["path"]) / "config.json" for q in models.values()),
             *(Path(q["receipt"]) for q in models.values()), *(Path(s) for s in files)}
    p = {"pins": {str(f): sha(f) for f in sorted(paths)}, "private_case_sha256": sha(CASES), "models": models,
         "baseline_meta_names_sha256": hashlib.sha256(str(sorted(archive.items())).encode()).hexdigest(),
         "historical_prompt_aliases": old_count, "sizes": LIMIT, "reserved_aliases": sorted(aliases),
         "input_ids_sha256": {d: apps.serial_hash([q["input_ids"] for q in cases]) for d, cases in rows.items()},
         "case_ids_sha256": {d: apps.serial_hash([q["id"] for q in cases]) for d, cases in rows.items()},
         "math_strata": dict(Counter(f"{q['subject']}/Level-{q['level']}" for q in math)),
         "code_family_counts": dict(Counter(q["family"] for q in code)), "code_assertions": sum(len(q["tests"]) for q in code),
         "params": previous["params"], "stops": previous["stops"], "caps": CAP, "batch": previous["batch"],
         "selection": "The sole artifact was physically recovered and fixed earlier. Exact same participant weights, no rescaling, no new fit and no candidate ranking. Previous 48/32 and original 16/16 cases excluded, as well as all known construction input text and sibling IDs; both old panels remain exposed permanently.",
         "primary": "Actual natural stop and exact explicit rational, or isolated execution of the complete code on all fixed assertions. Same frozen shared math and closed-function requests. Unrestricted greedy continuation with audited native BF16 Flash KV and layered RoPE.",
         "analysis": "Paired 20000 percentile bootstrap with seed pinned. Report code and math separately and judge actual effect vs unchanged anchor, treating Think as a full independent reference. Include mathematical identity of emitted token IDs plus stop, true EOS, code-fence framing, raw correctness, and free code execution at the 768 prefix as supplemental."}
    write_json(LOCK, p)
    return p


def record(domain, row, tokens, output, finish):
    correct, detail = base.score(domain, row, output)
    data = {"id": row["id"], "tokens": tokens, "finish": finish, "correct": correct,
            "strict": correct and finish == "eos", "detail": detail}
    if domain == "code":
        final = output.rsplit("</think>", 1)[-1].strip()
        start = OPEN.search(final)
        data |= {"fence_opens": start is not None, "fence_first": start is not None and start.start() == 0,
                 "fence_closes": start is not None and CLOSED.search(final, pos=start.end()) is not None}
    return data


@torch.inference_mode()
def run_model(p, role):
    spec = p["models"][role]
    root = Path(spec["path"])
    for f, digest in spec["shards"].items():
        verify(root / f, digest)
    if role == "think" and base.read(root / "source.json") != base.read(Path(spec["receipt"])):
        raise ValueError("Expected the complete official Think checkpoint")
    model = base.common.load_model(root, "cuda:0")
    if sum(t.numel() for t in model.parameters()) != p["params"]:
        raise ValueError("Unexpected dense checkpoint size")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    cases = base.read(CASES)
    for d in ("code", "math"):
        path = WORK / f"{role}_{d}.json"
        if path.is_file():
            verify(LOCK, base.read(path)["protocol_sha256"])
            continue
        queue = [(case, case["input_ids"], p["caps"][d]) for case in cases[d]]
        context = ((max(len(ids) + limit for _, ids, limit in queue) + 127) // 128) * 128
        print("starting native frozen comparison", role, d, len(queue), flush=True)
        witness = base.common.WitnessTokenizer(tok)
        scores = []
        with decoder_layer_rope():
            native = Decoder(model, batch=p["batch"], context=context)
            for case, output, length, end in native.generate(queue, p["stops"], witness, lambda *_: False):
                tokens = list(witness.ids)
                if len(tokens) != length or tok.decode(tokens, skip_special_tokens=False) != output:
                    raise ValueError("Native comparison witness mismatch")
                score = record(d, case, tokens, output, end)
                if d == "code":
                    passed, _ = base.program_score(case, tok.decode(tokens[:768], skip_special_tokens=False))
                    score["raw_768"] = passed
                    score["strict_768"] = passed and end == "eos" and length < 768
                scores.append(score)
        if len(scores) != len(queue) or {s["id"] for s in scores} != {q["id"] for q in cases[d]}:
            raise ValueError("Wrong IDs in native comparison")
        reserved.write_private(path, {"protocol_sha256": sha(LOCK), "role": role, "domain": d, "rows": scores})
        coverage = {"protocol_sha256": sha(LOCK), "raw_sha256": sha(path), "raw_path": str(path), "n": len(scores)}
        write_json(REPORT / f"{role}_{d}_completion.json", coverage)
        print("finished native frozen comparison", role, d, len(scores), sha(path), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def summarize():
    p = freeze()
    cases = base.read(CASES)
    rng = np.random.default_rng(SEED)
    files, summary, averages, draws = {}, {}, {}, {}
    for d, rows in cases.items():
        n = len(rows)
        ids = [q["id"] for q in rows]
        aligned = {}
        for role in ROLES:
            receipt = base.read(REPORT / f"{role}_{d}_completion.json")
            verify(LOCK, receipt["protocol_sha256"])
            path = Path(receipt["raw_path"])
            verify(path, receipt["raw_sha256"])
            raw = base.read(path)["rows"]
            data = {q["id"]: q for q in raw}
            if receipt["n"] != n or len(raw) != len(data) or set(data) != set(ids):
                raise ValueError("Prediction IDs do not match frozen case order")
            aligned[role] = [data[k] for k in ids]
            files[f"{role}/{d}"] = receipt
        metrics = ("correct", "strict") if d == "math" else ("correct", "strict", "raw_768", "strict_768", "fence_first", "fence_closes")
        points = {r: {key: sum(q[key] for q in score) for key in metrics} | {
                  "n": n, "eos": sum(q["finish"] == "eos" for q in score),
                  "median_length": float(np.median([len(q["tokens"]) for q in score]))} for r, score in aligned.items()}
        vectors = {r: np.array([q["strict"] for q in score]) for r, score in aligned.items()}
        resample = rng.integers(0, n, size=(20000, n))
        draws[d] = {r: v[resample].mean(-1) for r, v in vectors.items()}
        averages[d] = {r: float(v.mean()) for r, v in vectors.items()}
        delta = {r: {"delta_pp": 100 * (averages[d]["compiled"] - averages[d][r]),
                     "paired_95ci_pp": (100 * np.quantile(draws[d]["compiled"] - draws[d][r], [0.025, 0.975])).tolist(),
                     "compiled_only": int((vectors["compiled"] & ~vectors[r]).sum()),
                     "other_only": int((vectors[r] & ~vectors["compiled"]).sum())} for r in ("anchor", "think")}
        same = sum((a["tokens"], a["finish"]) == (b["tokens"], b["finish"])
                   for a, b in zip(aligned["compiled"], aligned["anchor"], strict=True))
        families = {}
        if d == "code":
            for group in sorted({q["family"] for q in rows}):
                wanted = [i for i, q in enumerate(rows) if q["family"] == group]
                families[group] = {"n": len(wanted), **{r: int(v[wanted].sum()) for r, v in vectors.items()}}
        summary[d] = {"per_role": points, "paired_strict": delta, "exact_compiled_vs_anchor_tokens_and_stop": same,
                      "families": families}
    joint = {r: sum(a[r] for a in averages.values()) / len(averages) for r in ROLES}
    raw_draw = {r: sum(a[r] for a in draws.values()) / len(draws) for r in ROLES}
    max_other = np.maximum(raw_draw["anchor"], raw_draw["think"])
    results = {"protocol_sha256": sha(LOCK), "raw_receipts": files, "domains": summary,
               "equal_weighted_strict_pct": {r: 100 * v for r, v in joint.items()},
               "versus_highest_baseline_macro_delta_pp": 100 * (joint["compiled"] - max(joint["anchor"], joint["think"])),
               "versus_baseline_macro_ci_pp": (100 * np.quantile(raw_draw["compiled"] - max_other, [0.025, 0.975])).tolist()}
    out = REPORT / "paired_results.json"
    write_json(out, results)
    print(out, sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="*")
    parser.add_argument("--gpu", type=int, choices=(4, 7))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if set(args.roles) - set(ROLES):
        parser.error(f"roles must come from {', '.join(ROLES)}")
    protocol = freeze()
    print("frozen new compiled framing holdout", sha(LOCK), protocol["sizes"], flush=True)
    if args.summary:
        summarize()
    if args.roles:
        if args.gpu is None:
            parser.error("GPU placement requires --gpu 4 or --gpu 7")
        with (base.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            torch.cuda.set_device(0)
            for r in args.roles:
                run_model(protocol, r)
