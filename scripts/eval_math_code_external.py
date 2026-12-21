"""Prospective, disjoint ASDiv arithmetic and original MBPP execution evaluation."""

import argparse
import ast
import json
import operator
import re
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.generation import early_stop, load_rows, prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_code_channel_mbpp as old_mbpp
from scripts import eval_math_rollout_gsmhard as old_math
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_phase_svamp import words

ASDIV = Path("data/diagnostics/asdiv.xml")
ASDIV_REVISION = "883f90a9a65bf00304ba8f37423910fe743abc47"
ASDIV_SHA256 = "ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929"
LOCK = REPORTS / "math_code_external_lock.json"
WORK = Path("results/ifeval_fusion/math_code_external")
TEACHERS = ("olmo-code", "olmo-math31")
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
DECIMAL = re.compile(r"^([-+]?\d+(?:\.\d+)?)(?:\s*\([^\d]*\))?$")


def expression(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value)), 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value, count = expression(node.operand)
        return -value, count
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
        left, m = expression(node.left)
        right, n = expression(node.right)
        return OPERATIONS[type(node.op)](left, right), m + n + 1
    raise ValueError("Not an arithmetic expression")


def math_pool(previous):
    blocked = set().union(*(old_math.grams(q) for q in previous))
    exact = {words(q) for q in previous}
    for item in ElementTree.parse(ASDIV).findall(".//Problem"):
        lhs, equal, rhs = item.findtext("Formula", "").partition("=")
        answer = DECIMAL.fullmatch(item.findtext("Answer", "").strip().replace(",", ""))
        if not equal or not answer or "=" in rhs or item.get("Grade") not in {"3", "4", "5", "6"}:
            continue
        try:
            value, count = expression(ast.parse(lhs.strip(), mode="eval").body)
            if count < 2 or value != Fraction(rhs.strip()) or value != Fraction(answer[1]):
                continue
        except (ValueError, SyntaxError, ZeroDivisionError):
            continue
        text = f"{item.findtext('Body').strip()} {item.findtext('Question').strip()}"
        if words(text) in exact or blocked & old_math.grams(text):
            continue
        yield {"id": item.attrib["ID"], "task": "gsm_diag", "question": text, "answer": answer[1],
               "operation_count": count, "grade": item.attrib["Grade"]}


def code_pool(previous, already_used):
    blocked = set().union(*(old_mbpp.grams(words(q)) for q in previous))
    exact = {words(q) for q in previous}
    for line in old_mbpp.CORPUS.read_text().splitlines():
        item = json.loads(line)
        key = f"mbpp-test-{item['task_id']}"
        if key in already_used or not 11 <= item["task_id"] <= 510:
            continue
        if item["test_setup_code"].strip() or len(item["test_list"]) < 2:
            continue
        text = item["text"].strip()
        if words(text) in exact or blocked & old_mbpp.grams(words(text)):
            continue
        yield {"id": key, "task": "mbpp_diag", "question": text, "tests": item["test_list"],
               "author_reference": item["code"]}


def choose(pool, settings, tokenizer, n, task):
    ranked = sorted(pool, key=lambda row: sha256(f"drydistill/external/v1/{row['id']}".encode()).digest())
    receipts, seen, rejected = [], set(), []
    for row in ranked:
        grams = old_math.grams(row["question"]) if task == "math" else old_mbpp.grams(words(row["question"]))
        if seen & grams:
            rejected.append([row["id"], "8gram duplicate within cohort"])
            continue
        if task == "code":
            outcome = check(row.pop("author_reference"), row["tests"])
            if outcome != "pass":
                rejected.append([row["id"], f"author reference: {outcome}"])
                continue
        seen.update(grams)
        text, budget = prompt(row, settings)
        receipts.append({"row": row, "input_ids": tokenizer.encode(text, add_special_tokens=False).ids,
                         "limit": budget})
        if len(receipts) == n:
            return receipts, rejected, len(ranked)
    raise ValueError(f"Only {len(receipts)} disjoint verified {task} instances are available")


def freeze():
    verify(ASDIV, ASDIV_SHA256)
    verify(old_mbpp.CORPUS, old_mbpp.DATA_SHA256)
    diag_lock = read_json(diagnostic.LOCK)
    source_config = read_json(Path("configs/math_code_channel_formal.json"))
    settings = diag_lock["archived_code_settings"]["config"]
    old_m = read_json(old_math.LOCK)["cohort"]
    old_c = read_json(old_mbpp.LOCK)["cohort"]
    svamp = Path("data/diagnostics/svamp.json")
    scope = {"script_sha256": sha(__file__), "asdiv_sha256": ASDIV_SHA256, "asdiv_revision": ASDIV_REVISION,
             "mbpp_sha256": old_mbpp.DATA_SHA256, "mbpp_revision": old_mbpp.REVISION,
             "diagnostic_lock_sha256": sha(diagnostic.LOCK), "previous_math_sha256": sha(old_math.LOCK),
             "previous_code_sha256": sha(old_mbpp.LOCK), "settings": settings,
             "teachers": source_config["teacher_manifests_sha256"],
             "math_n": 160, "code_n": 160, "svamp_sha256": sha(svamp), "seed": 20261219,
             "long_cache_rule": "Keep the original cache for fitting prompts and bucket each longer prompt separately."}
    if LOCK.exists():
        locked = read_json(LOCK)
        if any(locked[k] != v for k, v in scope.items()):
            raise ValueError("The prospective external protocol changed")
        return locked
    prior_math = [row["question"] for task in ("gsm8k", "gsm_diag") for row in load_rows(task)]
    prior_math += [item["row"]["question"] for item in old_m]
    prior_math += [r["Body"] + " " + r["Question"] for r in read_json(svamp)]
    prior_code = [row["question"] for task in ("humaneval", "mbpp_diag") for row in load_rows(task)]
    prior_code += [item["row"]["question"] for item in old_c]
    tok = Tokenizer.from_file(settings["tokenizer"])
    math, math_rejected, m = choose(math_pool(prior_math), settings, tok, scope["math_n"], "math")
    used = {item["row"]["id"] for item in old_c}
    code, code_rejected, c = choose(code_pool(prior_code, used), settings, tok, scope["code_n"], "code")
    result = scope | {"math": math, "code": code, "eligible": {"math": m, "code": c},
                      "excluded_before_selection": {"math": math_rejected, "code": code_rejected}}
    write_json(LOCK, result)
    print(result["eligible"], sha(LOCK), flush=True)
    return result


def receipt(folder):
    return folder / ("source.json" if (folder / "source.json").exists() else "fusion.json")


@torch.inference_mode()
def run(arm, folder, device):
    lock = freeze()
    source = receipt(folder)
    source_hash = sha(source)
    if arm in TEACHERS:
        verify(source, lock["teachers"][arm])
    manifest = read_json(source)
    shards = manifest.get("shards")
    if shards is None:
        shards = {e["path"]: e["lfs"]["oid"] for e in manifest["entries"] if e["path"].endswith(".safetensors")}
    for file, digest in shards.items():
        verify(folder / file, digest)
    output = WORK / f"{arm}.json"
    if output.exists():
        raise FileExistsError(output)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(device)
    settings = lock["settings"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    native = Tokenizer.from_file(str(folder / "tokenizer.json"))
    inputs = []
    for case in lock["math"] + lock["code"]:
        row = case["row"]
        if native.encode(prompt(row, settings)[0], add_special_tokens=False).ids != case["input_ids"]:
            raise ValueError(f"The native tokenizer does not match: {arm}/{row['id']}")
        inputs.append((row, case["input_ids"], case["limit"]))
    inputs.sort(key=lambda r: (r[0]["task"], len(r[1])))
    model = load_model(folder, device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("The parameter budget changed")
    ordinary = settings["cache_length"]
    buckets = {}
    for item in inputs:
        required = len(item[1]) + item[2]
        capacity = max(ordinary, (required + 63) // 64 * 64)
        buckets.setdefault(capacity, []).append(item)
    with decoder_layer_rope(), ThreadPoolExecutor(4) as executor:
        deferred, validation = [], {}
        for capacity, batch in sorted(buckets.items()):
            decoder = Decoder(model, batch=min(settings["batch_size"], len(batch)), context=capacity)
            validation[capacity] = decoder.verify(batch[0][1][:40])
            for row, text, count, reason in decoder.generate(batch, settings["stops"], tok, early_stop):
                trace = {"id": row["id"], "task": row["task"], "text": text, "finish": reason, "tokens": count}
                deferred.append((trace, executor.submit(score, row, text)))
                if len(deferred) % 64 == 0:
                    print(arm, "completed", len(deferred), flush=True)
            del decoder
        rows = [trace | task.result() for trace, task in deferred]
    if len(rows) != len(inputs):
        raise ValueError("Incomplete paired output")
    write_json(output, {"lock_sha256": sha(LOCK), "path": str(folder), "manifest_sha256": source_hash,
                        "verification": validation, "rows": rows})


def report(arm):
    lock = freeze()
    names = (*TEACHERS, arm)
    seen, sources = {}, {}
    for name in names:
        path = WORK / f"{name}.json"
        data = read_json(path)
        verify(LOCK, data["lock_sha256"])
        verify(receipt(Path(data["path"])), data["manifest_sha256"])
        seen[name] = {r["id"]: r for r in data["rows"]}
        if len(seen[name]) != lock["math_n"] + lock["code_n"] or len(seen[name]) != len(data["rows"]):
            raise ValueError("The completed evaluation lost paired rows")
        sources[name] = {"raw_sha256": sha(path), "manifest_sha256": data["manifest_sha256"]}
    results = {}
    for math_metric in ("numeric", "completed_numeric"):
        indicators = {}
        for task, metric in (("math", math_metric), ("code", "executed")):
            task_ids = [r["row"]["id"] for r in lock[task]]
            rows = [[seen[n][i] for i in task_ids] for n in names]
            indicators[metric] = np.asarray([[bool(r["correct"]) and (metric != "completed_numeric" or
                                                                     r["finish"] != "length") for r in by_name]
                                             for by_name in rows], dtype=np.float64)
        points, draws = bootstrap(indicators, 10_000, lock["seed"])
        macro = points["specialty"]
        other_best = draws["specialty"][:2].max(axis=0)
        results[math_metric] = {"counts": {metric: dict(zip(names, values.sum(axis=1).tolist(), strict=True))
                                            for metric, values in indicators.items()},
                                "macro_percent": dict(zip(names, macro.tolist(), strict=True)),
                                "vs_best_pp": float(macro[2] - macro[:2].max()),
                                "paired_95_pp": np.quantile(draws["specialty"][2] - other_best, [0.025, 0.975]).tolist()}
    write_json(REPORTS / f"math_code_external_{arm}_scores.json", {"lock_sha256": sha(LOCK), "sources": sources,
                                                                  "scores": results})
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run" and args.arm:
        run(args.arm, args.checkpoint or Path("data/models") / args.arm, args.device)
    elif args.action == "report" and args.arm not in (None, *TEACHERS):
        report(args.arm)
    else:
        parser.error("run and report require a valid arm")
