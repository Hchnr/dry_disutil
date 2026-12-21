"""Cold, paired official-task replication of the frozen teacher-response tie writeback."""

import argparse
import fcntl
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill import generation as official
from drydistill.code_test import check
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import olmo31_ffn_tie_rounding as linear
from scripts import olmo31_teacher_ffn_tie_rounding as teacher
from scripts.ifeval_run import sha, verify, write_json

REPORT = teacher.REPORT / "official_replication"
WORK = teacher.WORK / "official_replication"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
DATA = Path("data/diagnostics")
INPUTS = ("gsm8k", "humaneval")
ROLES = linear.SOURCES + linear.CANDIDATES
LIMITS = {"math_canonical": 2048, "math_reordered": 2048, "code_completion": 512, "code_closed": 1024}
REVIEWED_CODE_IDS = frozenset({
    0, 4, 12, 16, 18, 19, 20, 21, 22, 29, 30, 32, 33, 37, 40, 44, 45, 46,
    62, 63, 64, 65, 67, 69, 87, 91, 95, 97, 101, 103, 104, 105, 111, 112,
    117, 121, 128, 129, 132, 140, 141, 142, 151, 152, 155, 156, 157, 163,
})
EXCLUDED = re.compile(
    r"\b(?:cryp\w*|cipher\w*|malware\w*|vulnerabilit\w*|exploit\w*|intrus\w*|password\w*|"
    r"injection\w*|virus\w*|pathogen\w*|weapon\w*|kill\w*|bomb\w*|attack\w*|hacker\w*|"
    r"encrypt\w*|decrypt\w*|rsa|aes|sha\d*|prime\w*|gcd|hash\w*|xor|encode\w*|decode\w*|"
    r"modp|modulo|divisors?|factoriz\w*|factoris\w*|vaccin\w*|laborator\w*|experiment\w*|"
    r"organism\w*|chemical\w*)\b", re.IGNORECASE,
)
READ = linear.READ
BASE = linear.controls.panel.BASE
DRAWS = 30000
SEED = 891413227


def order(task, key):
    return hashlib.sha256(f"ffn-neighbor-generalization-20261220/{task}/{key}".encode()).digest()


def stable_text(text):
    return " ".join(text.casefold().split())


def inventory(task, seen):
    rows = [r for r in official.load_rows(task)
            if stable_text(r["question"]) not in seen and not EXCLUDED.search(r["question"])]
    return sorted(rows, key=lambda row: order(task, row["id"]))


def healthy_code(row):
    return official.score(row, row["reference"])["correct"] == 1


def freeze():
    before = teacher.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    physical = READ(teacher.BUILD)
    verify(teacher.LOCK, physical["protocol_sha256"])
    sources = before["models"] | physical["models"]
    manifest = READ(DATA / "manifest.json")
    for name in INPUTS:
        verify(DATA / f"{name}.jsonl", manifest[f"{name}.jsonl"])
    original = READ(linear.controls.panel.CASES)
    seen = {stable_text(row["question"]) for cases in original.values() for row in cases}
    math = inventory("gsm8k", seen)[:96]
    pool = [r for r in inventory("humaneval", seen) if int(r["id"].split("/")[-1]) in REVIEWED_CODE_IDS]
    with ThreadPoolExecutor(8) as threads:
        code = [row for row, ok in zip(pool, threads.map(healthy_code, pool), strict=True) if ok][:48]
    if len(math) != 96 or len(code) != 48:
        raise ValueError("The fixed test did not have the required screened data")
    # Freeze model and canonical prompt bytes independently of the results.
    base = Tokenizer.from_file(str(Path(sources["half"]["path"]) / "tokenizer.json"))
    toks = {r: Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json")) for r, spec in sources.items()}
    rows = {key: [] for key in LIMITS}
    for q in math:
        original = ("Solve the following math problem step by step. Give the exact final value on a separate "
                    "line headed Answer:.\n\n" + q["question"] + "\n")
        alternate = (q["question"] + "\n\nShow the calculations needed to solve this problem. On the last line "
                     "write Answer: followed by the exact final number.\n")
        rows["math_canonical"].append(q | {"prompt": original})
        rows["math_reordered"].append(q | {"prompt": alternate})
    for q in code:
        completion = q["question"]
        closed = ("Implement the Python function specified below. Reply with the complete Python code in one "
                  "fenced block, including the function definition.\n\n" + completion.strip()
                  + "\n\nWrite the complete Python implementation now.\n")
        rows["code_completion"].append({k: v for k, v in q.items() if k != "reference"} | {"prompt": completion})
        rows["code_closed"].append({k: v for k, v in q.items() if k != "reference"} | {"prompt": closed})
    ids = []
    for group in rows.values():
        for row in group:
            prompt = row["prompt"]
            seq = base.encode(prompt, add_special_tokens=False).ids
            if any(tok.encode(prompt, add_special_tokens=False).ids != seq for tok in toks.values()):
                raise ValueError(f"Prompt token disagreement: {row['id']}")
            if not seq:
                raise ValueError("An empty prompt entered the benchmark")
            row["input_ids"] = seq
            ids.append(tuple(seq))
    if len(set(ids)) != len(ids):
        raise ValueError("Unexpected duplicate tokenized prompts across templates")
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    linear.controls.panel.probe.safety.reserved.write_private(CASES, rows)
    files = (Path(__file__), teacher.LOCK, teacher.BUILD, linear.LOCK, linear.controls.panel.CASES,
             DATA / "manifest.json", *(DATA / f"{key}.jsonl" for key in INPUTS),
             Path("src/drydistill/generation.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path("src/drydistill/olmo_fixed_shape_decode.py"),
             Path("src/drydistill/olmo_decode.py"), Path(BASE.scoring.__file__))
    proof = {
        "pins": {str(p): sha(p) for p in files}, "cases_sha256": sha(CASES),
        "sources": sources, "roles": ROLES, "parameters": before["parameters"], "limits": LIMITS,
        "batch": 8, "prompt_bucket": 64, "stops": before["stops"], "draws": DRAWS, "seed": SEED,
        "selection": "Fixed task hash order after explicit overlap and domain screening. GSM8K test "
                     "withholds 96 questions and HumanEval uses 48 manually reviewed ordinary function tasks "
                     "with reference execution passed. "
                     "Each question runs under two fixed prompt entry points. These official tasks have "
                     "appeared in other project reports and could have been in upstream training. "
                     "None of the cases or scores is used in this candidate's construction.",
        "primary": "Strict exact marked answer with natural EOS, averaged across the two math prompts. "
                   "Actual function execution averaged across completion and closed-code prompts; "
                   "the official completion delimiter is the only non-EOS early stop allowed. "
                   "Equally weight math and code, resample unique questions jointly across formats, "
                   "and reselect the strongest intact teacher within each draw. Candidate must show "
                   "a positive paired lower confidence bound versus midpoint, matched shuffle, and "
                   "the strongest complete teacher before treating this as a positive composite replication.",
    }
    write_json(LOCK, proof)
    return proof


def judge(group, q, text):
    body = text.rsplit("</think>", 1)[-1]
    if group.startswith("math"):
        marked = BASE.scoring.final_rational(body)
        correct = marked is not None and marked == Fraction(q["answer"].replace(",", ""))
        numeric = official.number(body)
        raw = correct or (numeric is not None and Decimal(numeric) == Decimal(q["answer"].replace(",", "")))
        return {"correct": bool(correct), "raw_correct": bool(raw),
                "explicit_answer": None if marked is None else str(marked)}
    if group == "code_completion":
        score = official.score(q, body)
        return {"correct": bool(score["correct"]), "verdict": score["verdict"]}
    code = BASE.FENCED.findall(body)
    verdict = check(code[-1].strip() if code else body.strip(), q["tests"])
    return {"correct": verdict == "pass", "verdict": verdict}


@torch.inference_mode()
def run(plan, role, device):
    spec = plan["sources"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    model = BASE.common.load_model(root, device)
    if sum(x.numel() for x in model.parameters()) != plan["parameters"]:
        raise ValueError("Parameter budget changed")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    for group, rows in READ(CASES).items():
        receipt = REPORT / f"{role}_{group}.json"
        raw = WORK / f"{role}_{group}.json"
        if receipt.exists():
            proof = READ(receipt)
            verify(LOCK, proof["protocol_sha256"])
            verify(raw, proof["raw_sha256"])
            continue
        cap = plan["limits"][group]
        width = ((max(len(q["input_ids"]) for q in rows) + 63) // 64) * 64
        context = ((width + cap + 127) // 128) * 128
        queue = [(row, row["input_ids"], cap) for row in rows]
        witness = BASE.common.WitnessTokenizer(tok)
        started = monotonic()
        with decoder_layer_rope(), ThreadPoolExecutor(8) as judges:
            dec = FixedShapeDecoder(model, batch=plan["batch"], context=context,
                                    physical_batch=plan["batch"], max_prompt=width)
            stop = official.early_stop if group == "code_completion" else lambda *_: False
            pending = []
            for row, output, count, finish in dec.generate(queue, plan["stops"], witness, stop):
                tokens = list(witness.ids)
                if len(tokens) != count or tok.decode(tokens, skip_special_tokens=False) != output:
                    raise ValueError("Native generated IDs changed")
                pending.append(({"id": row["id"], "tokens": tokens, "finish": finish},
                                judges.submit(judge, group, row, output)))
            outcomes = [rec | result.result() for rec, result in pending]
        del dec
        if sorted(r["id"] for r in outcomes) != sorted(q["id"] for q in rows):
            raise ValueError("Paired generation missed or duplicated an item")
        for row in outcomes:
            row["strict"] = row["correct"] and row["finish"] == "eos"
        linear.controls.panel.probe.safety.reserved.write_private(raw, {"rows": outcomes})
        write_json(receipt, {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw),
                             "role": role, "model": spec, "n": len(outcomes), "seconds": monotonic() - started})
        print(role, group, len(outcomes), sum(r["correct"] for r in outcomes),
              sum(r["strict"] for r in outcomes), flush=True)


def score(plan):
    order_ = {group: [r["id"] for r in rows] for group, rows in READ(CASES).items()}
    arrays, tables = {}, {}
    for group, ids in order_.items():
        values, tables[group] = {}, {}
        for role in ROLES:
            proof = READ(REPORT / f"{role}_{group}.json")
            verify(LOCK, proof["protocol_sha256"])
            verify(Path(proof["raw"]), proof["raw_sha256"])
            completed = READ(proof["raw"])["rows"]
            by_id = {r["id"]: r for r in completed}
            if len(completed) != len(ids) or by_id.keys() != set(ids):
                raise ValueError("Off-protocol matched outcomes")
            r = [by_id[k] for k in ids]
            fields = ("raw_correct", "correct", "strict") if group.startswith("math") else ("correct", "strict")
            tables[group][role] = {"n": len(r), "finish_eos": sum(q["finish"] == "eos" for q in r),
                                   "finish_length": sum(q["finish"] == "length" for q in r),
                                   **{field: sum(q[field] for q in r) for field in fields}}
            values[role] = np.array([q["strict"] if group.startswith("math") else q["correct"] for q in r], dtype=int)
        arrays[group] = values
    rng = np.random.default_rng(plan["seed"])
    point, boot, outcomes = {}, {}, {}
    for domain, groups in (("math", ("math_canonical", "math_reordered")), ("code", ("code_completion", "code_closed"))):
        paired = arrays[groups[0]]
        other = arrays[groups[1]]
        if order_[groups[0]] != order_[groups[1]]:
            raise ValueError("The two prompt styles are not paired by base question")
        n = len(order_[groups[0]])
        draw = rng.integers(0, n, (plan["draws"], n))
        average = {key: (paired[key] + other[key]) * 0.5 for key in ROLES}
        both = {key: paired[key] & other[key] for key in ROLES}
        point[domain] = {key: 100 * value.mean() for key, value in average.items()}
        boot[domain] = {key: 100 * value[draw].mean(axis=1) for key, value in average.items()}
        outcomes[domain] = {"pass_both": {r: int(v.sum()) for r, v in both.items()}, "n": n}
    point["macro"] = {r: (point["math"][r] + point["code"][r]) * 0.5 for r in ROLES}
    boot["macro"] = {r: (boot["math"][r] + boot["code"][r]) * 0.5 for r in ROLES}
    contrast = {}
    for group, p in point.items():
        b = boot[group]
        p["best_teacher"] = max(p[r] for r in ("code", "math31"))
        b["best_teacher"] = np.maximum(b["code"], b["math31"])
        contrast[group] = {ref: {"point_pp": p["coordinated"] - p[ref],
                                 "ci95_pp": np.quantile(b["coordinated"] - b[ref], [.025, .975]).tolist()}
                           for ref in ("half", "matched_shuffle", "best_teacher")}
    write_json(REPORT / "results.json", {"protocol_sha256": sha(LOCK), "count": tables,
                                        "paired_template_invariance": outcomes, "point_percent": point,
                                        "candidate_comparisons": contrast,
                                        "qualifies": all(c["ci95_pp"][0] > 0 for c in contrast["macro"].values())})
    print(point["macro"], contrast["macro"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("freeze", "score", *ROLES))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    for role in args.roles:
        if role == "freeze":
            print(sha(LOCK), flush=True)
        elif role == "score":
            score(plan)
        else:
            with (linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                run(plan, role, device)
