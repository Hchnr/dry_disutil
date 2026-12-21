"""Confirm the fixed donor topology on symbolic variants and extended code assertions."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.code_test import check
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_donor_topology_factorial as study
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

REPORT = study.REPORT / "robustness"
LOCK = REPORT / "protocol.json"
WORK = study.WORK / "robustness"
DATA = study.ART.parent / "olmo31_donor_independent"
SYMBOLIC = DATA / "gsm-symbolic-main.jsonl"
PLUS = DATA / "HumanEvalPlus-OriginFmt.jsonl.gz"
SYMBOLIC_SOURCE = ("https://huggingface.co/datasets/apple/GSM-Symbolic/resolve/"
                   "93b5b3758d9d9841ffe81d6cd2ae2b030685b078/main/test.jsonl")
PLUS_SOURCE = ("https://github.com/evalplus/humanevalplus_release/releases/download/"
               "v0.1.10/HumanEvalPlus-OriginFmt.jsonl.gz")
SYMBOLIC_SHA = "945055837b232bd9b56827b1e3a5aa019075f29e8ba4669d9a9df8b4439a291f"
PLUS_SHA = "daa7661c8189924068069b0872a440b491edb60f8bdf431d5957adc88d18bae5"
SEED = 2026121904
ARRAY_ORACLE = '''
import math as _math

class _EvalPlusArrayOracle:
    ndarray = type("ndarray", (), {})
    float32 = float64 = float

    @staticmethod
    def allclose(out, expected, rtol, atol):
        seq = (list, tuple)
        if isinstance(out, seq) and isinstance(expected, seq):
            if len(out) == 1:
                out = out * len(expected)
            elif len(expected) == 1:
                expected = expected * len(out)
            return len(out) == len(expected) and all(
                _EvalPlusArrayOracle.allclose(x, y, rtol, atol) for x, y in zip(out, expected)
            )
        if isinstance(out, seq):
            return all(_EvalPlusArrayOracle.allclose(x, expected, rtol, atol) for x in out)
        if isinstance(expected, seq):
            return all(_EvalPlusArrayOracle.allclose(out, y, rtol, atol) for y in expected)
        return out == expected or (_math.isfinite(out) and _math.isfinite(expected)
                                   and abs(out - expected) <= atol + rtol * abs(expected))

np = _EvalPlusArrayOracle()
'''


def models():
    return {"code31": Path("data/models/olmo-code31"), "math": Path("data/models/olmo-math31"),
            "parent": Path(study.freeze()["parent"])} | study.MODELS


def math_items():
    grouped = {}
    official = {r["question"].strip() for r in generation.load_rows("gsm8k")}
    for line in SYMBOLIC.read_text().splitlines():
        raw = json.loads(line)
        question = raw["question"].strip()
        if question in official:
            continue
        group, inst = raw["original_id"], raw["instance"]
        row = {"id": f"symbolic-{group}-{inst}", "task": "gsm8k", "question": question, "group": group,
               "answer": raw["answer"].rsplit("####", 1)[-1].strip()}
        key = hashlib.sha256(f"{SEED}/symbolic/{group}/{inst}".encode()).digest()
        grouped.setdefault(group, []).append((key, row))
    if len(grouped) != 100 or any(len(v) < 2 for v in grouped.values()):
        raise ValueError("Incomplete symbolic template coverage")
    return [row for group in sorted(grouped) for _, row in sorted(grouped[group])[:2]]


def code_items():
    with gzip.open(PLUS, "rt") as f:
        raw = {r["task_id"]: r for r in map(json.loads, f)}
    orig = {r["id"]: r for r in generation.load_rows("humaneval")}
    if len(raw) != 164 or raw.keys() != orig.keys():
        raise ValueError("Release task IDs differ from the original benchmark")
    return raw, orig


def freeze():
    if LOCK.is_file():
        plan = read_json(LOCK)
        for file, digest in plan["sources"].items():
            verify(Path(file), digest)
        return plan
    verify(SYMBOLIC, SYMBOLIC_SHA)
    verify(PLUS, PLUS_SHA)
    formal = study.freeze()
    tok, _, _ = study.ORIGINAL.prompt_batches(formal["settings"], formal["expected_ids"])
    items = math_items()
    source, orig = code_items()
    prompts = [tok.encode(generation.prompt(row, formal["settings"]["config"])[0], add_special_tokens=False).ids
               for row in items]
    prompt_sha = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    code_eligible = sorted(i for i, r in source.items() if r["prompt"] == orig[i]["question"]
                           and r["entry_point"] == orig[i]["entry"])
    paths = models()
    files = (Path(__file__), study.LOCK, SYMBOLIC, PLUS, Path("data/diagnostics/humaneval.jsonl"),
             Path("data/diagnostics/gsm8k.jsonl"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path(generation.__file__),
             *(p / "tokenizer.json" for p in paths.values()), *(study.receipt(role) for role in study.FACTORS),
             paths["code31"] / "source.json", paths["math"] / "source.json")
    plan = {"sources": {str(file): sha(file) for file in files},
            "datasets": {str(SYMBOLIC): SYMBOLIC_SOURCE, str(PLUS): PLUS_SOURCE},
            "math_ids": [row["id"] for row in items], "math_prompt_sha256": prompt_sha, "code_exact_prompt_ids": code_eligible,
            "excluded_edited_code_prompts": sorted(set(source) - set(code_eligible)), "seed": SEED,
            "settings": formal["settings"], "bootstrap": formal["bootstrap"],
            "locked_roles": list(paths), "scope": "Two hash-selected main GSM-Symbolic variants per original template, "
                     "cluster-paired by template. No exact original GSM8K question. Raw and completed are separate. "
                     "Code uses HumanEval+ v0.1.10 original-format assertions on already generated original HumanEval "
                     "text. Require a matching original prompt, matching entry point and a passing official reference in "
                     "the existing isolated runner. Only run augmented assertions on original passes; replace NumPy "
                     "oracle calls with a Python sequence/number comparator so no sandbox capability changes. "
                     "This is a stricter rejudge of the original coding outputs, not a new code prompt dataset. "
                     "No data or results used to construct weights or choose factor strength."}
    return study.native.original.budget.energy.previous.seal(LOCK, plan)


def verification(role, directory):
    if role in study.FACTORS:
        old = read_json(study.receipt(role))
        verify(directory / "model.safetensors", old["weights_sha256"])
        verify(directory / "config.json", old["config_sha256"])
        return old["weights_sha256"]
    if role == "parent":
        checksum = study.freeze()["parent_weights"]
        verify(directory / "model.safetensors", checksum)
        return checksum
    manifest = directory / "source.json"
    for entry in read_json(manifest)["entries"]:
        if entry["path"].endswith(".safetensors"):
            verify(directory / entry["path"], entry["lfs"]["oid"])
    return sha(manifest)


@torch.inference_mode()
def run_math(role, device):
    plan = freeze()
    output = WORK / f"{role}-symbolic.json"
    if output.is_file():
        verify(LOCK, read_json(output)["protocol_sha256"])
        return
    directory = models()[role]
    checkpoint = verification(role, directory)
    cfg = plan["settings"]["config"]
    shared = Tokenizer.from_file(cfg["tokenizer"])
    local = Tokenizer.from_file(str(directory / "tokenizer.json"))
    cases = []
    for row in math_items():
        prompt, limit = generation.prompt(row, cfg)
        ids = shared.encode(prompt, add_special_tokens=False).ids
        if ids != local.encode(prompt, add_special_tokens=False).ids:
            raise ValueError(f"Token IDs changed for {role}/{row['id']}")
        cases.append((row, ids, limit))
    if hashlib.sha256(json.dumps([ids for _, ids, _ in cases]).encode()).hexdigest() != plan["math_prompt_sha256"]:
        raise ValueError("Symbolic prompt IDs changed")
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"])
    net = load_checkpoint(directory, device)
    if sum(p.numel() for p in net.parameters()) != study.PARAMETERS:
        raise ValueError("Unexpected stock robustness model budget")
    witness = study.ORIGINAL.transfer.budget.energy.engine.WitnessTokenizer(shared)
    cases.sort(key=lambda x: len(x[1]))
    start = monotonic()
    rows = []
    with decoder_layer_rope():
        decoder = Decoder(net, batch=plan["settings"]["batch"], context=cfg["cache_length"])
        preflight = decoder.verify(cases[0][1][:40])
        if not all(preflight["top1"]):
            raise ValueError("Symbolic preflight failed")
        for row, text, n, finish in decoder.generate(cases, cfg["stops"], witness, generation.early_stop):
            if len(witness.ids) != n:
                raise ValueError("Symbolic decoding did not record all emitted IDs")
            verdict = generation.score(row, text)
            rows.append({"id": row["id"], "group": row["group"], "finish": finish, "tokens": n} | verdict)
    if sorted(row["id"] for row in rows) != sorted(plan["math_ids"]):
        raise ValueError("Symbolic result coverage changed")
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(output, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": checkpoint, "rows": rows,
                        "preflight": preflight, "elapsed_seconds": monotonic() - start})
    print(role, "GSM-Symbolic", len(rows), sha(output), flush=True)


def augmented_test(row):
    return row["test"].replace("import numpy as np\n", ARRAY_ORACLE + "\n") + f"\ncheck({row['entry_point']})"


def canonical_one(row):
    return check(row["prompt"] + row["canonical_solution"], [augmented_test(row)])


def canonical():
    plan = freeze()
    raw, _ = code_items()
    ids = plan["code_exact_prompt_ids"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        pairs = list(pool.map(lambda i: canonical_one(raw[i]), ids))
    result = dict(zip(ids, pairs, strict=True))
    write_json(REPORT / "canonical_code_audit.json", {"protocol_sha256": sha(LOCK), "verdicts": result,
                                                       "verified": sum(v == "pass" for v in pairs)})
    print("official canonical code validated", sum(v == "pass" for v in pairs), len(ids), flush=True)


def code_report():
    plan = freeze()
    audit = read_json(REPORT / "canonical_code_audit.json")
    verify(LOCK, audit["protocol_sha256"])
    idx, sources = study.label_rows(study.freeze())
    raw, orig = code_items()
    ids = [i for i in plan["code_exact_prompt_ids"] if audit["verdicts"][i] == "pass"]

    def decide(item):
        role, i = item
        generated = idx[role]["humaneval", i]
        if not generated["correct"]:
            return "base_failed"
        row = orig[i] | {"tests": [augmented_test(raw[i])]}
        return generation.score(row, generated["text"])["verdict"]

    names = plan["locked_roles"]
    tasks = [(role, i) for role in names for i in ids]
    with ThreadPoolExecutor(max_workers=6) as pool:
        verdicts = dict(zip(tasks, pool.map(decide, tasks), strict=True))
    results = {role: {i: verdicts[role, i] for i in ids} for role in names}
    counts = {role: sum(v == "pass" for v in r.values()) for role, r in results.items()}
    x = np.array([[r[i] == "pass" for i in ids] for r in results.values()], dtype=float)
    p, draws = bootstrap({"code": x}, *plan["bootstrap"])
    v, d = p["code"], draws["code"]
    ci = {role: {ref: paired(v[j] - v[names.index(ref)], d[j] - d[names.index(ref)]) for ref in ("code31", "math", "parent")}
          for j, role in enumerate(names) if role in study.FACTORS}
    write_json(REPORT / "code_scores.json", {"protocol_sha256": sha(LOCK), "formal_raw_sources": sources,
            "canonical_sha256": sha(REPORT / "canonical_code_audit.json"), "counts": counts, "comparisons": ci,
            "denominator": len(ids), "verdicts": results})
    print("HumanEval augmented", counts, "/", len(ids), flush=True)


def math_report():
    plan = freeze()
    names = plan["locked_roles"]
    rows, files = {}, {}
    for role in names:
        path = WORK / f"{role}-symbolic.json"
        record = read_json(path)
        verify(LOCK, record["protocol_sha256"])
        if sorted(r["id"] for r in record["rows"]) != sorted(plan["math_ids"]):
            raise ValueError("Different symbolic variant coverage")
        rows[role] = {r["id"]: r for r in record["rows"]}
        files[role] = sha(path)
    data = {}
    for metric in ("raw", "completed", "completed_explicit"):
        by_variant = [[r[i]["correct"] and (metric == "raw" or r[i]["finish"] != "length") and
                       (metric != "completed_explicit" or r[i]["has_marker"]) for i in plan["math_ids"]]
                      for r in rows.values()]
        cluster = np.array(by_variant, dtype=float).reshape(len(names), 100, 2).mean(2)
        p, d = bootstrap({"math": cluster}, *plan["bootstrap"])
        values, draws = p["math"], d["math"]
        data[metric] = {"counts": dict(zip(names, np.sum(by_variant, axis=1).tolist(), strict=True)),
                        "source_best": {role: paired(values[j]-values[:2].max(), draws[j]-draws[:2].max(axis=0))
                                        for j, role in enumerate(names) if role not in ("code31", "math")}}
    write_json(REPORT / "math_scores.json", {"protocol_sha256": sha(LOCK), "raw_sha256": files, "scores": data})
    print({m: v["counts"] for m, v in data.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "math", "canonical", "score-math", "score-code"))
    parser.add_argument("--role", choices=("code31", "math", "parent", *study.FACTORS))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "canonical":
        canonical()
    elif args.action == "score-math":
        math_report()
    elif args.action == "score-code":
        code_report()
    elif args.role:
        run_math(args.role, args.device)
    else:
        parser.error("select a validation checkpoint")
