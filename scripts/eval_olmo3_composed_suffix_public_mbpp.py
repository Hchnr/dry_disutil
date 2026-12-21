"""Same-device disjoint public MBPP test of three already exported readouts."""

import argparse
import ast
from collections import Counter
import fcntl
import gc
import hashlib
import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer
import torch

from scripts import eval_code_channel_mbpp as mbpp
from scripts import eval_olmo3_kl_budget_fresh_holdout as fixed
from scripts import olmo3_compose_execution_suffix as joint
from scripts.ifeval_run import sha, verify, write_json


panel, apps = joint.core.panel, fixed.apps
REPORT = joint.REPORT / "public_mbpp_closed_32"
WORK = joint.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
BASELINE, PARENT, CHILD = "gain_weighted_20480", joint.BASELINE, joint.ROLE
ROLES = (BASELINE, PARENT, CHILD)
PAIRS = ((CHILD, PARENT), (PARENT, BASELINE), (CHILD, BASELINE))
SIZE, CAP, BATCH, GPU = 32, 1536, 8, 7
SEED, DRAWS = 202612205832, 20_000
ITEM = re.compile(r"\bmbpp[-_/ ](?:original[-_/ ]|author[-_/ ]|train[-_/ ]|test[-_/ ]|val(?:idation)?[-_/ ]|dev(?:elopment)?[-_/ ]|reserve[-_/ ]|trace[-_/ ])*(\d{1,4})\b", re.I)


def order(q):
    return hashlib.sha256(f"public-closed-composed-v1/{SEED}/{q['task_id']}".encode()).digest()


def aliases(text):
    return {key for key in apps.aliases(text) if len(key) >= 6}


def exclude(cutoff, explicit):
    history_paths = set()
    # Deduplicate against this physical model lineage, including its earlier reads and development scopes.
    # Other project studies register almost the entire MBPP corpus in inventories; those are not these weights' data.
    for directory in (joint.REPORT, joint.original.REPORT,
                      Path("reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget")):
        for glob in ("protocol.json", "plan.json", "cohorts.json", "*_lock.json", "*_protocol.json", "*_plan.json"):
            history_paths.update(directory.rglob(glob))
    checked_files = [p for p in sorted(history_paths) if p.stat().st_mtime_ns <= cutoff and REPORT not in p.parents]
    blocked, known, survey = set(), set(), {}
    for p in checked_files:
        raw = p.read_text()
        blocked.update(map(int, ITEM.findall(raw)))
        for q in apps.query_strings(json.loads(raw)):
            known.update(aliases(q))
        survey[str(p)] = sha(p)
    for rows in explicit.values():
        for r in rows:
            blocked.update(map(int, ITEM.findall(r["id"])))
            known.update(aliases(r["question"]))
    shapes = {apps.shape(k) for k in known}
    grams = set().union(*(apps.grams(k) for k in known))
    return blocked, known, shapes, grams, survey


def author_case(item):
    text = item["text"].strip()
    if (item["test_setup_code"].strip() or len(item["test_list"]) < 3 or not text or
            apps.SECURITY.search(text) or fixed.reserved.OUT_OF_SCOPE.search(text)):
        return None, "scope_or_external_setup"
    tests = list(dict.fromkeys(item["test_list"] + item.get("challenge_test_list", [])))
    try:
        source = ast.parse(item["code"])
        checks = [ast.parse(q) for q in tests]
    except SyntaxError:
        return None, "invalid_reference_or_assertion"
    defined = {f.name: f for f in source.body if isinstance(f, ast.FunctionDef)}
    targets = {n.func.id for t in checks for n in ast.walk(t) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Name) and n.func.id in defined}
    if (len(targets) != 1 or not apps.supported(source) or
            any(not t.body or not apps.supported(t) or not all(isinstance(n, ast.Assert) for n in t.body)
                for t in checks)):
        return None, "public_reference_requires_unsupported_surface"
    name, = targets
    if any(not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name
                   for n in ast.walk(test)) for test in checks):
        return None, "assertion_does_not_check_the_function"
    signature = f"def {name}({ast.unparse(defined[name].args)}):"
    prompt = ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
              "the complete function and no discussion.\n\n" + text + "\n\nRequired function signature: `"
              + signature + "`\n\nWrite the complete implementation now.\n")
    row = {"id": f"mbpp-train-{item['task_id']}", "source_id": item["task_id"], "question": text,
           "function": name, "heading": signature, "tests": tests, "prompt": prompt,
           "tests_n": len(tests), "original_assertions": len(item["test_list"])}
    correct, status = panel.program_score(row, "```python\n" + item["code"] + "\n```")
    if not correct:
        return None, f"isolated_reference_{status}"
    return row, None


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        verify(CASES, plan["cases_sha256"])
        for p, h in plan["pins"].items():
            verify(Path(p), h)
        return plan
    verify(mbpp.CORPUS, mbpp.DATA_SHA256)
    src = {
        BASELINE: Path("reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget") / f"{BASELINE}.json",
        PARENT: joint.original.REPORT / f"{PARENT}.json", CHILD: joint.REPORT / f"{CHILD}.json",
    }
    specs = {r: panel.read(p) for r, p in src.items()}
    verify(joint.LOCK, specs[CHILD]["protocol_sha256"])
    verify(joint.original.LOCK, specs[PARENT]["protocol_sha256"])
    verify(src[BASELINE].with_name("protocol.json"), specs[BASELINE]["protocol_sha256"])
    verify(src[PARENT], specs[CHILD]["parent_manifest_sha256"])
    if ({m["parameters"] for m in specs.values()} != {6_933_386_752} or len(specs[CHILD]["changed_readout_rows"]) != 1):
        raise ValueError("Unexpected preregistered equal-parameter readouts")
    model_tokenizers = [Path(specs[r]["path"]) / "tokenizer.json" for r in ROLES]
    if len({sha(p) for p in model_tokenizers}) != 1:
        raise ValueError("The three physical arms must have byte-identical input/output codec")
    tok = Tokenizer.from_file(str(model_tokenizers[0]))
    prior = panel.read(fixed.LOCK)
    verify(fixed.CASES, prior["case_sha256"])
    old_joint = panel.read(joint.LOCK)
    variants = {
        "repair_development_16": old_joint["cases"], "fixed_code_36": panel.read(fixed.CASES)["code"],
        "initial_code_holdout_24": panel.read(fixed.held.framing.CASES)["code"],
        "previous_native_code_28": panel.read(fixed.held.previous.CASES)["code"],
        "other_previous_qk_code_28": panel.read(fixed.held.CASES)["code"],
        "older_shared_reserved_32": panel.read(fixed.reserved.PRIVATE)["code"],
    }
    previous_locks = (fixed.LOCK, fixed.held.framing.LOCK, fixed.held.previous.LOCK, fixed.held.LOCK, fixed.reserved.LOCK)
    previous_cases = (fixed.CASES, fixed.held.framing.CASES, fixed.held.previous.CASES, fixed.held.CASES, fixed.reserved.PRIVATE)
    for p, f, field in zip(previous_locks, previous_cases,
                           ("case_sha256", "private_case_sha256", "case_sha256", "case_sha256", "sealed_cases_sha256"),
                           strict=True):
        verify(f, panel.read(p)[field])
    if len(variants["repair_development_16"]) != 16 or len(variants["fixed_code_36"]) != 36:
        raise ValueError("The explicit prior evaluation exclusions changed")
    cutoff = src[CHILD].stat().st_mtime_ns
    blocked, seen, shapes, shingles, survey = exclude(cutoff, variants)
    train = [q for q in apps.jsonl(mbpp.CORPUS) if 601 <= q["task_id"] <= 974]
    if len(train) != 374 or len({q["task_id"] for q in train}) != 374:
        raise ValueError("MBPP author source training-range inventory changed")
    accepted, rejected = [], Counter()
    for item in sorted(train, key=order):
        a = aliases(item["text"])
        if (item["task_id"] in blocked or a & seen or any(apps.shape(k) in shapes or apps.grams(k) & shingles for k in a)):
            rejected["historical_id_or_text_overlap"] += 1
            continue
        row, reason = author_case(item)
        if row is None:
            rejected[reason] += 1
            continue
        ids = tok.encode(row["prompt"], add_special_tokens=False).ids
        if len(ids) > 192:
            rejected["prompt_budget"] += 1
            continue
        row["input_ids"] = ids
        accepted.append(row)
        seen.update(a)
        shapes.update(apps.shape(k) for k in a)
        for k in a:
            shingles.update(apps.grams(k))
        if len(accepted) == SIZE:
            break
    if len(accepted) != SIZE:
        raise ValueError(f"Could not freeze a full {SIZE}-case disjoint author panel: {len(accepted)} {rejected}")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if CASES.exists():
        raise FileExistsError("Unregistered fixture already exists")
    fixed.reserved.write_private(CASES, accepted)
    pins = (
        Path(__file__), Path(joint.__file__), Path(apps.__file__), Path("src/drydistill/olmo_rope.py"),
        Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
        mbpp.CORPUS, joint.LOCK, joint.original.LOCK, *src.values(), *model_tokenizers,
        *previous_cases, *previous_locks,
    )
    plan = {
        "pins": {str(p): sha(p) for p in pins}, "models": specs, "model_receipts": {r: str(p) for r, p in src.items()},
        "n": SIZE, "cases_sha256": sha(CASES), "ids": [q["id"] for q in accepted],
        "ordered_inputs_sha256": apps.serial_hash([q["input_ids"] for q in accepted]),
        "parameters": 6_933_386_752, "edits": {r: m.get("changed_readout_rows", []) for r, m in specs.items()},
        "batch": BATCH, "cap": CAP, "stops": old_joint["stops"], "device": f"cuda:{GPU}",
        "source_revision": mbpp.REVISION, "source_sha256": mbpp.DATA_SHA256, "public_author_id_range": [601, 974],
        "lineage_history_metadata_n": len(survey), "lineage_history_metadata_sha256": apps.serial_hash(survey),
        "lineage_history_metadata": survey,
        "excluded_named_sets": {m: {"n": len(r), "ids_sha256": apps.serial_hash([q["id"] for q in r])}
                                for m, r in variants.items()},
        "reference_assertions": sum(q["tests_n"] for q in accepted), "rejected_before_panelfull": dict(rejected),
        "inference": {"draws": DRAWS, "seed": SEED, "primary_pair": [CHILD, PARENT],
                      "pairs": [list(p) for p in PAIRS],
                      "scope": "Same physical CUDA7, native Transformers SDPA, BF16 with left padding and cached greedy. "
                               "Complete fenced function prompt, actual isolated execution and true EOS, explicit stop IDs per output. "
                               "Exact physical token/stop equality, matching normalized candidate AST and per-case differing counts. "
                               "Endpoints all fixed; cases ranked only by MBPP author task ID after reference and old stem screening. "
                               "This excludes explicit prior repair and evaluation sets and this fixed model lineage's metadata. "
                               "It does not claim novelty for unrelated project models or the public model's pretraining."},
    }
    write_json(LOCK, plan)
    return plan


def cases(plan):
    verify(CASES, plan["cases_sha256"])
    rows = panel.read(CASES)
    if [q["id"] for q in rows] != plan["ids"] or apps.serial_hash([q["input_ids"] for q in rows]) != plan["ordered_inputs_sha256"]:
        raise ValueError("Prompt cohort/order changed")
    return rows


@torch.inference_mode()
def run(plan):
    device = torch.device(plan["device"])
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    prompts = cases(plan)
    for role in ROLES:
        path = WORK / f"{role}.json"
        receipt = REPORT / f"{role}_completion.json"
        if receipt.exists():
            old = panel.read(receipt)
            verify(LOCK, old["protocol_sha256"])
            verify(path, old["raw_sha256"])
            continue
        spec = plan["models"][role]
        model = joint.oracle.parent.open_model(spec, device)
        tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        if model.dtype != torch.bfloat16 or model.config._attn_implementation != "sdpa":
            raise ValueError("Unexpected native generation precision or attention backend")
        if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
            raise ValueError("Checkpoint did not preserve the verified physical budget")
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in prompts):
            raise ValueError("Tokenizer changed the archived prompt IDs")
        native = model.generate
        finishes = []

        def trace(*args, **kw):
            words = native(*args, **kw)
            width = kw["input_ids"].shape[1]
            finishes.extend(next((i for i in suffix if i in plan["stops"]), None) for suffix in words[:,width:].tolist())
            print(role, "completed", len(finishes), flush=True)
            return words

        with patch.object(model, "generate", trace):
            rows, _, _ = joint.generate(model, tok, plan | {"cases": prompts})
        for row, stop in zip(rows, finishes, strict=True):
            if (stop is not None) != (row["finish"] == "eos") or (stop is None and len(row["tokens"]) != plan["cap"]):
                raise ValueError("Native stop behavior does not match the frozen cap/EOS")
            row["stop_token_id"] = stop
        fixed.reserved.write_private(path, {"protocol_sha256": sha(LOCK), "role": role, "rows": rows})
        result = {"protocol_sha256": sha(LOCK), "role": role, "raw_path": str(path), "raw_sha256": sha(path),
                  "strict": sum(q["strict"] for q in rows), "correct": sum(q["correct"] for q in rows),
                  "eos": sum(q["finish"] == "eos" for q in rows), "n": len(rows)}
        write_json(receipt, result)
        print("sealed", role, result, flush=True)
        del model, native
        gc.collect()
        torch.cuda.empty_cache()


def code_ast(tok, row):
    text = tok.decode(row["tokens"], skip_special_tokens=False).rsplit("</think>", 1)[-1].strip()
    fenced = panel.FENCED.findall(text)
    try:
        source = ast.parse(fenced[-1].strip() if fenced else text)
    except SyntaxError:
        return None
    return ast.dump(source, include_attributes=False)


def compare(plan):
    original = {}
    receipts = {}
    tok = Tokenizer.from_file(str(Path(plan["models"][BASELINE]["path"]) / "tokenizer.json"))
    sig = {}
    for r in ROLES:
        result = panel.read(REPORT / f"{r}_completion.json")
        verify(LOCK,result["protocol_sha256"])
        p = Path(result["raw_path"])
        verify(p,result["raw_sha256"])
        rows = panel.read(p)["rows"]
        if [q["id"] for q in rows] != plan["ids"]:
            raise ValueError("Native results do not cover the same ordered external cases")
        original[r],receipts[r] = rows,result
        sig[r] = [code_ast(tok,q) for q in rows]
    draws = np.random.default_rng(SEED).integers(0,SIZE,(DRAWS,SIZE))
    comparisons = {}
    for a,b in PAIRS:
        x,y = original[a],original[b]
        exact = [(u["tokens"],u["finish"],u["stop_token_id"])==(v["tokens"],v["finish"],v["stop_token_id"])
                 for u,v in zip(x,y,strict=True)]
        if any(s and u["strict"] != v["strict"] for s,u,v in zip(exact,x,y,strict=True)):
            raise ValueError("Same output and exact stop generated inconsistent executable verdicts")
        diffs = {field:np.array([int(u[field])-int(v[field]) for u,v in zip(x,y,strict=True)])
                 for field in ("strict","correct")}
        diffs["eos"] = np.array([int(u["finish"]=="eos")-int(v["finish"]=="eos") for u,v in zip(x,y,strict=True)])
        token_forks = []
        allowed_changes = set(plan["edits"][a]) | set(plan["edits"][b])
        for q,s,u,v in zip(plan["ids"],exact,x,y,strict=True):
            if s:
                continue
            uids = u["tokens"] + ([u["stop_token_id"]] if u["stop_token_id"] is not None else [])
            vids = v["tokens"] + ([v["stop_token_id"]] if v["stop_token_id"] is not None else [])
            i = next((k for k,(f,g) in enumerate(zip(uids, vids)) if f != g), min(len(uids),len(vids)))
            t = uids[i] if i<len(uids) else None
            j = vids[i] if i<len(vids) else None
            token_forks.append({"id":q,"first_changed_generated_index":i,"candidate_id":t,"other_id":j,
                                "touches_edited_readout_id": t in allowed_changes or j in allowed_changes})
        comparisons[f"{a}_minus_{b}"] = {
            "metrics": {field: {"delta_pp":float(d.mean()*100),
                                "paired_95ci_pp":(100*np.quantile(d[draws].mean(1),[.025,.975])).tolist(),
                                "wins":[q for q,k in zip(plan["ids"],d,strict=True) if k==1],
                                "losses":[q for q,k in zip(plan["ids"],d,strict=True) if k==-1]}
                        for field,d in diffs.items()},
            "tokens_and_terminal_exact":sum(exact),
            "identical_parseable_program_ast":sum(u is not None and u==v for u,v in zip(sig[a],sig[b],strict=True)),
            "changed":token_forks,
        }
    out = REPORT / "paired.json"
    write_json(out, {"protocol_sha256":sha(LOCK), "receipts":receipts, "comparisons":comparisons})
    print(out, sha(out), {r:{k:q[k] for k in ("strict","correct","eos")} for r,q in receipts.items()}, flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("freeze","run","compare"))
    args=p.parse_args()
    plan=freeze()
    print("frozen",sha(LOCK),plan["n"],flush=True)
    if args.operation=="run":
        with (panel.WORK.parent/f"cuda{GPU}.lease").open("r+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(plan)
    elif args.operation=="compare":
        compare(plan)
