"""Recheck the fixed opposite-rank model on GSM-Symbolic P1 and HumanEval+."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_channel_dose_reallocation as candidate
from scripts import eval_olmo31_fixed_scalar_external as baseline
from scripts import eval_olmo31_tail5098_public_humaneval as public
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

REPORT = candidate.REPORT / "independent_recheck"
WORK = candidate.WORK / "independent_recheck"
LOCK = REPORT / "protocol.json"
ROLE = candidate.REVERSE
FIXED = baseline.ROLE
TEACHERS = candidate.TEACHERS
ROLES = (ROLE, FIXED, *TEACHERS)
FORMAL = candidate.fixed.formal
RAW = baseline.prior
READ = candidate.READ


def code_cases(common):
    tokenizer, identity, rows = FORMAL.prompt_batches(common["settings"], common["expected_ids"])
    if identity != common["prompt_sha256"]:
        raise ValueError("The original complete HumanEval prompt stream changed")
    return tokenizer, {row["id"]: (row, ids, budget, text) for row, ids, budget, text in rows
                       if row["task"] == "humaneval"}


def freeze():
    if LOCK.exists():
        proof = READ(LOCK)
        baseline.verify_sources(proof)
        return proof
    if WORK.exists() and any(WORK.glob("*.json")):
        raise ValueError("Evaluation data exist before this lock")
    old = baseline.freeze()
    formal_lock = candidate.fixed.FORMAL
    formal = READ(formal_lock)
    _, code = code_cases(formal)
    math = old["common"] + old["additional"]
    old_registry = READ(candidate.REGISTRY)
    opposite = candidate.REPORT / f"{ROLE}.json"
    receipt = READ(opposite)
    verify(candidate.DESIGN, receipt["design_sha256"])
    verify(candidate.REGISTRY, READ(candidate.REPORT / "comparison.json")["evaluation_sha256"])
    spec = old_registry["models"][ROLE]
    if (spec["path"] != receipt["path"] or spec["receipt"] != str(opposite)
            or spec["shards"] != {"model.safetensors": receipt["weights_sha256"]}
            or receipt["parameters"] != old["parameters"] or receipt["parameters"] != formal["parameters"]):
        raise ValueError("The exact enrolled opposite-rank artifact changed")
    models = {ROLE: {"path": spec["path"], "weights": spec["shards"]},
              FIXED: old["math_models"][FIXED],
              **{r: RAW.freeze()["math_models"][r] for r in TEACHERS}}
    if len(math) != 96 or len({x["row"]["group"] for x in math}) != 48:
        raise ValueError("The P1 96-case template set changed")
    judged = [i for i in old["plus_ids"] if i not in public.EXCLUDED]
    prompts = [i for i in code if i not in public.EXCLUDED]
    if len(prompts) != 164 - len(public.EXCLUDED) or not set(judged) <= set(prompts):
        raise ValueError("The approved exact code scope changed")
    if len(judged) < 150:
        raise ValueError("The augmented verdict cohort was truncated")
    math_text = {RAW.external.normalized(item["row"]["question"]) for item in math}
    external = READ(candidate.external.LOCK)["dataset"]
    previous_text = {RAW.external.normalized(row["prompt"])
                     for rows in external.values() for row in rows}
    math_prompts = {RAW.external.normalized(generation.prompt(case["row"], old["settings"])[0])
                    for case in math}
    human_prompts = {RAW.external.normalized(code[i][3]) for i in prompts}
    if previous_text & (math_text | math_prompts | human_prompts):
        raise ValueError("Cross-domain development and recheck prompts overlap")
    inputs = [Path(__file__), Path(baseline.__file__), baseline.LOCK, formal_lock, opposite,
              candidate.DESIGN, candidate.REGISTRY, candidate.external.LOCK,
              baseline.REPORT / "math_scores.json", baseline.REPORT / "code_scores.json",
              RAW.external.prior.PLUS, RAW.external.P1, Path(FORMAL.__file__), Path(RAW.__file__),
              Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
              Path("src/drydistill/generation.py"), Path("src/drydistill/code_test.py"),
              Path("src/drydistill/_isolated_python.py")]
    math_refs = {r: old["math_reference"][r] for r in TEACHERS}
    fixed_math = baseline.RAW / f"{FIXED}.json"
    verify(fixed_math, READ(baseline.REPORT / "math_scores.json")["raw_candidate_sha256"])
    math_refs[FIXED] = {"path": str(fixed_math), "sha256": sha(fixed_math)}
    for details in math_refs.values():
        inputs.append(Path(details["path"]))
        if "retained" in details:
            inputs.append(Path(details["retained"]["path"]))
    code_refs = {r: formal["archive"][r] for r in TEACHERS}
    path = Path(old["code_formal_raw"])
    code_refs[FIXED] = {"path": str(path), "sha256": sha(path)}
    for origin in code_refs.values():
        verify(Path(origin["path"]), origin["sha256"])
        inputs.append(Path(origin["path"]))
    for r, model in models.items():
        root = Path(model["path"])
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        if any(tokenizer.encode(code[i][3], add_special_tokens=False).ids != code[i][1] for i in prompts):
            raise ValueError(f"{r} changes formal code input tokens")
        if any(tokenizer.encode(generation.prompt(case["row"], old["settings"])[0],
                                add_special_tokens=False).ids != case["ids"] for case in math):
            raise ValueError(f"{r} changes native P1 input tokens")
        inputs.extend((root / "config.json", root / "tokenizer.json"))
    for ref in (*math_refs.values(), *(r["retained"] for r in math_refs.values() if "retained" in r)):
        verify(Path(ref["path"]), ref["sha256"])
    proof = {**{k: old[k] for k in ("parameters", "settings", "common", "additional", "bootstrap", "batch",
                                   "short_context", "long_context", "short_budget", "long_budget")},
             "sources": {str(f): sha(f) for f in sorted(set(inputs))},
             "roles": list(ROLES), "math_models": models, "math_reference": math_refs,
             "code_reference": code_refs, "code_formal_protocol": str(formal_lock),
             "code_prompt_ids": prompts, "plus_ids": judged,
             "excluded_code_ids": list(public.EXCLUDED),
             "scope": "Fixed opposing BF16 late-channel dose; no weights, prompts or caps adapted to this panel. "
                      "The 96 P1 cases differ from the prior MATH/APPS panel, with a shared GSM template ancestry "
                      "within each cluster. Code reuses original prompts and expanded HumanEval+ assertions; the "
                      "three excluded reversible-transform tasks are out of scope. Run opposite and fixed code "
                      "on the code-only B24 schedule. If the common safe fixed outputs differ from formal archives, "
                      "repeat both teachers on this schedule before claiming an exact score comparison."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, proof)
    print("Locked independent recheck", sha(LOCK), "P1", len(math), "code+", len(judged), flush=True)
    return proof


def math(gpu):
    lock = freeze()
    with candidate.lease(gpu) as device:
        torch.cuda.set_device(device)
        torch.set_num_threads(4)
        with patch.multiple(RAW, freeze=lambda: lock, REPORT=REPORT, RAW=WORK, LOCK=LOCK, NEW_ROLES=(ROLE,)):
            RAW.math(ROLE, device)


@torch.inference_mode()
def code(role, gpu):
    lock = freeze()
    output = WORK / f"{role}_code.json"
    if output.exists():
        verify(LOCK, READ(output)["protocol_sha256"])
        return
    spec = lock["math_models"][role]
    root = Path(spec["path"])
    for name, checksum in spec["weights"].items():
        verify(root / name, checksum)
    old = READ(Path(lock["code_formal_protocol"]))
    cfg = old["settings"]["config"]
    tok, cases = code_cases(old)
    items = [(r, ids, budget) for r, ids, budget, _ in cases.values() if r["id"] in lock["code_prompt_ids"]]
    with candidate.lease(gpu) as device:
        torch.cuda.set_device(device)
        torch.set_num_threads(4)
        torch.manual_seed(cfg["seed"])
        model = RAW.load_checkpoint(root, device)
        if (sum(p.numel() for p in model.parameters()) != lock["parameters"]
                or {p.dtype for p in model.parameters()} != {torch.bfloat16}):
            raise ValueError("Unexpected BF16 model geometry")
        witness = FORMAL.transfer.budget.energy.engine.WitnessTokenizer(tok)
        started = monotonic()
        with FORMAL.decoder_layer_rope(), ThreadPoolExecutor(max_workers=4) as pool:
            decoder = FORMAL.Decoder(model, batch=old["settings"]["batch"], context=cfg["cache_length"])
            check = decoder.verify(items[0][1][:40])
            if not all(check["top1"]):
                raise ValueError("Native code prefill or incremental decode failed exact action preflight")
            futures = []
            for row, text, count, finish in decoder.generate(items, cfg["stops"], witness, generation.early_stop):
                ids = list(witness.ids)
                if len(ids) != count or tok.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError("Code output text does not match exact generated token IDs")
                futures.append(({"id": row["id"], "generated": ids, "text": text, "finish": finish},
                                pool.submit(generation.score, row, text)))
                if len(futures) % 40 == 0:
                    print(role, "HumanEval", len(futures), round(monotonic() - started, 1), flush=True)
            rows = [row | verdict.result() for row, verdict in futures]
    if {r["id"] for r in rows} != set(lock["code_prompt_ids"]) or len(rows) != len(items):
        raise ValueError("Code run missed safe registered prompts")
    write_json(output, {"protocol_sha256": sha(LOCK), "weights_digest": RAW.external.digest(spec["weights"]),
                        "verification": check, "seconds": monotonic() - started, "rows": rows})
    print("Sealed code", role, len(rows), sha(output), flush=True)


def checked_code(lock, role):
    file = WORK / f"{role}_code.json"
    record = READ(file)
    verify(LOCK, record["protocol_sha256"])
    if record["weights_digest"] != RAW.external.digest(lock["math_models"][role]["weights"]):
        raise ValueError(f"Code checkpoint differs for {role}")
    return {row["id"]: row for row in record["rows"]}


def archived_code(lock, role):
    ref = lock["code_reference"][role]
    file = Path(ref["path"])
    verify(file, ref["sha256"])
    raw = [json.loads(line) for line in file.read_text().splitlines()] if file.suffix == ".jsonl" else READ(file)["rows"]
    return {r["id"]: r for r in raw if r["task"] == "humaneval"}


def schedule_audit(lock):
    fresh = checked_code(lock, FIXED)
    original = archived_code(lock, FIXED)
    compared = lock["code_prompt_ids"]
    lex = [i for i in compared if fresh[i]["text"] != original[i]["text"]]
    stop = [i for i in compared if fresh[i]["finish"] != original[i]["finish"]]
    token = [i for i in compared if "generated" in original[i]
             and fresh[i]["generated"] != original[i]["generated"]]
    result = {"protocol_sha256": sha(LOCK), "n": len(compared), "text_mismatch_ids": lex,
              "finish_mismatch_ids": stop, "token_mismatch_ids": token,
              "fresh_reference_sha256": sha(WORK / f"{FIXED}_code.json"),
              "archived_reference_sha256": lock["code_reference"][FIXED]["sha256"]}
    write_json(REPORT / "code_schedule_audit.json", result)
    return result


def paired_summaries(point, draws):
    one = {r: paired(point[0] - point[i], draws[0] - draws[i]) for i, r in enumerate(ROLES[1:], 1)}
    one["best_complete_teacher"] = paired(point[0] - point[2:].max(), draws[0] - draws[2:].max(0))
    return one


def metrics(matrix, task, lock):
    reps, seed = lock["bootstrap"]
    values, draws = bootstrap({task: matrix}, reps, seed + (1 if task == "code" else 0))
    return values[task], draws[task]


def compare():
    lock = freeze()
    audit = schedule_audit(lock)
    drifted = any(audit[k] for k in ("text_mismatch_ids", "finish_mismatch_ids", "token_mismatch_ids"))
    require_fresh = drifted or all((WORK / f"{r}_code.json").exists() for r in TEACHERS)
    rows_code = {ROLE: checked_code(lock, ROLE), FIXED: checked_code(lock, FIXED)}
    for r in TEACHERS:
        rows_code[r] = checked_code(lock, r) if require_fresh else archived_code(lock, r)
    rows_math = {ROLE: READ(WORK / f"{ROLE}.json")["rows"]}
    verify(LOCK, READ(WORK / f"{ROLE}.json")["protocol_sha256"])
    for r in ROLES[1:]:
        m = lock["math_reference"][r]
        seq = READ(Path(m["path"]))["rows"]
        rows_math[r] = READ(Path(m["retained"]["path"]))["rows"] + seq if "retained" in m else seq
    new_math = READ(WORK / f"{ROLE}.json")
    if new_math["weights_digest"] != RAW.external.digest(lock["math_models"][ROLE]["weights"]):
        raise ValueError("Wrong candidate math weights")
    raw, original = RAW.external.prior.code_items()
    ids = lock["plus_ids"]
    results = {}

    def test(item):
        r, i = item
        row = rows_code[r][i]
        return (generation.score(original[i] | {"tests": [RAW.external.prior.augmented_test(raw[i])]},
                                 row["text"])["verdict"] if row["correct"] else "base_failed")

    tasks = [(r, i) for r in ROLES for i in ids]
    with ThreadPoolExecutor(max_workers=8) as pool:
        verdicts = dict(zip(tasks, pool.map(test, tasks), strict=True))
    y = np.array([[verdicts[r, i] == "pass" for i in ids] for r in ROLES], dtype=bool)
    cpoint, cdraws = metrics(y, "code", lock)
    results["code"] = {"counts": dict(zip(ROLES, y.sum(1).tolist(), strict=True)),
                       "paired": paired_summaries(cpoint, cdraws),
                       "verdicts": {r: {i: verdicts[r, i] for i in ids} for r in ROLES}}
    math_items = lock["common"] + lock["additional"]
    math_ids = [x["row"]["id"] for x in math_items]
    if any([x["id"] for x in seq] != math_ids for seq in rows_math.values()):
        raise ValueError("Paired GSM-Symbolic case order changed")
    results["math"] = {}
    for label, left, right in (("original_64", 0, 64), ("additional_32", 64, 96), ("pooled_96", 0, 96)):
        groups = [x["row"]["group"] for x in math_items[left:right]]
        if len(set(groups)) * 2 != len(groups) or groups[::2] != groups[1::2]:
            raise ValueError("Paired template cluster is misordered")
        results["math"][label] = {}
        for mode, measure in (("numeric", lambda x: x["raw"]),
                              ("numeric_eos", lambda x: x["raw"] and x["finish"] == "eos"),
                              ("explicit_eos", lambda x: x["strict"])):
            scores = np.array([[measure(x) for x in rows_math[r][left:right]] for r in ROLES], dtype=bool)
            point, draws = metrics(scores.reshape(len(ROLES), -1, 2).mean(2), "math", lock)
            results["math"][label][mode] = {"counts": dict(zip(ROLES, scores.sum(1).tolist(), strict=True)),
                                             "paired": paired_summaries(point, draws)}
            if label == "pooled_96" and mode in ("numeric_eos", "explicit_eos"):
                results[f"equal_mean_{mode}"] = paired_summaries((point + cpoint) / 2, (draws + cdraws) / 2)
    a = {"protocol_sha256": sha(LOCK), "math_sha256": sha(WORK / f"{ROLE}.json"), "schedule_audit": audit,
         "teacher_code_fresh": require_fresh, "results": results}
    write_json(REPORT / "comparison.json", a)
    print("Independent recheck", results["math"]["pooled_96"], results["code"]["counts"],
          results["equal_mean_numeric_eos"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "math", "code", "audit", "compare"))
    parser.add_argument("--role", choices=ROLES, default=ROLE)
    parser.add_argument("--gpu", type=int, choices=(2, 3))
    args = parser.parse_args()
    if args.stage in ("math", "code") and args.gpu is None:
        parser.error("Generation requires an assigned GPU")
    if args.stage == "math":
        math(args.gpu)
    elif args.stage == "code":
        code(args.role, args.gpu)
    elif args.stage == "audit":
        print(schedule_audit(freeze()), flush=True)
    elif args.stage == "compare":
        compare()
    else:
        freeze()
