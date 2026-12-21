"""Test an actual teacher's pre-loop state representation before copying branch actions."""

import argparse
import ast
from pathlib import Path

import torch

from scripts import audit_olmo3_fallback_branch_coverage as coverage
from scripts import audit_olmo3_fallback_operation_bridge as operations
from scripts.ifeval_run import sha, write_json

study, prior, driver = operations.study, operations.prior, operations.driver
LOCK, OUT = [study.receipt(f"state_bootstrap_{suffix}") for suffix in ("source_protocol", "source_paired")]
OPERATION_SOURCE = study.receipt("operation_bridge_source_paired")
OPERATION_CAPTURE = study.receipt("operation_bridge_source_capture")
MAX_TOKENS, MAX_STATEMENTS = 48, 3


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    source = prior.pinned(OPERATION_SOURCE)
    if source["directional_gains"]:
        raise ValueError("This probe is registered for a failure at the later structural operation")
    files = (Path(__file__), Path(operations.__file__), Path(coverage.__file__), operations.DESIGN,
             OPERATION_SOURCE, OPERATION_CAPTURE)
    plan = {"pins": {str(p): sha(p) for p in files}, "max_statements": MAX_STATEMENTS, "max_tokens": MAX_TOKENS,
            "scope": "Use the same four source problems and original compact pupil. Start each natural Think teacher "
                     "from the exact common B1/B4 student function header. Compare the complete typed initializer block "
                     "before its first top-level loop, with the original and reciprocal instructions. A candidate requires "
                     "the authentic original-spec schema to differ from both native pupil and reciprocal teacher. Give "
                     "the authentic entire initializer block, or reciprocal initializer block, to the pupil before free "
                     "continuation. Equal scope, variable statement/token counts explicitly tracked, no blind choices."}
    write_json(LOCK, plan)
    return plan


def value_kind(value):
    if isinstance(value, ast.Constant):
        return "sentinel_" + type(value.value).__name__
    if isinstance(value, ast.UnaryOp) and isinstance(value.operand, ast.Constant):
        return "sentinel_" + type(value.operand.value).__name__
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
        return "call_" + value.func.id if value.func.id in ("dict", "list", "set", "tuple") else "call"
    return type(value).__name__.lower()


def scaffold(tok, words, prefix, case, plan):
    if words[:len(prefix)] != prefix:
        return None
    text = tok.decode(words, skip_special_tokens=False)
    frame = coverage.FENCE.search(text)
    if not frame:
        return None
    try:
        tree = ast.parse(frame[1])
    except SyntaxError:
        return None
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name==case["function"]), None)
    if function is None:
        return None
    stop = next((i for i,n in enumerate(function.body) if isinstance(n, (ast.For, ast.While))), None)
    if stop is None or stop > plan["max_statements"]:
        return None
    front = function.body[:stop]
    if any(not isinstance(n, (ast.Assign, ast.AnnAssign)) or n.value is None for n in front):
        return None
    if not front:
        return {"schema": [], "tokens": [], "text": ""}
    code_lines = frame[1].splitlines(keepends=True)
    # Include the end-of-line of the final initializer, never characters of the loop.
    last_line = front[-1].end_lineno
    boundary = frame.start(1)+sum(map(len, code_lines[:last_line]))
    for end in range(len(prefix), min(len(words),len(prefix)+plan["max_tokens"])+1):
        seen = tok.decode(words[:end], skip_special_tokens=False)
        if len(seen) >= boundary:
            if not text.startswith(seen) or seen[boundary:].strip():
                return None
            return {"schema": [value_kind(n.value) for n in front], "tokens": words[len(prefix):end],
                    "text": frame[1].splitlines()[front[0].lineno-1:last_line]}
    return None


@torch.inference_mode()
def run(gpu):
    plan = freeze()
    if OUT.exists():
        return prior.pinned(OUT)
    design = operations.freeze_design()
    old = study.saved("operation_bridge_source_capture")
    pairs = design["source"]
    own, inverse = ([v[key] for v in pairs] for key in ("own", "inverse"))
    official = prior.pinned(driver.source.LOCK)
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        teacher, ttok = driver.source.open_role(official, design["teacher"], device)
        headers = {}
        for i,(q,a,b) in enumerate(zip(own,old["base"]["4"],old["base"]["1"],strict=True)):
            x,y = [driver.body_anchor(ttok,q,driver.words(row)) for row in (a,b)]
            if x and x==y:
                headers[i] = x
        positive, reciprocal = [operations.decode(teacher,ttok,design,group,4,headers) for group in (own,inverse)]
        candidates, details = {}, {}
        for i,prefix in headers.items():
            before, after, alternate = [scaffold(ttok,driver.words(q),prefix,own[i],plan)
                                        for q in (old["base"]["4"][i],positive[i],reciprocal[i])]
            options = {"native":before,"teacher":after,"reciprocal":alternate}
            details[i] = {"prefix_size":len(prefix), "scaffolds":options}
            if before and after and alternate and after["schema"] != before["schema"] and after["schema"] != alternate["schema"]:
                candidates[i] = {"own_op":after,"inverse_op":alternate,"site":{"prefix":prefix}}
        print("state bootstrap",len(headers),"headers",list(candidates),"candidate initializers",flush=True)
        del teacher
        torch.cuda.empty_cache()
        arms = {"teacher":old["base"],"reciprocal":old["base"]}
        if candidates:
            student, native_tok = prior.model({"models":{"base":design["base"]}},"base",device)
            if any(ttok.decode(v,skip_special_tokens=False)!=native_tok.decode(v,skip_special_tokens=False) for v in headers.values()):
                raise ValueError("The conditional teacher initializer does not share the native program history")
            arms = operations.apply_operations(student,native_tok,design,own,old["base"],candidates)
        for i,value in details.items():
            initial, correct, control = ([gen[s][i]["strict"] for s in "41"] for gen in
                                         (old["base"],arms["teacher"],arms["reciprocal"]))
            pupil_changed = all(correct) and not any(initial) and not any(control)
            own_ok = positive[i]["strict"] and not operations.semantic_score(ttok,inverse[i],positive[i])
            inverse_ok = reciprocal[i]["strict"] and not operations.semantic_score(ttok,own[i],reciprocal[i])
            value.update(id=own[i]["id"],native=initial,positive=correct,negative=control,
                         teacher_own_semantic=own_ok,teacher_inverse_semantic=inverse_ok,
                         candidate=(i in candidates),strict_directional_gain=pupil_changed and own_ok and inverse_ok)
    data = {"header_count":len(headers),"candidates":len(candidates),"cases":details,
            "gains":sum(v["strict_directional_gain"] for v in details.values())}
    study.store("state_bootstrap_source_raw", {"teacher_own":positive,"teacher_inverse":reciprocal,"released":arms},(LOCK,))
    result = {"pins":{str(p):sha(p) for p in (LOCK,study.receipt("state_bootstrap_source_raw"))}, **data}
    write_json(OUT,result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    print(run(args.gpu),flush=True)
