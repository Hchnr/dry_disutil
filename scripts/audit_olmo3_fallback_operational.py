"""Mechanically isolate fallback-memory edits in naturally emitted source code."""

import argparse
import ast
from pathlib import Path
import re

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_fallback_memory_forks as teacher
from scripts import audit_olmo3_state_control_forks as causal
from scripts.ifeval_run import sha, write_json


study, prior, driver = teacher.study, teacher.prior, teacher.driver
LOCK, OUT = study.receipt("operational_protocol"), study.receipt("operational_source")
FENCED = re.compile(r"(?s)```python\s*\n(.*?)\n```")
LABELS = ("provisional", "pending", "fallback", "confirmed")


def assignment(node):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id, node.value
    return None


def sentinels(tree):
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        return {}
    values = {}
    for node in fn.body:
        if isinstance(node, (ast.If, ast.For, ast.While)):
            break
        seq = [(a.id, item) for a, item in zip(node.targets[0].elts, node.value.elts, strict=True)
               if isinstance(a, ast.Name)] if (isinstance(node, ast.Assign) and len(node.targets)==1 and
               isinstance(node.targets[0], ast.Tuple) and isinstance(node.value, ast.Tuple) and
               len(node.targets[0].elts)==len(node.value.elts)) else [assignment(node)]
        for item in seq:
            if not item or not any(s in item[0] for s in LABELS):
                continue
            try:
                vv = ast.literal_eval(item[1])
            except (ValueError, SyntaxError):
                continue
            if vv is None or type(vv) is int and vv == -1:
                values[item[0]] = vv
    return values


def retain_first(code, tree):
    values = sentinels(tree)
    lines = code.splitlines(keepends=True)
    options = {}
    for loop in ast.walk(tree):
        if not isinstance(loop, (ast.For, ast.While)):
            continue
        for node in ast.walk(loop):
            if not isinstance(node, ast.If) or not node.body or node.test.lineno != node.test.end_lineno:
                continue
            assigned = [a[0] for v in node.body if (a := assignment(v)) and a[0] in values]
            used = set(n.id for n in ast.walk(node.test) if isinstance(n, ast.Name))
            if len(assigned) != 1 or assigned[0] in used:
                continue
            name = assigned[0]
            selector = f"{name} is None" if values[name] is None else f"{name} == -1"
            options[node.test.lineno - 1] = node.test, selector

    def apply(items):
        revised = list(lines)
        for i, (node, selector) in items:
            line = revised[i]
            revised[i] = line[:node.col_offset]+f"({line[node.col_offset:node.end_col_offset]}) and {selector}"+line[node.end_col_offset:]
        return "".join(revised)

    def late(items):
        # Preserve the entire native condition prefix when no OR precedence is involved.
        revised = list(lines)
        for i,(node, selector) in items:
            segment = revised[i][node.col_offset:node.end_col_offset]
            if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
                segment = f"({segment})"
            revised[i] = revised[i][:node.col_offset]+segment+" and "+selector+revised[i][node.end_col_offset:]
        return "".join(revised)

    for key, value in sorted(options.items()):
        yield "one_first_write", late([(key, value)])
        yield "one_first_write_parenthesized", apply([(key, value)])
    if len(options) > 1:
        yield "combined_first_write", late(options.items())


def merge_lists(code, tree, arg_count, tuple_mode):
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        return
    values = {}
    for node in fn.body:
        if isinstance(node, (ast.If, ast.For, ast.While)):
            break
        singles = ([assignment(node)] if isinstance(node, ast.Assign) else [])
        if (isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Tuple)
                and isinstance(node.value, ast.Tuple) and len(node.targets[0].elts)==len(node.value.elts)):
            singles = [(a.id, b) for a,b in zip(node.targets[0].elts,node.value.elts,strict=True)
                       if isinstance(a, ast.Name)]
        for row in singles:
            if row and isinstance(row[1], ast.List) and not row[1].elts:
                k = next((tag for tag in ("confirmed", "provisional") if tag in row[0]), None)
                if k:
                    values[k] = row[0]
    if len(values) != 2:
        return
    span = code.splitlines(keepends=True)
    loops = [x for x in fn.body if isinstance(x, (ast.For, ast.While))]
    if len(loops)!=1 or len(fn.args.args)!=arg_count:
        return
    end = loops[0].end_lineno
    start = span[end - 1] if end else ""
    if start.endswith("\n"):
        a,b = values["confirmed"],values["provisional"]
        replacement = (f"    return min({a} + {b}, key=lambda record: record[2], default=('', 0, -1))\n"
                       if tuple_mode else f"    return min({a} + {b}, default=-1)\n")
        yield "merge_priority_lists", "".join(span[:end])+replacement


def literal_splice(tokenizer, before, revised):
    """Keep native IDs through the unchanged prefix, including noncanonical specials."""
    for kept in range(len(before), 0, -1):
        prefix = tokenizer.decode(before[:kept], skip_special_tokens=False)
        if not revised.startswith(prefix):
            continue
        result = before[:kept] + tokenizer.encode(revised[len(prefix):], add_special_tokens=False).ids
        if tokenizer.decode(result, skip_special_tokens=False) == revised:
            return result, kept
    raise ValueError("No literal native-prefix splice reproduced the amended source")


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    setting = study.freeze()
    cases, base = prior.READ(study.SOURCE), study.saved("student")
    tok = Tokenizer.from_file(str(Path(setting["model"]["path"]) / "tokenizer.json"))
    score = driver.scoring.source.panel.program_score
    proposed = []
    for i, (case,out) in enumerate(zip(cases, base["4"], strict=True)):
        if out["strict"] or base["1"][i]["strict"]:
            continue
        text = tok.decode(out["tokens"],skip_special_tokens=False)
        match = FENCED.search(text)
        if not match:
            continue
        code = match[1]
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        if not tree.body:
            continue
        if case["mode"] == "related":
            options = retain_first(code, tree)
        elif case["family"] in ("confirmed_lookup", "ordered_band", "lexical_fallback"):
            options = merge_lists(code, tree, len(case["heading"].split("(")[1].split(",")),
                                  case["family"] == "lexical_fallback")
        else:
            continue
        used = set()
        for label, candidate in options:
            revised = text[:match.start(1)] + candidate.rstrip("\n") + text[match.end(1):]
            if revised in used or revised == text or not score(case, revised)[0] or score(cases[i^1], revised)[0]:
                continue
            used.add(revised)
            words, kept = literal_splice(tok, out["tokens"], revised)
            if kept < 6:
                raise ValueError("A code mutation canonicalized part of the native thought delimiter")
            if out["terminal"] is not None:
                words.append(out["terminal"])
            proposed.append({"id": case["id"], "i": i, "family": case["family"], "label": label,
                             "tokens": words, "native_token_prefix": kept})
    refs = (Path(__file__), study.LOCK, study.receipt("student"), Path(causal.__file__))
    lock = {"pins": {str(p): sha(p) for p in refs}, "proposals": proposed, "max_rank": 8, "max_gap": 4.,
            "scope": "Derive candidates from original pupil code by local syntax operations: once-only assignment under "
                     "an existing sentinel, or merge already collected priority lists to satisfy an earliest rule. "
                     "Validate candidate text on all own and inverse author-training tests. Then emit no more than two "
                     "naturally competitive tokens at the actual original prefix. An equal-dose native alternate is "
                     "required. No held observations enter either the grammar or the proposal checks; these are an "
                     "operational control and are not represented as donor teacher completions."}
    write_json(LOCK,lock)
    return lock


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.saved("operational_source")
    lock = freeze()
    p = study.freeze() | {"max_rank":lock["max_rank"],"max_gap":lock["max_gap"]}
    cases, base = prior.READ(study.SOURCE), study.saved("student")
    qualified, traces = {}, []
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = prior.model({"models":{"pupil":p["model"]}},"pupil",device)
        for dose in (1,2):
            for q in lock["proposals"]:
                if q["id"] in qualified:
                    continue
                shapes = {}
                for shape in (4,1):
                    item = causal.release_for(net,tok,p,cases,base,q["i"],shape,q["tokens"],dose)
                    if item:
                        shapes[str(shape)] = item
                    if not item.get("release",{}).get("semantic_own_only") or not item.get("foil",{}).get("same_dose"):
                        break
                passed = causal.accepted(shapes)
                record = {"id":q["id"],"family":q["family"],"teacher":"none_operational","anchor":q["label"],
                          "states":shapes,"budget":dose,"qualified":passed}
                traces.append(record)
                if passed:
                    qualified[q["id"]] = record
                detail = {s:(r["release"]["actions"],r["release"]["strict"],r.get("foil",{}).get("strict"))
                          for s,r in shapes.items()}
                print("operational source",q["id"],q["label"],dose,detail,flush=True)
    result = {"qualified":qualified,"trials":traces}
    study.store("operational_source",result,(LOCK,))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","release"))
    p.add_argument("--gpu",type=int,default=4)
    args=p.parse_args()
    print(freeze()["proposals"] if args.stage=="freeze" else list(run(args.gpu)["qualified"]),flush=True)
