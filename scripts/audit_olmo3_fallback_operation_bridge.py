"""Release complete live-teacher operations at matched native code histories."""

import argparse
import ast
from collections import Counter
from importlib import import_module
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo3_fallback_memory_forks as earlier
from scripts import audit_olmo3_fallback_semantic_windows as windows
from scripts.ifeval_run import sha, verify, write_json

study, prior, driver = earlier.study, earlier.prior, earlier.driver
DESIGN = study.receipt("operation_bridge_design")
AUTHOR_MODULES = {"arith": "olmo3_fallback_operation_arith_author", "compress": "olmo3_fallback_operation_author"}
TEACHER = "think"
MAX_SITES = 2
MAX_OPERATION_TOKENS = 16


def freeze_design():
    if DESIGN.exists():
        return prior.pinned(DESIGN)
    base = study.freeze()
    rows, families = prior.READ(study.SOURCE), set()
    demos = []
    for own, inverse in zip(rows[::2], rows[1::2], strict=True):
        family = own["family"]
        if family not in families:
            demos.append({"own": own, "inverse": inverse})
            families.add(family)
    if len(demos) != 4:
        raise ValueError("The four source operation families changed")
    pins = (Path(__file__), Path(windows.__file__), study.LOCK, driver.source.LOCK)
    result = {"pins": {str(p): sha(p) for p in pins}, "teacher": TEACHER, "base": base["model"], "cap": base["cap"],
              "stops": base["stops"], "source": demos, "max_sites": MAX_SITES, "max_operation_tokens": MAX_OPERATION_TOKENS,
              "scope": "Test a frozen source cohort and independent held cohorts on full native Think and compact base. "
                       "Discover at most two earliest common true B1/B4 student conditional suite openings within a loop. "
                       "Ask actual teacher for two natural continuations under original and genuinely reciprocal prompts "
                       "at identical emitted token histories. Select the first site where own complete elementary op differs "
                       "in syntax category from baseline and reciprocal, and reciprocal matches baseline category. Prefer "
                       "token-count matches and explicitly stratify equal-operation-dose matches of different lengths. "
                       "Replay only this operation, then allow all "
                       "student continuation to be free. All proposal choices use only tokens and parse classes; tests "
                       "and EOS are reserved for fixed paired scoring, teacher complement attribution and regression. "
                       "Require at least one direction-specific strict source gain and no source dual losses before "
                       "releasing any operation on an independent cohort."}
    write_json(DESIGN, result)
    return result


def freeze_panel(label, gpu):
    lock = study.receipt(f"operation_bridge_{label}_protocol")
    roster = study.WORK / f"operation_bridge_{label}_roster.json"
    if lock.exists():
        result = prior.pinned(lock)
        verify(roster, result["roster_sha256"])
        if result["gpu"] != gpu:
            raise ValueError("The frozen native GPU changed")
        return lock, result, prior.READ(roster)
    design = freeze_design()
    pins = [Path(__file__), DESIGN]
    if label == "source":
        pairs = design["source"]
    else:
        writer = import_module(f"scripts.{AUTHOR_MODULES[label]}")
        pins.append(Path(writer.__file__))
        history = [study.SOURCE, study.HELD, windows.ROSTER, windows.coverage.ROSTER,
                   study.WORK / "semantic_windows_second_author.json"]
        previous = [r for file in history if file.exists() for r in prior.READ(file)]
        names = {r["function"] for r in previous}
        texts = {driver.normalize(r["question"]) for r in previous}
        tok = Tokenizer.from_file(str(Path(design["base"]["path"]) / "tokenizer.json"))
        score = driver.scoring.source.panel.program_score
        pairs = []
        for item in writer.prospective():
            own = {k: v for k,v in item.items() if k not in ("oracle", "inverse")}
            reciprocal = item["inverse"]
            inverse = own | {"question": reciprocal["question"], "tests": reciprocal["tests"], "mode": "inverse"}
            data = {"own": own, "inverse": inverse}
            references = [f"```python\n{r['oracle']}\n```" for r in (item, reciprocal)]
            if (own["function"] in names or any(driver.normalize(r["question"]) in texts for r in data.values()) or
                    driver.normalize(own["question"]) == driver.normalize(inverse["question"]) or
                    not all(len(set(q["tests"])) == 8 for q in data.values()) or
                    not score(own, references[0])[0] or not score(inverse, references[1])[0] or
                    score(own, references[1])[0] or score(inverse, references[0])[0]):
                raise ValueError(f"Independent reciprocal oracles are invalid for {own['id']}")
            for q in data.values():
                prompt = prior.OLD.prior.code_prompt(q)
                q.update(prompt=prompt, input_ids=tok.encode(prompt, add_special_tokens=False).ids)
                texts.add(driver.normalize(q["question"]))
            names.add(own["function"])
            pairs.append(data)
        if len(pairs) != 4 or len({r['own']['id'] for r in pairs}) != 4:
            raise ValueError("Four disjoint programs are required for native B4")
    driver.scoring.source.fixed.reserved.write_private(roster, pairs)
    result = {"pins": {str(p): sha(p) for p in pins}, "roster": str(roster), "roster_sha256": sha(roster),
              "gpu": gpu, "label": label}
    write_json(lock, result)
    return lock, result, pairs


def loop_suite(text):
    gate = windows.window(text)
    if gate is None or gate[0] != "suite":
        return False
    lines = text.split("\n")
    prior_indent = len(lines[-2]) - len(lines[-2].lstrip())
    for line in reversed(lines[:-2]):
        stripped = line.lstrip()
        depth = len(line)-len(stripped)
        if stripped and depth < prior_indent:
            if stripped.startswith(("for ", "while ")) and stripped.rstrip().endswith(":"):
                return True
            prior_indent = depth
    return False


def statement_kind(text):
    try:
        root = ast.parse(text + ("\n    pass" if text.endswith(":") else ""))
    except SyntaxError:
        return None
    if len(root.body) != 1:
        return None
    node = root.body[0]
    classes = ((ast.Return, "return"), (ast.Break, "break"), (ast.Continue, "continue"),
               ((ast.Assign, ast.AnnAssign, ast.AugAssign), "store"), ((ast.If, ast.For, ast.While), "guard"))
    result = next((name for cls,name in classes if isinstance(node, cls)), None)
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        result = "call"
    return result


def operation(tok, prefix, words, threshold):
    if words[:len(prefix)] != prefix:
        return None
    initial = tok.decode(prefix, skip_special_tokens=False)
    for len_op in range(1, min(len(words)-len(prefix), threshold)+1):
        cut = len(prefix)+len_op
        complete = tok.decode(words[:cut], skip_special_tokens=False)
        if not complete.startswith(initial):
            return None
        visible = complete[len(initial):]
        if "\n" in visible:
            line, tail = visible.split("\n", maxsplit=1)
            syntax = statement_kind(line.strip()) if not tail.strip() else None
            if not syntax:
                return None
            return {"kind": syntax, "line": line.strip(), "tokens": words[len(prefix):cut]}
    return None


def anchors(tok, b4, b1, design):
    limit = min(len(b4), len(b1))
    sites, seen = [], set()
    for offset in range(1, limit):
        if b4[offset-1] != b1[offset-1]:
            break
        prefix = b4[:offset]
        text = tok.decode(prefix, skip_special_tokens=False)
        key = text.count("\n")
        if key in seen or not loop_suite(text):
            continue
        a, b = [operation(tok, prefix, x, design["max_operation_tokens"]) for x in (b4,b1)]
        if a and b and a["kind"] == b["kind"]:
            sites.append({"prefix": prefix, "baseline": a, "offset": offset})
            seen.add(key)
            if len(sites) >= design["max_sites"]:
                break
    return sites


def compare_teacher(tok, proposal, control, site, design):
    if site is None:
        return None
    prefix = site["prefix"]
    a, b = [operation(tok, prefix, driver.words(x), design["max_operation_tokens"]) for x in (proposal, control)]
    if a is None or b is None:
        return {"site": site, "own_op": a, "inverse_op": b, "reason": "missing_elementary_operation"}
    chosen = "paired"
    if a["kind"] == b["kind"]:
        chosen = "teacher_operation_agrees"
    elif a["kind"] == site["baseline"]["kind"] or b["kind"] != site["baseline"]["kind"]:
        chosen = "reciprocal_not_aligned_to_base"
    token_matched = len(a["tokens"]) == len(b["tokens"])
    return {"site": site, "own_op": a, "inverse_op": b, "reason": chosen, "token_matched": token_matched}


def decode(model, tok, design, group, shape, stems=None):
    result = []
    for start in range(0, len(group), shape):
        block = group[start:start+shape]
        layout = {i-start: v for i,v in (stems or {}).items() if start <= i < start+len(block)}
        r, _ = driver.generate(model, tok, design, block, anchors=layout)
        result.extend(r.values())
    return result


def semantic_score(tok, row, record):
    visible = tok.decode(driver.words(record), skip_special_tokens=False)
    return bool(record["finish"] == "eos" and driver.scoring.source.panel.program_score(row, visible)[0])


def teacher_panel(teacher, tok, design, pairs, opportunities):
    own, inverse = ([x[k] for x in pairs] for k in ("own", "inverse"))
    natural = decode(teacher, tok, design, own, 4)
    details, attempts = [[] for _ in pairs], []
    for site_index in range(design["max_sites"]):
        locations = {i: o[site_index]["prefix"] for i, o in enumerate(opportunities) if len(o)>site_index}
        if not locations:
            continue
        positive = decode(teacher, tok, design, own, 4, locations)
        reciprocal = decode(teacher, tok, design, inverse, 4, locations)
        for i in locations:
            bridge = compare_teacher(tok, positive[i], reciprocal[i], opportunities[i][site_index], design)
            details[i].append(bridge | {"site_index": site_index, "teacher_own": positive[i], "teacher_inverse": reciprocal[i]})
        attempts.append({"site_index": site_index, "lanes": list(locations)})
    chosen = {}
    for i, options in enumerate(details):
        active = [o for o in options if o["reason"]=="paired"]
        if active:
            chosen[i] = min(active, key=lambda x: (not x["token_matched"], x["site_index"]))
    return natural, details, chosen, attempts


def audit_result(tok, pairs, first, natural, details, chosen, arms):
    truth = {}
    for i, (pair, donor, options) in enumerate(zip(pairs, natural, details, strict=True)):
        def rec(block, pair=pair):
            return {"own_passes_original": block["teacher_own"]["strict"],
                    "own_passes_inverse": semantic_score(tok, pair["inverse"], block["teacher_own"]),
                    "inverse_passes_inverse": block["teacher_inverse"]["strict"],
                    "inverse_passes_original": semantic_score(tok, pair["own"], block["teacher_inverse"])}

        side = chosen.get(i)
        base = [first[s][i]["strict"] for s in "41"]
        treat = [arms["teacher"][s][i]["strict"] for s in "41"]
        control = [arms["reciprocal"][s][i]["strict"] for s in "41"]
        measure = {"base": base, "teacher_operation": treat, "reciprocal_operation": control,
                   "free_teacher": {"own_strict": donor["strict"],
                                    "inverse_strict": semantic_score(tok, pair["inverse"], donor)},
                   "attempts": [{"reason": piece["reason"], "site": piece["site"]["offset"], **rec(piece)} for piece in options]}
        if side:
            status = rec(side)
            flags = status["own_passes_original"] and not status["own_passes_inverse"] and \
                status["inverse_passes_inverse"] and not status["inverse_passes_original"]
            measure["chosen"] = {"site": side["site"]["offset"], "baseline_operation": side["site"]["baseline"],
                                 "teacher_operation": side["own_op"], "reciprocal_operation": side["inverse_op"],
                                 "token_matched": side["token_matched"], "teacher_semantic_complement": flags,
                                 "strict_directional_gain": all(treat) and not any(base) and not any(control) and flags,
                                 **status}
        truth[pair["own"]["id"]] = measure
    names = ("base", "teacher_operation", "reciprocal_operation")
    listing = list(truth.values())
    totals = {name: {"strict": [sum(r[name][j] for r in listing) for j in (0,1)],
                     "dual": sum(all(r[name]) for r in listing)} for name in names}
    return {"overall": totals, "cases": truth, "matched_teacher_sites": sum(len(q) for q in details),
            "attempt_outcomes": dict(Counter(b["reason"] for lane in details for b in lane)),
            "releases": len(chosen), "directional_gains": sum(q.get("chosen",{}).get("strict_directional_gain",False) for q in listing),
            "regressions": sum(all(q["base"]) and not all(q["teacher_operation"]) for q in listing)}


@torch.inference_mode()
def capture(label, gpu):
    lock, frozen, pairs = freeze_panel(label, gpu)
    design = freeze_design()
    name = f"operation_bridge_{label}_capture"
    if study.receipt(name).exists():
        return study.saved(name)
    own = [r["own"] for r in pairs]
    official = prior.pinned(driver.source.LOCK)
    with prior.gpu_lease(frozen["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        student, tok = prior.model({"models":{"base":design["base"]}}, "base", device)
        first = {str(shape): decode(student,tok,design,own,shape) for shape in (4,1)}
        opportunities = [anchors(tok, driver.words(a), driver.words(b), design) for a,b in
                         zip(first["4"],first["1"],strict=True)]
        print(label, "baseline", [sum(v["strict"] for v in first[s]) for s in "41"],
              "shared suite histories", list(map(len,opportunities)), flush=True)
        teacher, ttok = driver.source.open_role(official, design["teacher"], device)
        if any(ttok.decode(q["input_ids"], skip_special_tokens=False) != tok.decode(q["input_ids"], skip_special_tokens=False)
               for pair in pairs for q in pair.values()):
            raise ValueError("Teacher and student do not share exact token contexts")
        for sites in opportunities:
            if any(ttok.decode(r["prefix"], skip_special_tokens=False)!=tok.decode(r["prefix"], skip_special_tokens=False) for r in sites):
                raise ValueError("Teacher and student native prefix detokenizations differ")
        natural, details, chosen, attempts = teacher_panel(teacher,ttok,design,pairs,opportunities)
        print(label, "teacher", sum(x["strict"] for x in natural), "selected", list(chosen), flush=True)
    result = {"base": first, "natural_teacher": natural, "opportunities": opportunities, "teacher_details": details,
              "chosen": chosen, "attempts": attempts}
    study.store(name, result, (lock, DESIGN))
    return result


def apply_operations(student, tok, design, own, first, chosen):
    arms = {}
    if not chosen:
        return {"teacher": first, "reciprocal": first}
    for role, key in (("teacher","own_op"),("reciprocal","inverse_op")):
        stems = {i:r["site"]["prefix"]+r[key]["tokens"] for i,r in chosen.items()}
        b4 = decode(student,tok,design,own,4,stems)
        b1 = [decode(student,tok,design,[q],1,{0:stems[i]})[0] if i in stems else first["1"][i]
              for i,q in enumerate(own)]
        arms[role] = {"4":b4,"1":b1}
    return arms


@torch.inference_mode()
def run(label, gpu):
    summary = study.receipt(f"operation_bridge_{label}_paired")
    if summary.exists():
        return prior.pinned(summary)
    lock, frozen, pairs = freeze_panel(label, gpu)
    design = freeze_design()
    captured = capture(label, gpu)
    path = study.receipt("operation_bridge_source_paired")
    decisions = ()
    if label != "source":
        source = prior.pinned(path)
        admitted = source["directional_gains"]>0 and not source["regressions"]
        decisions = (path,)
    else:
        admitted = True
    first, natural, details = (captured[k] for k in ("base", "natural_teacher", "teacher_details"))
    proposed = {int(i):r for i,r in captured["chosen"].items()}
    chosen = proposed if admitted else {}
    own = [r["own"] for r in pairs]
    tok = Tokenizer.from_file(str(Path(design["base"]["path"]) / "tokenizer.json"))
    if chosen:
        with prior.gpu_lease(frozen["gpu"]) as device:
            torch.set_float32_matmul_precision("highest")
            student, tok = prior.model({"models":{"base":design["base"]}}, "base", device)
            arms = apply_operations(student,tok,design,own,first,chosen)
    else:
        arms = {"teacher": first, "reciprocal": first}
    report = audit_result(tok,pairs,first,natural,details,chosen,arms)
    name = f"operation_bridge_{label}_raw"
    dependencies = (lock, DESIGN, study.receipt(f"operation_bridge_{label}_capture"), *decisions)
    study.store(name, {"releases":arms, "chosen":chosen}, dependencies)
    result = {"pins": {str(p):sha(p) for p in (*dependencies,study.receipt(name))}, **report,
              "source_gate_admitted": admitted, "syntactically_proposed_cases": len(proposed),
              "independent_operations_released": label!="source" and bool(chosen)}
    write_json(summary,result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=("source", *AUTHOR_MODULES))
    cli.add_argument("--gpu", type=int, default=3)
    cli.add_argument("--freeze-only", action="store_true")
    cli.add_argument("--capture-only", action="store_true")
    args = cli.parse_args()
    if args.capture_only:
        result = capture(args.panel,args.gpu)
        print({"matched": list(map(len,result["opportunities"])), "proposed": list(result["chosen"])},flush=True)
    else:
        result = freeze_panel(args.panel,args.gpu)[1] if args.freeze_only else run(args.panel,args.gpu)
        print({k:v for k,v in result.items() if k not in ("pins","cases")},flush=True)
