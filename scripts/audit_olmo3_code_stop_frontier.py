"""Locate executable fenced closure and identical-prefix continuation in training archives."""

import ast
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re

from tokenizers import Tokenizer

from scripts import audit_olmo3_archive_prefix_bridge as bridge
from scripts.ifeval_run import sha, verify, write_json


graft, prior = bridge.graft, bridge.prior
REPORT = graft.REPORT / "code_stop_frontier_replay"
WORK = graft.WORK / REPORT.name
LOCK, CENSUS = (REPORT / name for name in ("protocol.json","census.json"))
MIN_SAVED, MAX_MARGIN, MAX_RANK = 8, 3.0, 8
FENCE = chr(96) * 3
OPEN = re.compile(r"\A[ \t\r\n]*"+FENCE+r"(?:python|py)?[ \t]*\r?\n")
CLOSE = re.compile(r"(?m)^[ \t]*"+FENCE+r"[ \t]*(?=\r?$|\r?\n)")
EXCLUDE = {"think-author-code-alternate_zone_counts", graft.POSITIVE, graft.SHORT}


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    original = prior.pinned(prior.cross.LOCK)
    compiled = prior.freeze()
    receipts = [Path(__file__), prior.LOCK, prior.cross.LOCK, graft.MODEL, graft.FIT, graft.FREE, graft.RELOAD]
    cohorts, sources = {}, []
    b4 = []
    for batch in compiled["calibration"]:
        name = batch["cohort"]
        raw = original["old_repairs"] if name=="old_repairs" else original["sets"][name]
        cases = {r["id"]:r for r in raw}
        item = [cases[row["id"]] for row in batch["rows"]]
        screen = [row["id"] for row in batch["rows"] if row["id"] not in EXCLUDE
                  and (name != "holdout" or row["kind"] != "filler")]
        b4.append({"cases":item,"screen":screen})
    cohorts["current_registered"] = b4
    old_free = graft.WORK/"joint_free.json"
    verify(old_free, prior.pinned(graft.FREE)["raw_sha256"])
    receipts.append(old_free)
    for shape in ("B4","B1"):
        sources.append({"cohort":"current_registered","role":graft.ROLE,"shape":int(shape[1]),
                        "raw":str(old_free),"rows_key":shape})
    for role in (prior.PARENT,prior.CHILD):
        for name in sorted({b["cohort"] for b in compiled["calibration"]}):
            raw = prior.radius.WORK/f"{role}_{name}.json"
            meta = prior.radius.REPORT/raw.name
            verify(raw,prior.READ(meta)["raw_sha256"])
            receipts.extend((raw,meta))
            sources.append({"cohort":"current_registered","role":role,"shape":4,"raw":str(raw),"rows_key":"rows"})
    for module, tag, roles in (
            (bridge.reciprocal,"reciprocal_adapt",("student_adapt","think_adapt","code31_adapt")),
            (bridge.execution,"execution_adapt",("released_readout_adapt","joint_suffix_readout_adapt"))):
        spec = prior.pinned(module.LOCK)
        cases = spec["cases"]["adapt"]
        assert spec["batch"] == 4 and len(cases)%4==0
        cohorts[tag] = [{"cases":cases[i:i+4],"screen":[case["id"] for case in cases[i:i+4] if case["id"] not in EXCLUDE]}
                        for i in range(0,len(cases),4)]
        receipts.append(module.LOCK)
        for role in roles:
            raw, meta = module.WORK/f"{role}.json",module.REPORT/f"{role}.json"
            verify(raw,prior.READ(meta)["raw_sha256"])
            receipts.extend((raw,meta))
            sources.append({"cohort":tag,"role":role,"shape":4,"raw":str(raw),"rows_key":"rows"})
    dev = bridge.execution.REPORT.parent/"physical_compression_execution_prefix"
    dev_work = bridge.execution.WORK.parent/dev.name
    dev_lock = dev/"execution_protocol.json"
    old_dev = prior.pinned(dev_lock)["cases"]["dev_code"]
    cohorts["earlier_development"] = [{"cases":old_dev[i:i+4],
                                      "screen":[case["id"] for case in old_dev[i:i+4] if case["id"] not in EXCLUDE]}
                                     for i in range(0,len(old_dev),4)]
    receipts.append(dev_lock)
    for role in ("gain_weighted_20480","causal_readout","opposite_readout"):
        raw, meta = dev_work/f"{role}_dev_code.json",dev/f"{role}_dev_code_completion.json"
        verify(raw,prior.READ(meta)["raw_sha256"])
        receipts.extend((raw,meta))
        sources.append({"cohort":"earlier_development","role":role,"shape":8,"raw":str(raw),"rows_key":"rows"})
    spec = prior.READ(graft.MODEL)
    tokenizer = Path(spec["path"])/"tokenizer.json"
    verify(tokenizer,spec["files"]["tokenizer.json"])
    receipts.extend((tokenizer,Path("src/drydistill/code_test.py"),Path("src/drydistill/_isolated_python.py")))
    plan = {"pins":{str(p):sha(p) for p in receipts},"cohorts":cohorts,"sources":sources,"model":spec,
            "tokenizer":str(tokenizer),"stops":compiled["stops"],"cap":compiled["cap"],"gpu":4,
            "minimum_saving":MIN_SAVED,"maximum_margin":MAX_MARGIN,"maximum_rank":MAX_RANK,
            "required_distinct_native_positive_cases":2,
            "scope":"Existing construction/support/repair, earlier pre-specified adaptation, and old code development only. "
                    "No fresh/official evaluation outcomes, no alternate, cross-inventory or modular causal case reused. "
                    "A code closure must be the first real complete standalone fence in the post-thought answer; "
                    "keep raw positions including any preceding think markers. The exact frozen assertions must pass. "
                    "At earlier pre-fence line ends inspect at most six viable line-end offsets per trace, chosen with fixed "
                    "priorities looking backward from the first native close. Compare actual remaining token cost and native "
                    "EOS. Force only a non-EOS closing delimiter in any proposed positive live release. Explicitly record "
                    "early-stop oracle as semantic evidence only, and native wrong fenced closures as matched hard negatives."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    return plan


def source_score(case, body):
    try:
        ast.parse(body)
    except SyntaxError:
        return False, "syntax"
    return prior.OLD.prior.oracle.parent.core.panel.program_score(case,FENCE+"python\n"+body+"\n"+FENCE)


def first_standalone_fence(text):
    end_thought = "</think>"
    inner = text.rfind(end_thought)
    offset = 0 if inner < 0 else inner + len(end_thought)
    opened = OPEN.match(text[offset:])
    if not opened:
        return None
    start = opened.end() + offset
    closing = CLOSE.search(text,start)
    if not closing:
        return None
    return start, closing.start(), closing.end()


def inspect_trace(tok, plan, case, row):
    ids = row["tokens"]
    cached = {}

    def unpack(i):
        if i not in cached:
            cached[i] = tok.decode(ids[:i],skip_special_tokens=False)
        return cached[i]

    text = unpack(len(ids))
    bounds = first_standalone_fence(text)
    if not bounds:
        return {"framing":"no_standalone_completed_fence","positions":[]}
    start, close_start, close_end = bounds
    full_body = text[start:close_start]
    passed, verdict = source_score(case,full_body)
    body_checksum = sha256(full_body.strip().encode()).hexdigest()
    close_offset = next((i for i in range(len(ids)+1) if unpack(i).rstrip().endswith(FENCE)
                         and unpack(i).strip() == text[:close_end].strip()),None)
    tail = None if close_offset is None else len(ids)-close_offset
    visited, comparison = set(), []
    for i in range(len(ids)-1,0,-1):
        prefix = unpack(i)
        at_line_end = prefix.endswith("\n") or unpack(i+1)[len(prefix):].startswith("\n")
        if len(prefix)>close_start or len(prefix)<start or not at_line_end:
            continue
        body = prefix[start:].strip()
        if not body or body in visited:
            continue
        visited.add(body)
        if len(visited)>6:
            break
        allowed, reason = source_score(case,body)
        comparison.append({"offset":i,"strict_if_closed":allowed,"score_if_closed":reason,
                           "savings_before_replacement":len(ids)-i,
                           "body_sha256":sha256(body.encode()).hexdigest(),
                           "same_body_as_native_closure":sha256(body.encode()).hexdigest()==body_checksum})
    return {"framing":"correct_first_standalone_fence" if passed else "wrong_first_standalone_fence",
            "first_block_score":verdict,"close_offset":close_offset,"tail_tokens":tail,"post_fence_text":bool(
                text[close_end:].strip()),"body_sha256":body_checksum,"positions":comparison}


def census(plan):
    if CENSUS.exists():
        return prior.pinned(CENSUS)
    tok = Tokenizer.from_file(plan["tokenizer"])
    records, count = [], defaultdict(Counter)
    for source in plan["sources"]:
        name = source["cohort"]
        lookup = {case["id"]:case for group in plan["cohorts"][name] for case in group["cases"]
                  if case["id"] in group["screen"]}
        for row in prior.READ(Path(source["raw"]))[source["rows_key"]]:
            case = lookup.get(row["id"])
            if case is None:
                continue
            result = inspect_trace(tok,plan,case,row)
            result.update(id=case["id"],role=source["role"],shape=source["shape"],cohort=name,
                          raw=source["raw"],finish=row["finish"],strict=row["strict"],tokens=len(row["tokens"]))
            stats = count[name]
            stats["traces"] += 1
            stats[result["framing"]] += 1
            stats["correct_tail_at_least_8"] += (result["framing"]=="correct_first_standalone_fence"
                                                 and (result["tail_tokens"] or 0)>=MIN_SAVED)
            stats["correct_line_closure_with_8_possible_saved"] += any(
                point["strict_if_closed"] and point["savings_before_replacement"]>MIN_SAVED
                for point in result["positions"])
            records.append(result)
        print(source["cohort"],source["role"],source["shape"],dict(count[name]),flush=True)
    report = {"pins":{str(LOCK):sha(LOCK)},"counts":{key:dict(data) for key,data in count.items()},"rows":records}
    write_json(CENSUS,report)
    return report


if __name__=="__main__":
    print(census(freeze())["counts"],flush=True)
