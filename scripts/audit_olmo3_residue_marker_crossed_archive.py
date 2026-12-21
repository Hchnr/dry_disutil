"""Run crossed native analysis on real archive repairs, source operations and literal flanks."""

import ast
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import audit_olmo3_residue_marker_crossed as crossed
from scripts import audit_olmo3_residue_operation_forks as operation
from scripts.ifeval_run import sha, verify, write_json


prior,study,forks = crossed.prior,crossed.study,crossed.forks
SOURCE_LOCK = crossed.LOCK
LOCK,OUT = (study.REPORT/f"{name}.json" for name in ("crossed_archive_source_protocol","crossed_archive_source_outcome"))


def literal_edits(code, case):
    found = forks.census.FENCE.search(code)
    if not found:
        return
    source = found.group(2)
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    raw = source.encode()
    if not any(isinstance(x,ast.FunctionDef) and x.name==case["function"]
               and {"marker","period"}<={a.arg for a in x.args.args} for x in tree.body):
        return
    for node in ast.walk(tree):
        if not isinstance(node,ast.Compare) or len(node.ops)!=1 or not isinstance(node.ops[0],ast.Eq):
            continue
        sides = (node.left,node.comparators[0])
        for marker,other in (sides,sides[::-1]):
            if not isinstance(marker,ast.Name) or marker.id!="marker":
                continue
            direct = isinstance(other,ast.BinOp) and isinstance(other.op,ast.Mod)
            inferred = isinstance(other,ast.Name) and other.id.startswith("mod_") or (
                isinstance(other,ast.Subscript) and isinstance(other.value,ast.Name) and other.value.id.startswith("mod_"))
            if not (direct or inferred):
                continue
            a = sum(len(x.encode()) for x in lines[:marker.lineno-1])+marker.col_offset
            b = sum(len(x.encode()) for x in lines[:marker.end_lineno-1])+marker.end_col_offset
            yield code[:found.start(2)]+(raw[:a]+b"marker % period"+raw[b:]).decode()+code[found.end(2):]


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    origin = prior.pinned(SOURCE_LOCK)
    original = prior.pinned(study.LOCK)
    panel = forks.census.panel
    archive = [dict(r,stratum="wrapped") for r in prior.READ(panel.CASES)]
    receipts = [forks.census.frozen_rows(study.merge.ROLE,shape)[:2] for shape in (4,1)]
    vocab = Tokenizer.from_file(str(Path(original["models"][study.STUDENT]["path"])/"tokenizer.json"))
    score = study.panel.runner.source.panel.program_score
    proposals = forks.proposals(vocab,archive,receipts,score)
    known = prior.pinned(study.REPORT/"archive_forks.json")
    if set(proposals)!=set(known["results"]):
        raise ValueError("Existing archive fork roster did not repeat")
    for item in proposals.values():
        item["stratum"] = "archive_wrap"
    primary = prior.pinned(operation.LOCK)
    source = prior.READ(study.WORK/"source.json")
    by_id = {r["id"]:r for r in source}
    for key,shapes in primary["events"].items():
        proposals[key] = {"shapes":shapes,"stratum":"operation_repair","family":by_id[key]["pair"]}
    for i,case in enumerate(source):
        if case["stratum"]!="literal":
            continue
        events = {}
        for shape in (4,1):
            raw = origin["native_source_rows"][str(shape)][i]
            if not raw["strict"]:
                break
            text = vocab.decode(raw["tokens"],skip_special_tokens=False)
            for alternate in literal_edits(text,case):
                if score(case,alternate)[0]:
                    continue
                sequence = forks.census.retokenized_tail(vocab,raw["tokens"],alternate)
                j = next((i for i,(a,b) in enumerate(zip(raw["tokens"],sequence)) if a!=b),None)
                if j is None:
                    continue
                group_start = i-i%shape
                events[str(shape)] = {"offset":j,"target":sequence[j],"native":raw["tokens"][j],
                                      "prefix":raw["tokens"][:j],"batch":source[group_start:group_start+shape],
                                      "lane":i-group_start}
                break
        if len(events)==2:
            proposals[case["id"]] = {"shapes":events,"stratum":"literal","family":case["pair"]}
    deps = (Path(__file__),Path(crossed.__file__),Path(forks.__file__),Path(operation.__file__),SOURCE_LOCK,
            operation.LOCK,study.REPORT/"archive_forks.json",panel.CASES,*(row[1] for row in receipts))
    result = origin | {"pins":{str(path):sha(path) for path in deps},"proposals":proposals,
                       "native_source_rows":{shape:[*origin["native_source_rows"][str(shape)],*prev[0]]
                                             for shape,prev in zip((4,1),receipts,strict=True)},
                       "scope":"Run old archive wrap repairs and new verified arithmetic/output operation repairs after "
                               "the source marker rule returned zero proposals. Literal flank candidates require "
                               "strict baseline execution in both shapes and an actual assertion failure when a raw "
                               "comparison to marker is changed to compare with marker modulo period, including "
                               "existing named modulo intermediates. No new holdout outputs, candidate models or weight edits."}
    write_json(LOCK,result)
    print("crossed frozen case groups",[(k,r["stratum"]) for k,r in proposals.items()],flush=True)
    return prior.pinned(LOCK)


if __name__=="__main__":
    with patch.multiple(crossed,LOCK=LOCK,OUT=OUT,freeze=freeze):
        crossed.run()
