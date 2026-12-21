"""Certify actual initialization actions independently of teacher whole-program success."""

from pathlib import Path
import re
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_presence_teacher_geometry as geometry
from scripts import eval_olmo3_presence_extra_calibration as extra
from scripts import eval_olmo3_presence_late_teacher as late
from scripts import eval_olmo3_presence_teacher_frontier as original
from scripts.ifeval_run import sha, verify, write_json


prior,graft = original.prior,original.graft
REPORT = original.REPORT/"upstream_initialization"
WORK = original.WORK/REPORT.name
LOCK,OUT = (REPORT/f"{name}.json" for name in ("local_action_protocol","local_action_outcome"))


def add_suggestions(tokenizer, case, sources, b1, b4, siblings, plan):
    records = {}
    expected = b4["tokens"]
    header = original.body_anchor(tokenizer,case,expected)
    if not header:
        return records
    for source in sources:
        donor = source["tokens"]
        n = next((i for i,(a,b) in enumerate(zip(expected,donor)) if a!=b),None)
        if n is None or n<len(header) or n>len(header)+24 or n>=len(b1["tokens"]):
            continue
        target,native = donor[n],expected[n]
        if b1["tokens"][:n+1]!=expected[:n+1] or target in plan["stops"] or native in plan["stops"]:
            continue
        body = tokenizer.decode(expected[len(header):n],skip_special_tokens=False)
        lexeme = tokenizer.decode([target],skip_special_tokens=False).strip()
        if not lexeme or lexeme.startswith("#") or not re.match(r"[a-zA-Z_\[\{=]",lexeme):
            continue
        if re.search(r"(?m)^\s*(?:for|while|if|return|yield)\b",body) or len(body.strip().splitlines())>3:
            continue
        key = (n,target)
        records.setdefault(key,{"id":case["id"],"case":case,"b1":b1,"b4":b4,"b4_group":siblings,
                                "offset":n,"prefix":expected[:n],"target":target,"native":native,
                                "lexeme":lexeme,"orig_lexeme":tokenizer.decode([native],skip_special_tokens=False),
                                "source":source["scope"],"source_full_completion_strict":source["strict"]})
    return records


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    main = original.freeze()
    previous = original.saved(original.RELEASE)
    excluded = set(previous["distinct_both_shape_successes"])
    tokenizer = Tokenizer.from_file(str(Path(main["model"]["path"])/"tokenizer.json"))
    proposed = []
    late_sources = original.saved(late.DONORS)["rows"]
    deps = [Path(__file__),Path(geometry.__file__),Path(late.__file__),original.LOCK,late.LOCK,
            original.RELEASE,late.DONORS,extra.LOCK,extra.RELEASE]
    for names,base,teacher in ((original.CAL,original.BASE,original.TEACHER),(extra.CASES,extra.BASE,extra.TEACHER)):
        calibration = prior.READ(names)
        receipt = original.saved(base)
        deps.extend((names,base,teacher))
        b1 = {r["id"]:r for r in receipt["b1_failed_checks"] if not r["strict"]}
        b4 = {r["id"]:r for r in receipt["b4"]}
        origins = {}
        for result in original.saved(teacher)["teacher_receipts"]:
            if result["role"]!="code31":
                continue
            for row in result["rows"]:
                if row["shared_token_bytes"]:
                    origins.setdefault(row["id"],[]).append({"tokens":row["tokens"],"strict":row["strict"],
                                                               "scope":"teacher_after_exact_header"})
        if names==original.CAL:
            for row in late_sources:
                if row["shared"]:
                    origins.setdefault(row["id"],[]).append({"tokens":row["tokens"],"strict":row["strict_teacher"],
                                                               "scope":f"teacher_after_student_line_{row['line']}"})
        for i,case in enumerate(calibration):
            key = case["id"]
            if key not in b1 or key in excluded:
                continue
            start = i-(i%4)
            group = [{"case":c,"baseline":b4[c["id"]]} for c in calibration[start:start+4]]
            proposed.extend(add_suggestions(tokenizer,case,origins.get(key,[]),b1[key],b4[key],group,main).values())
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    result = {"pins":{str(path):sha(path) for path in deps},"gpu":4,"candidates":proposed[:12],
              "max_gap":3.0,"max_rank":8,"dose":1,
              "scope":"Keep all prior prospective cases sealed. Reuse only exact Code3.1 next actions already recorded "
                      "on common B1/B4 existing calibration states before the first conditional or loop, within 24 "
                      "tokens from the function signature. Exclude comments and purely punctuation tokens other than "
                      "assignment or container openers. Accept the action as a local donor even when the teacher full "
                      "program fails. Verify actual native student full-vocab competition in both geometries. Force "
                      "exactly one qualifying native target, then let the student finish naturally. To count as a "
                      "second program witness require both native shapes strictly correct with natural EOS and record "
                      "an eligible equal-dose alternate when available."}
    write_json(LOCK,result)
    print("existing local teacher proposals",[(r["id"],r["offset"],r["orig_lexeme"],r["lexeme"]) for r in result["candidates"]],flush=True)
    return result


@torch.inference_mode()
def run():
    locked = freeze()
    if OUT.exists():
        answer = prior.pinned(OUT)
        verify(Path(answer["raw"]),answer["raw_sha256"])
        return
    plan = original.freeze()
    results,paths = [],[]
    with prior.gpu_lease(locked["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net,tok = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        for candidate in locked["candidates"]:
            offset,target = candidate["offset"],candidate["target"]
            if any(row["id"]==candidate["id"] and row["dual_strict"] for row in results):
                continue
            grids, measured = {},{}
            for shape in (4,1):
                records = candidate["b4_group"] if shape==4 else [{"case":candidate["case"],"baseline":candidate["b1"]}]
                group = [item["case"] for item in records]
                lane = [item["id"] for item in group].index(candidate["id"])
                prefixes = {i:item["baseline"]["tokens"][:offset] for i,item in enumerate(records)}
                if len(prefixes[lane])!=offset or any(len(v)!=offset for v in prefixes.values()):
                    raise ValueError("The exact original sibling prefix ends before the registered pivot")
                _,logits = geometry.capture(net,tok,plan,group,prefixes,offset)
                row = logits[lane,-1].float()
                top = int(row.argmax())
                rank = 1+int((row>row[target]).sum())+int((row[:target]==row[target]).sum())
                gap = float(row[top]-row[target])
                measured[shape] = {"native":top,"target":target,"rank":rank,"gap":gap,"target_logit":float(row[target]),
                                   "native_logit":float(row[top]),"eligible":top==candidate["native"] and gap<=locked["max_gap"]
                                   and rank<=locked["max_rank"]}
                grids[shape] = (group,lane)
            result = {"id":candidate["id"],"offset":offset,"target":target,"competition":measured,"release":{},"dual_strict":False}
            if all(x["eligible"] for x in measured.values()):
                for shape,(group,lane) in grids.items():
                    cut = candidate["prefix"]
                    generated,proc = original.generate(net,tok,plan,group,intervention=(lane,cut,[target],1),scored=[lane])
                    case = generated[lane]
                    reached = len(proc.actions)==1
                    result["release"][shape] = {"applied":reached,"strict":case["strict"],"tokens":original.words(case),
                                                "actions":proc.actions,"blocker":proc.blocker,"batch":[r["id"] for r in group]}
                    if reached and case["strict"]:
                        with patch.object(original,"Continue",late.Foil):
                            control,foil = original.generate(net,tok,plan,group,intervention=(lane,cut,{offset:target},1),scored=[lane])
                        result["release"][shape].update(foil=control[lane],foil_actions=foil.actions,foil_blocker=foil.blocker)
                result["dual_strict"] = all(r["applied"] and r["strict"] for r in result["release"].values())
                if result["dual_strict"]:
                    for shape,(group,lane) in grids.items():
                        paths.append({"id":candidate["id"],"shape":shape,"input_ids":candidate["case"]["input_ids"],
                                      "case":candidate["case"],"batch_cases":group,"batch_ids":[r["id"] for r in group],
                                      "prefix":candidate["prefix"],**result["release"][shape]})
            results.append(result)
            print(candidate["id"],offset,candidate["lexeme"],measured,
                  {s:r["strict"] for s,r in result["release"].items()},flush=True)
    raw = WORK/"local_actions.raw.json"
    original.scoring.source.fixed.reserved.write_private(raw,{"results":results,"paths":paths})
    write_json(OUT,{"pins":{str(LOCK):sha(LOCK)},"raw":str(raw),"raw_sha256":sha(raw),
                    "tested_proposals":len(results),"dual_strict":[r["id"] for r in results if r["dual_strict"]]})


if __name__=="__main__":
    run()
