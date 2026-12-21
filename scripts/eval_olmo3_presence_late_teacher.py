"""Try complementary code transitions at shared, naturally emitted body-line prefixes."""

import argparse
from collections import Counter
from pathlib import Path
import re
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_presence_teacher_frontier as primary
from scripts.ifeval_run import sha, write_json


prior, graft = primary.prior, primary.graft
LOCK, DONORS, OUT = (primary.REPORT/f"{name}.json" for name in (
    "late_protocol","late_teacher_receipt","late_release_receipt"))
LINE_CHOICES = (1,3)
TEACHER = "code31"


def shared_line_stems(tok, item, b1, b4):
    original = prior.pinned(primary.LOCK)
    header = primary.body_anchor(tok,item,b4)
    if not header or b1[:len(header)]!=header:
        return {}
    prior_line = None
    lines = {}
    for offset in range(len(header)+1,min(len(b1),len(b4))):
        if b1[offset-1]!=b4[offset-1]:
            break
        rendered = tok.decode(b4[len(header):offset],skip_special_tokens=False)
        effective = rendered.rstrip(" \t")
        if not effective.endswith("\n"):
            continue
        rows = [line for line in effective.strip().splitlines() if line.strip()]
        if len(rows)>max(LINE_CHOICES) or re.search(r"(?m)^\s*(?:return|yield)\b",effective):
            break
        if len(rows) in LINE_CHOICES and rows[-1]!=prior_line and not set(b4[:offset])&set(original["stops"]):
            lines[str(len(rows))] = b4[:offset]
            prior_line = rows[-1]
    return lines


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    plan = primary.freeze()
    baseline = primary.saved(primary.BASE)
    primary.saved(primary.TEACHER)
    primary.saved(primary.RELEASE)
    b1 = {r["id"]:r for r in baseline["b1_failed_checks"] if not r["strict"]}
    b4 = {r["id"]:r for r in baseline["b4"]}
    tok = Tokenizer.from_file(str(Path(plan["model"]["path"])/"tokenizer.json"))
    eligible = []
    for group in primary.case_groups():
        for lane,item in enumerate(group):
            if item["id"] not in b1:
                continue
            stems = shared_line_stems(tok,item,b1[item["id"]]["tokens"],b4[item["id"]]["tokens"])
            eligible.append({"id":item["id"],"case":item,"lanes":group,"lane":lane,"stems":stems})
    deps = (Path(__file__),Path(primary.__file__),primary.LOCK,primary.BASE,primary.TEACHER,primary.RELEASE)
    result = {"pins":{str(path):sha(path) for path in deps},"b1_b4_shared":eligible,"teacher":TEACHER,
              "same_release_limits":True,"shared_code_line_anchors":list(LINE_CHOICES),
              "scope":"Separate exploratory calibration schedule after the header-only result, keeping the sealed "
                      "prospective data closed. Include all already selected semantic failures, not only previous "
                      "teacher successes. Use exact B1/B4-common actual student prefixes at the first or third "
                      "nonblank body line ending, before return or yield. Code3.1 is chosen on the original calibration "
                      "teacher gate. No hand-written body, tests, or tokens supplied. Require teacher isolated pass "
                      "and natural EOS. Keep the original top-eight/three-logit/one-two-four constraints for receiver "
                      "releases in both native geometries. Match any winning release with an equal-position alternate "
                      "foil if a different eligible token exists."}
    write_json(LOCK,result)
    print("late exact anchor counts",[(r["id"],{k:len(v) for k,v in r["stems"].items()}) for r in eligible],flush=True)
    return result


class Foil(primary.Continue):
    def __call__(self, input_ids, scores):
        lane,prefix,schedule,budget = self.receiver
        offset = input_ids.shape[-1]-self.width
        if self.released or offset not in schedule or len(self.actions)>=budget:
            return scores
        if offset==len(prefix) and input_ids[lane,self.width:].tolist()!=prefix:
            self.blocker = {"offset":offset,"reason":"prefix_mismatch"}
            self.released = True
            return scores
        row = scores[lane]
        native = int(row.argmax())
        candidates = row.clone()
        candidates[[native,schedule[offset],*self.plan["stops"]]] = -torch.inf
        chosen = int(candidates.argmax())
        rank = 1+int((row>row[chosen]).sum())+int((row[:chosen]==row[chosen]).sum())
        gap = float(row[native].float()-row[chosen].float())
        event = {"offset":offset,"native":native,"target":chosen,"rank":rank,"gap":gap}
        if rank>self.plan["max_rank"] or gap>self.plan["max_gap"]:
            self.blocker = event
            self.released = True
            return scores
        self.actions.append(event)
        adjusted = scores.clone()
        adjusted[lane].fill_(-torch.inf)
        adjusted[lane,chosen] = row[chosen]
        return adjusted


@torch.inference_mode()
def screen(plan,device):
    if DONORS.exists():
        return primary.saved(DONORS)
    original = prior.pinned(primary.source.LOCK)
    net,tok = primary.source.open_role(original,TEACHER,device)
    shared = Tokenizer.from_file(str(Path(plan["model"]["path"])/"tokenizer.json"))
    study = freeze()
    batches = {}
    for item in study["b1_b4_shared"]:
        key = tuple(case["id"] for case in item["lanes"])
        batches.setdefault(key,[]).append(item)
    receipts = []
    for pos in LINE_CHOICES:
        for specs in batches.values():
            cases = specs[0]["lanes"]
            targets = {x["lane"]:x["stems"][str(pos)] for x in specs if str(pos) in x["stems"]}
            targets = {lane:ids for lane,ids in targets.items() if tok.decode(
                cases[lane]["input_ids"]+ids,skip_special_tokens=False)==shared.decode(
                    cases[lane]["input_ids"]+ids,skip_special_tokens=False)}
            if not targets:
                continue
            outcomes,_ = primary.generate(net,tok,plan,cases,targets,scored=list(targets))
            for lane,r in outcomes.items():
                words = primary.words(r)
                aligned = tok.decode(words,skip_special_tokens=False)==shared.decode(words,skip_special_tokens=False)
                receipts.append({"id":r["id"],"line":pos,"strict_teacher":r["strict"] and aligned,
                                 "shared":aligned,"tokens":words,"head":targets[lane],"natural":r})
                print("late teacher",r["id"],pos,r["strict"],aligned,len(words),flush=True)
    return primary.publish(DONORS,{"rows":receipts,"qualified":[x for x in receipts if x["strict_teacher"]]})


@torch.inference_mode()
def release(plan,device):
    if OUT.exists():
        return primary.saved(OUT)
    studies = primary.saved(DONORS)
    observed = primary.saved(primary.BASE)
    paths, trials = [], []
    if studies["qualified"]:
        net,tok = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        specs = {x["id"]:x for x in freeze()["b1_b4_shared"]}
        baselines = {shape:{r["id"]:r for r in observed[key]} for shape,key in ((4,"b4"),(1,"b1_failed_checks"))}
        for donor in studies["qualified"]:
            key = donor["id"]
            spec = specs[key]
            for shape in (4,1):
                if any(p["id"]==key and p["shape"]==shape for p in paths):
                    continue
                baseline = baselines[shape][key]
                before, target = primary.words(baseline),donor["tokens"]
                fork = next((i for i,(a,b) in enumerate(zip(before,target)) if a!=b),None)
                if fork is None or fork<len(donor["head"]) or target[fork] in plan["stops"]:
                    trials.append({"id":key,"shape":shape,"line":donor["line"],"fork":fork,"eligible":False})
                    continue
                group, lane = (spec["lanes"],spec["lane"]) if shape==4 else ([spec["case"]],0)
                for dose in plan["doses"]:
                    rows,proc = primary.generate(net,tok,plan,group,intervention=(lane,before[:fork],target[fork:],dose),scored=[lane])
                    row = rows[lane]
                    result = {"id":key,"shape":shape,"line":donor["line"],"fork":fork,"eligible":True,"dose":dose,
                              "actions":proc.actions,"blocker":proc.blocker,"strict":row["strict"],"tokens":len(primary.words(row))}
                    trials.append(result)
                    print("late release",result,flush=True)
                    if row["strict"] and proc.actions:
                        schedule = {step["offset"]:step["target"] for step in proc.actions}
                        with patch.object(primary,"Continue",Foil):
                            alternative,foil = primary.generate(net,tok,plan,group,intervention=(
                                lane,before[:fork],schedule,len(schedule)),scored=[lane])
                        paths.append(result | {"baseline":baseline,"teacher":TEACHER,"generated":primary.words(row),
                                               "foil":alternative[lane],"foil_actions":foil.actions,"foil_blocker":foil.blocker,
                                               "matched_foil":len(foil.actions)==len(schedule),"batch_cases":group,
                                               "case":spec["case"],"batch_ids":[x["id"] for x in group]})
                        break
                    if len(proc.actions)<dose:
                        break
    both = Counter(q["id"] for q in paths)
    return primary.publish(OUT,{"paths":paths,"trials":trials,"distinct_both_shape_successes":[k for k,v in both.items() if v==2]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","all"))
    args = cli.parse_args()
    plan = primary.freeze()
    freeze()
    if args.phase=="all":
        with prior.gpu_lease(plan["gpu"]) as device:
            torch.set_float32_matmul_precision("highest")
            screen(plan,device)
            result = release(plan,device)
            print({key:len(value) for key,value in result.items()},flush=True)


if __name__=="__main__":
    main()
