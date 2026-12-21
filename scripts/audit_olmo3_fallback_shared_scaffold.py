"""Cross shared teacher state type with native or teacher variable names."""

import argparse
import ast
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import torch

from scripts import audit_olmo3_fallback_operation_bridge as bridge
from scripts import audit_olmo3_fallback_operational as splice
from scripts import audit_olmo3_fallback_state_bootstrap as boot
from scripts.ifeval_run import sha, write_json

study, prior, driver = bridge.study, bridge.prior, bridge.driver
DESIGN = study.receipt("shared_scaffold_design")
SOURCE = study.receipt("shared_scaffold_source_paired")
ADMISSION = study.receipt("shared_scaffold_admission")
EARLY = study.receipt("state_bootstrap_source_raw")
NEW = {"scaffold_compress": "olmo3_fallback_scaffold_author", "scaffold_arith": "olmo3_fallback_scaffold_arith_author"}
FACTORS = ("native_scalar", "native_list", "teacher_scalar", "teacher_list")


def freeze():
    if DESIGN.exists():
        return prior.pinned(DESIGN)
    files = (Path(__file__), Path(bridge.__file__), Path(boot.__file__), Path(splice.__file__), boot.LOCK,
             boot.OUT, EARLY, bridge.DESIGN)
    result = {"pins": {str(p): sha(p) for p in files},
              "scope": "Use an authentic teacher initializer shared byte-for-byte by reciprocal instructions. "
                       "Require two simple empty-list assignments versus native integer sentinels. Cross state type "
                       "with authentic compact or teacher variable names. Source qualification requires a strict list "
                       "gain in both shapes over same-name scalar controls and no source dual losses. Prefer compact "
                       "names if both qualify. No held scores or tests select a case or plan. Release only this "
                       "complete initialization block, then all pupil generation is free."}
    write_json(DESIGN,result)
    return result


def assignments(block):
    if not block or not block["text"]:
        return None
    body = ast.parse(dedent("\n".join(block["text"]))).body
    if len(body) != 2 or not all(isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
                                 for n in body):
        return None
    return body


def forecast(tok, header, old, teacher, swapped):
    compact, donor = assignments(old), assignments(teacher)
    if not (compact and donor and swapped and teacher["tokens"]==swapped["tokens"]):
        return None
    if old["schema"] != ["sentinel_int"]*2 or not all(isinstance(n.value,ast.List) and not n.value.elts for n in donor):
        return None
    initial = tok.decode(header,skip_special_tokens=False)
    end = initial.rsplit("\n",maxsplit=1)[-1]
    prefix = initial[:-len(end)] if end and not end.strip() else initial
    indent = old["text"][0][:-len(old["text"][0].lstrip())]

    def arm(names,values):
        text = prefix+"".join(f"{indent}{n.targets[0].id} = {ast.unparse(v.value)}\n"
                             for n,v in zip(names,values,strict=True))
        tokens,kept = splice.literal_splice(tok,header+old["tokens"],text)
        if kept < len(header):
            raise ValueError("Rendered complete assignments changed the exact native function header")
        return tokens

    return {"native_scalar":header+old["tokens"], "native_list":arm(compact,donor),
            "teacher_scalar":arm(donor,compact), "teacher_list":header+teacher["tokens"]}


def true_teacher(tok, pair, own, inverse):
    return bool(own["strict"] and inverse["strict"] and not bridge.semantic_score(tok,pair["inverse"],own)
                and not bridge.semantic_score(tok,pair["own"],inverse))


def candidate_panel(tok, cases, base, positive, reciprocal, source):
    pairs, observations = {}, {}
    limits = {"max_statements":boot.MAX_STATEMENTS,"max_tokens":boot.MAX_TOKENS}
    for i,(case,a,b) in enumerate(zip(cases,base["4"],base["1"],strict=True)):
        q = case["own"]
        header, other = [driver.body_anchor(tok,q,driver.words(r)) for r in (a,b)]
        if not header or header!=other:
            continue
        a0,a1,t,c = [boot.scaffold(tok,driver.words(r),header,q,limits) for r in (a,b,positive[i],reciprocal[i])]
        observations[i] = {"native":a0,"teacher_own":t,"teacher_inverse":c}
        if not a0 or not a1 or a0["tokens"]!=a1["tokens"]:
            continue
        if source and not true_teacher(tok,case,positive[i],reciprocal[i]):
            continue
        arms = forecast(tok,header,a0,t,c)
        if arms:
            pairs[i] = {"header":len(header),"arms":arms}
    return pairs,observations


def release(model,tok,design,own,old,selected):
    action = {}
    for arm in FACTORS:
        stems = {i:r["arms"][arm] for i,r in selected.items()}
        if stems:
            b4 = bridge.decode(model,tok,design,own,4,stems)
            b1 = [bridge.decode(model,tok,design,[q],1,{0:stems[i]})[0] if i in stems else old["1"][i]
                  for i,q in enumerate(own)]
            action[arm] = {"4":b4,"1":b1}
        else:
            action[arm] = old
    for s in "41":
        for a,b in zip(old[s],action["native_scalar"][s],strict=True):
            if driver.words(a)!=driver.words(b):
                raise ValueError("Native scalar replay changed an archived free continuation")
    return action


def assess(tok,cases,base,positive,reciprocal,selected,atoms):
    details = {}
    for i,item in enumerate(cases):
        flags = {r:[atoms[r][s][i]["strict"] for s in "41"] for r in FACTORS}
        details[item["own"]["id"]] = {"selected":i in selected,"authentic_teacher_pair":true_teacher(tok,item,positive[i],reciprocal[i]),
                                      "strict":flags,"native":[base[s][i]["strict"] for s in "41"],
                                      "initialization_tokens": {k:len(v)-selected[i]["header"] for k,v in selected[i]["arms"].items()}
                                      if i in selected else {}}
    summaries = {}
    for names in ("native","teacher"):
        scalar,list_role = f"{names}_scalar", f"{names}_list"
        summaries[names] = {"gain":sum(not any(q["strict"][scalar]) and all(q["strict"][list_role]) and q["selected"]
                                       for q in details.values()),
                           "original_regressions":sum(all(q["native"]) and not all(q["strict"][list_role]) for q in details.values()),
                           "scalar_duals":sum(all(q["strict"][scalar]) for q in details.values()),
                           "list_duals":sum(all(q["strict"][list_role]) for q in details.values())}
    return {"cases":details,"summaries":summaries,"selected":len(selected)}


@torch.inference_mode()
def run(label,gpu):
    freeze()
    outcome = study.receipt(f"shared_scaffold_{label}_paired")
    if outcome.exists():
        return prior.pinned(outcome)
    pinned = [DESIGN]
    design = bridge.freeze_design()
    source = label=="source"
    if source:
        cases = design["source"]
        base = study.saved("operation_bridge_source_capture")["base"]
        early = study.saved("state_bootstrap_source_raw")
        positive, reciprocal = early["teacher_own"],early["teacher_inverse"]
    else:
        with patch.dict(bridge.AUTHOR_MODULES,NEW):
            lock, _, cases = bridge.freeze_panel(label,gpu)
        pinned.append(lock)
        admitted = prior.pinned(ADMISSION)
        if admitted["names"] is None:
            raise ValueError("Source scaffold did not clear the fixed admission rule")
        pinned.append(ADMISSION)
    own = [r["own"] for r in cases]
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        model,tok = prior.model({"models":{"compact":design["base"]}},"compact",device)
        if not source:
            base = {str(s):bridge.decode(model,tok,design,own,s) for s in (4,1)}
            hints = {}
            for i,(q,a,b) in enumerate(zip(own,base["4"],base["1"],strict=True)):
                x,y = [driver.body_anchor(tok,q,driver.words(g)) for g in (a,b)]
                if x and x==y:
                    hints[i]=x
            teacher,ttok = driver.source.open_role(prior.pinned(driver.source.LOCK),design["teacher"],device)
            if any(ttok.decode(v,skip_special_tokens=False)!=tok.decode(v,skip_special_tokens=False) for v in hints.values()):
                raise ValueError("Teacher does not share the exact native planning header")
            positive,reciprocal = [bridge.decode(teacher,ttok,design,[pair[key] for pair in cases],4,hints)
                                   for key in ("own","inverse")]
            del teacher
            torch.cuda.empty_cache()
        selected,observations = candidate_panel(tok,cases,base,positive,reciprocal,source)
        print(label,"factorial scaffold candidates",[own[i]["id"] for i in selected],flush=True)
        trials = release(model,tok,design,own,base,selected)
        result = assess(tok,cases,base,positive,reciprocal,selected,trials)
    raw = f"shared_scaffold_{label}_raw"
    study.store(raw,{"initializers":observations,"selected":selected,"base":base,"teacher_own":positive,
                     "teacher_inverse":reciprocal,"roles":trials},tuple(pinned))
    result["pins"] = {str(p):sha(p) for p in (*pinned,study.receipt(raw))}
    write_json(outcome,result)
    if source:
        preferred = next((k for k in ("native","teacher") if result["summaries"][k]["gain"] and
                          not result["summaries"][k]["original_regressions"]),None)
        write_json(ADMISSION,{"pins":{str(SOURCE):sha(SOURCE)},"names":preferred,"criterion":"verify both shapes with matched names"})
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",choices=("source",*NEW))
    cli.add_argument("--gpu",type=int,default=3)
    cli.add_argument("--freeze-only",action="store_true")
    args=cli.parse_args()
    if args.freeze_only:
        freeze()
        with patch.dict(bridge.AUTHOR_MODULES,NEW):
            print(bridge.freeze_panel(args.panel,args.gpu)[1],flush=True)
    else:
        print(run(args.panel,args.gpu),flush=True)
