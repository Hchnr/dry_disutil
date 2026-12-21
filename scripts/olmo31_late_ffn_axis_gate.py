"""Test a shared physical late FFN removal on actual teacher continuation states."""

import argparse
import csv
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_natural_finalization as evidence
from scripts import olmo31_body_window_causal_gate as window
from scripts import olmo31_first_fork_state_patch as replay
from scripts import olmo31_numeric_gain_transfer as teachers
from scripts import olmo_math_code_middle_transport as archives
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

REPORT = REPORTS / "olmo31_late_ffn_axis_gate"
PLAN = REPORT / "plan.json"
RAW = Path("results/ifeval_fusion/olmo31_late_ffn_axis_gate")
BLOCK, WIDTH, SEED = 28, 8, 20261219
ARMS = ("stock", "axis", "sign")
GROUPS = ("gsm", "math500", "wrong_numeric", "passing_code")


def checked():
    plan = replay.read(PLAN)
    for path, digest in plan["sources"].items():
        verify(Path(path), digest)
    return plan


def evidence_cut(tok, ids, answer):
    text = tok.decode(ids, skip_special_tokens=False)
    matches = [x for x in evidence.events(text, answer)
               if x["category"] in {"verified_equation", "stated_conclusion"}]
    if matches:
        hit = matches[0]
        # Use the original tokens, preserving boundary merges. Never substring-reencode.
        lo, hi = 0, len(ids)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if len(tok.decode(ids[:mid], skip_special_tokens=False)) < hit["end"]:
                lo = mid
            else:
                hi = mid
        if WIDTH <= hi <= len(ids) - 24:
            partial = tok.decode(ids[:hi], skip_special_tokens=False)
            if partial.startswith(text[:hit["end"]]):
                return hi, hit
    return None, None


def freeze():
    if PLAN.exists():
        return checked()
    history, refs, settings = archives.sources()
    tok = Tokenizer.from_file(settings["tokenizer"])
    math_tok = Tokenizer.from_file(str(replay.evaluation.folder("math31")/"tokenizer.json"))
    aliases = {i for i in range(tok.get_vocab_size()) if tok.id_to_token(i) != math_tok.id_to_token(i)}
    picked = {k: {} for k in GROUPS}
    for origin, case, code, math in history:
        row, gen = case["row"], code["generated"]
        event = None
        if row["task"] == "mbpp_diag" and len(gen) >= 36 and code["correct"] and code["finish"] != "length":
            group, cut, limit = "passing_code", len(gen)//2, 384
        elif row["task"] == "gsm_diag" and len(gen) >= 80 and not (code["correct"] and code["finish"] == "eos"):
            cut, event = evidence_cut(tok, gen, row["answer"])
            limit = 1536 if origin == "long" else max(512, len(gen))
            if event is not None:
                if origin == "long":
                    group = "math500"
                elif row["id"].startswith("gsm8k-public-train-"):
                    group = "gsm"
                else:
                    continue
            elif not code["raw_correct"] and math["correct"] and math["finish"] == "eos":
                group, cut = "wrong_numeric", len(gen)//2
            else:
                continue
        else:
            continue
        if cut >= limit or aliases.intersection(case["input"] + gen[:cut+1]):
            continue
        key = " ".join(row["question"].casefold().split())
        item = {"row":row, "ids":case["input"] + gen[:cut], "shared":gen[:cut], "split":cut, "limit":limit,
                "group":group, "event":event, "archive_code_action":gen[cut], "archive_code_raw":code["raw_correct"],
                "archive_code_finish":code["finish"], "archive_math_strict":bool(math["correct"] and math["finish"]=="eos")}
        picked[group].setdefault(key, item)
    # The input archive determines membership, before any causal score has been run.
    sizes = {"gsm":8, "math500":8, "wrong_numeric":4, "passing_code":6}
    cases = [x for group in GROUPS
             for x in sorted(picked[group].values(), key=lambda x: archives.hash_key("late-axis-"+group, x["row"]["id"]))[:sizes[group]]]
    if sum(x["group"] == "gsm" for x in cases) < 3 or sum(x["group"] == "math500" for x in cases) < 3:
        raise ValueError("Insufficient real support for the pre-specified cross-domain experiment")
    win_plan = replay.read(window.PLAN)
    blind = [dict(x, shared=[], split=0) for x in win_plan["blind"]]
    if {x["row"]["id"] for x in blind} & {x["row"]["id"] for x in cases}:
        raise ValueError("Causal archive overlaps the reserved autonomous blind cohort")
    refs += [Path(__file__), window.PLAN, Path(replay.__file__), Path(teachers.__file__),
             Path(archives.__file__), Path(evidence.__file__), Path(window.__file__),
             Path(settings["tokenizer"]), Path("src/drydistill/olmo_rope.py"),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/generation.py"),
             Path("src/drydistill/code_test.py")]
    plan = {"sources":{str(x):sha(x) for x in set(refs)}, "parameters":7_298_011_136,
            "settings":settings, "cases":cases, "blind_reserved":blind, "eligible":{k:len(v) for k,v in picked.items()},
            "block_one_based":BLOCK, "positions":WIDTH, "bootstrap":[10000,SEED],
            "method":"At block 28 down projection outputs on original identical Code prefixes, average last eight Code minus Math states within each GSM problem and normalize; normalize their sum. Hold each GSM scoring problem out of its own direction; use all GSM directions for harder MATH and safeguards. W_axis = BF16(W - u(u^T W)). W_sign = BF16(W - scale (s*u)(u^T W)); fixed random signs s and calibrate scale only to equal BF16 weight delta norm. Cut follows first correct equation/conclusion. Use projection edit only on final eight cached prefix states and force native Code next action identically in all arms. No changed weight during continuation. Archive models/labels choose contexts but no causal outcomes choose direction, domain, block or dose.",
            "local_gate":"At least three new strict correct+EOS episodes compared with BOTH controls, at least one in held-out-GSM and at least one in MATH-500, no loss of stock strict math in those groups or wrong-numeric group, and no loss of stock execution-pass count in code. Otherwise do not evaluate a full intervention.",
            "blind_gate":"Only if local gate passes, apply the all-GSM physical W_axis throughout a fresh original-prompt free run, with stock Code, stock Math and exact-dose W_sign. Pre-reserved 20 fresh GSM public train IDs and 12 separately authored passing-reference programs. Same explicit correct+EOS and execution metrics, candidate math strict point strictly exceeds stock Code and the matched sign control, code execution not below stock Code. Any future original formal gate is unchanged."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN, plan)
    print("frozen",sha(PLAN),plan["eligible"],{k:sum(x["group"]==k for x in cases) for k in GROUPS},flush=True)
    return plan


def down(model):
    return model.model.layers[BLOCK-1].mlp.down_proj


def capture(model, case):
    tail=[]
    def record(_module, _args, output):
        tail.append(output[0,-WIDTH:].float())
    h=down(model).register_forward_hook(record)
    try:
        reply=replay.prefill(model,case,cache=False)
    finally:
        h.remove()
    return tail[0], int(reply.logits.argmax(-1))


def make_weight(weight, direction, signs=None, target=None):
    orig=weight.float()
    coeff=direction @ orig
    output_axis=direction if signs is None else direction*signs
    shift=-output_axis[:,None]*coeff
    if signs is None:
        replaced=(orig+shift).bfloat16()
    else:
        scale=1.
        for _ in range(4):
            replaced=(orig+scale*shift).bfloat16()
            moved=float((replaced.float()-orig).norm())
            if abs(moved/target-1.) <= .002:
                break
            scale *= target/moved
    dose=float((replaced.float()-orig).norm())
    if target is not None and abs(dose/target-1.) > .005:
        raise ValueError("Physical BF16 control missed the pre-frozen .5% dose tolerance")
    return replaced, dose, float(coeff.norm()/orig.norm())


def restricted_prefill(model, case, replacement, cache=True, native=replay.prefill):
    def alter(_module, args, output):
        # Keep the full GEMM shape for the alternate BF16 weight, then splice the pre-registered interval.
        exact=torch.nn.functional.linear(args[0],replacement)
        return torch.cat((output[:,:-WIDTH],exact[:,-WIDTH:]),dim=1)
    h=down(model).register_forward_hook(alter)
    try:
        return native(model,case,cache=cache)
    finally:
        h.remove()


def cache_witness(model, case, alternative):
    native=replay.prefill(model,case)
    identity=restricted_prefill(model,case,down(model).weight)
    changed=restricted_prefill(model,case,alternative)
    if not torch.equal(native.logits,identity.logits):
        raise ValueError("Same physical matrix fails same-shape BF16 identity")
    blocks=[]
    for i,(a,b,c) in enumerate(zip(native.past_key_values.layers, identity.past_key_values.layers,
                                   changed.past_key_values.layers,strict=True),1):
        if not (torch.equal(a.keys,b.keys) and torch.equal(a.values,b.values)):
            raise ValueError("Same physical matrix changed cache")
        if not (torch.equal(a.keys[...,:-WIDTH,:],c.keys[...,:-WIDTH,:]) and
                torch.equal(a.values[...,:-WIDTH,:],c.values[...,:-WIDTH,:])):
            raise ValueError("Manipulation changed pre-window cache")
        if not (torch.equal(a.keys,c.keys) and torch.equal(a.values,c.values)):
            blocks.append(i)
    if not blocks or min(blocks)<=BLOCK:
        raise ValueError("Influence must begin strictly above edited FFN")
    return {"bf16_identity":True,"prior_cache_exact":True,"changed_cache_blocks":blocks}


def summarize(plan, records, stats, witness, checks):
    by_arm={name:{r["id"]:r for r in rows} for name,rows in records.items()}
    case_ids={group:[x["row"]["id"] for x in plan["cases"] if x["group"]==group] for group in GROUPS}
    groups={}
    with (REPORT/"per_item.csv").open("w",newline="") as output:
        writer=csv.writer(output)
        writer.writerow(["group","id","held_next","arm","raw","strict","finish","full_tokens"])
        for group,ids in case_ids.items():
            val=np.array([[by_arm[arm][key]["strict"] for key in ids] for arm in ARMS])
            point,boot=bootstrap({group:val},*plan["bootstrap"])
            groups[group]={"strict":dict(zip(ARMS,map(int,val.sum(1)),strict=True)),
                           "raw":{a:sum(by_arm[a][k]["raw"] for k in ids) for a in ARMS},
                           "axis_vs_stock":paired(point[group][1]-point[group][0],boot[group][1]-boot[group][0]),
                           "axis_vs_sign":paired(point[group][1]-point[group][2],boot[group][1]-boot[group][2]),
                           "new_vs_both":[i for i,k in enumerate(ids) if val[1,i] and not (val[0,i] or val[2,i])],
                           "stock_loss":[k for i,k in enumerate(ids) if val[0,i] and not val[1,i]]}
            groups[group]["new_vs_both"]=[ids[i] for i in groups[group]["new_vs_both"]]
            for key in ids:
                for arm in ARMS:
                    r=by_arm[arm][key]
                    writer.writerow([group,key,r["first_token"],arm,r["raw"],r["strict"],r["finish"],len(r["generated"])])
    advantages=[groups[g]["new_vs_both"] for g in ("gsm","math500")]
    qualifies=(all(advantages) and sum(map(len,advantages))>=3 and
               not any(groups[g]["stock_loss"] for g in ("gsm","math500","wrong_numeric")) and
               groups["passing_code"]["strict"]["axis"]>=groups["passing_code"]["strict"]["stock"])
    results={"plan_sha256":sha(PLAN),"groups":groups,"qualifies":qualifies,"local_and_dose":stats,
             "cache_witness":witness,"native_preflight":checks,"raw":{a:sha(RAW/f"{a}.json") for a in ARMS},
             "accounting":{"donor_gsm_forwards":sum(x["group"]=="gsm" for x in plan["cases"]),
                           "donor_gsm_input_tokens":sum(len(x["ids"]) for x in plan["cases"] if x["group"]=="gsm"),
                           "prefix_tokens_per_arm":sum(len(x["ids"]) for x in plan["cases"]),
                           "new_decode_tokens":{a:sum(r["new_after_fork"] for r in rs) for a,rs in records.items()},
                           "backward":0}}
    write_json(REPORT/"results.json",results)
    print("local",groups,"qualifies",qualifies,flush=True)
    return qualifies


def exact_dose_models(model, episode, signs):
    cumulative=sum(episode.values())
    pairs={}
    doses={}
    weight=down(model).weight
    for key in ("all", *episode):
        u=torch.nn.functional.normalize(cumulative-(episode[key] if key!="all" else 0),dim=0)
        axis,dose,ratio=make_weight(weight,u)
        ctrl,dose_ctrl,_=make_weight(weight,u,signs,dose)
        pairs[key]=(axis,ctrl)
        doses[key]={"axis":dose,"sign":dose_ctrl,"relative":abs(dose_ctrl/dose-1),"fraction_of_down_frob":ratio}
    return pairs,doses


def continued(model, decoder, tok, cases, settings, force=None):
    return replay.decode_batches(model,decoder,tok,cases,{},settings["stops"],
                                 "first_token_only" if force is not None else "clean",force or {})


def blind(plan, model, directions, tok):
    cases=plan["blind_reserved"]
    roles=("stock","axis","sign","math31")
    for role in roles:
        original=None
        if role in ("axis","sign"):
            original=down(model).weight.detach().clone()
            down(model).weight.copy_(directions["all"][ARMS.index(role)-1])
        if role=="math31":
            # The Code object can stay resident. Device headroom was audited before running.
            active=teachers.load(role)
        else:
            active=model
        with olmo_layer_rope(active),decoder_layer_rope():
            context=((max(len(x["ids"])+x["limit"] for x in cases)+63)//64)*64
            decoder=Decoder(active,batch=8,context=context)
            if not all(decoder.verify(cases[0]["ids"][:48])["top1"]):
                raise ValueError("Native autonomous cache parity failed")
            rows=continued(active,decoder,tok,cases,plan["settings"])
        write_json(RAW/f"blind_{role}.json",{"plan_sha256":sha(PLAN),"rows":rows})
        print("saved blind",role,len(rows),flush=True)
        if original is not None:
            down(model).weight.copy_(original)
        del decoder,active,original
        gc.collect()
        torch.cuda.empty_cache()
    rows={r:replay.read(RAW/f"blind_{r}.json")["rows"] for r in roles}
    out={}
    for dataset,task in (("math","gsm_diag"),("code","mbpp_diag")):
        values=np.array([[s["strict"] for s in rows[role] if s["task"]==task] for role in roles])
        p,b=bootstrap({dataset:values},*plan["bootstrap"])
        out[dataset]={"counts":dict(zip(roles,map(int,values.sum(1)),strict=True)),
                      "axis_vs_stock":paired(p[dataset][1]-p[dataset][0],b[dataset][1]-b[dataset][0]),
                      "axis_vs_sign":paired(p[dataset][1]-p[dataset][2],b[dataset][1]-b[dataset][2]),
                      "axis_vs_best_teacher":paired(p[dataset][1]-max(p[dataset][0],p[dataset][3]),
                                                    b[dataset][1]-np.maximum(b[dataset][0],b[dataset][3]))}
    write_json(REPORT/"blind.json",{"plan_sha256":sha(PLAN),"cohorts":out,
                                   "raw":{r:sha(RAW/f"blind_{r}.json") for r in roles}})
    print("blind",out,flush=True)


@torch.inference_mode()
def run():
    plan=checked()
    if (REPORT/"results.json").exists():
        raise FileExistsError(REPORT/"results.json")
    tok=Tokenizer.from_file(plan["settings"]["tokenizer"])
    cases=plan["cases"]
    fit=[x for x in cases if x["group"]=="gsm"]
    math=teachers.load("math31")
    with olmo_layer_rope(math):
        targets={x["row"]["id"]:capture(math,x) for x in fit}
    del math
    gc.collect()
    torch.cuda.empty_cache()
    print("captured Math branches",len(targets),flush=True)
    code=teachers.load("code31")
    forced, episode, stats={}, {}, {}
    with olmo_layer_rope(code),decoder_layer_rope():
        for x in cases:
            key=x["row"]["id"]
            actual,forced[key]=capture(code,x)
            stats[key]={"stock_action":forced[key],"archive_action":x["archive_code_action"]}
            if key in targets:
                target,top=targets[key]
                d=(actual-target).mean(0)
                episode[key]=torch.nn.functional.normalize(d,dim=0)
                stats[key]|={"math_action_same_prefix":top,"branch_delta_rms":float((actual-target).square().mean().sqrt()),
                             "stock_branch_rms":float(actual.square().mean().sqrt())}
        signs=(2*torch.randint(2,(down(code).out_features,),generator=torch.Generator().manual_seed(SEED))-1).to(code.device)
        alternatives,doses=exact_dose_models(code,episode,signs)
        stats["doses"]=doses
        sim=torch.stack(list(episode.values()))
        stats["direction_pair_cosine"]= (sim@sim.T).tolist()
        witness_case=next(x for x in cases if x["group"]=="math500")
        witness=cache_witness(code,witness_case,alternatives["all"][0])
        context=((max(len(x["ids"])+x["limit"]-x["split"] for x in cases)+63)//64)*64
        decoder=Decoder(code,batch=8,context=context)
        checks=decoder.verify(cases[0]["ids"][:48])
        if not all(checks["top1"]):
            raise ValueError("Natural native decode cache parity failed")
        print("physical maps and native cache verified",witness,"max dose relative",max(x["relative"] for x in doses.values()),flush=True)
        RAW.mkdir(parents=True,exist_ok=True)
        records={}
        stock_prefill=replay.prefill
        for arm in ARMS:
            def use(model,case,*args,**kwargs):
                if arm=="stock":
                    return stock_prefill(model,case,*args,**kwargs)
                uid=case["row"]["id"]
                choice=uid if uid in episode else "all"
                return restricted_prefill(model,case,alternatives[choice][ARMS.index(arm)-1],native=stock_prefill)
            with patch.object(replay,"prefill",use):
                rows=continued(code,decoder,tok,cases,plan["settings"],forced)
            if len(rows)!=len(cases) or any(r["first_token"]!=forced[r["id"]] for r in rows):
                raise ValueError("The exact same starting action failed")
            records[arm]=rows
            write_json(RAW/f"{arm}.json",{"plan_sha256":sha(PLAN),"rows":rows})
            print("saved",arm,len(rows),flush=True)
        del decoder
    if summarize(plan,records,stats,witness,checks):
        blind(plan,code,alternatives,tok)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","run"))
    args=cli.parse_args()
    (freeze if args.stage=="freeze" else run)()
