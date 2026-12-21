"""Predeclare and test an earlier, operation-conditioned archive branch update."""

import argparse
from pathlib import Path
import re
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from scripts import olmo3_verified_math_low_rank_branch as original
from scripts.ifeval_run import sha, verify, write_json

TRIAL, BENCH, MEMO = original.TRIAL, original.BENCH, original.memo
REPORT = TRIAL.REPORT / "verified_math_plan_branch"
WORK = TRIAL.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
RESULT = REPORT / "paired.json"
PREP = WORK / "merged_rows.safetensors"
ARCHIVE_QUOTA = 24
TERMS = {
    "+": r"add(?:ed|s|ing)?|plus|sum|total|combined|increase(?:s|d)?",
    "-": r"subtract(?:ed|s|ing)?|minus|difference|remaining|left|decrease(?:s|d)?",
    "*": r"multipl(?:y|ies|ied|ying)|times|twice|double(?:d|s)?|product|each",
    "/": r"divid(?:e|es|ed|ing)|quotient|split|average|per",
}


def plan_marks(tok,tokens,gold,stops):
    existing = {item["offset"]:item for item in original.proof_marks(tok,tokens,gold,stops)}
    text = tok.decode(tokens,skip_special_tokens=False)
    offsets = [len(tok.decode(tokens[:i],skip_special_tokens=False)) for i in range(len(tokens)+1)]
    normalized = text
    for name,symbol in MEMO.proof.ALIASES.items():
        normalized = normalized.replace(name,symbol.ljust(len(name)))
    scanned = 0
    for line in normalized.splitlines(keepends=True):
        seek = 0
        while term:=MEMO.proof.EQUATION.search(line,seek):
            seek = term.start("b")
            op = term["op"]
            try:
                a,b,c = [MEMO.proof.number(term[x]) for x in ("a","b","c")]
                if MEMO.proof.OPS[op](a,b)!=c:
                    continue
            except (ValueError,ZeroDivisionError):
                continue
            eq = [str(a),op,str(b),str(c)]
            caret = scanned+term.start("op")
            spans = [(caret,caret+1,"operator")]
            bound = scanned+term.start("a")
            look = max(0,bound-96)
            for cue in re.finditer(rf"\b(?:{TERMS[op]})\b",text[look:bound],re.IGNORECASE):
                spans.append((look+cue.start(),look+cue.end(),"operation_cue"))
            for lo,hi,kind in spans:
                for i,token in enumerate(tokens[:704]):
                    if offsets[i]<=lo<offsets[i+1]<=hi+4 and token not in stops:
                        existing[i] = {"offset":i,"token":token,"kind":kind,"equation":eq}
                        break
        scanned += len(line)
    return [x for _,x in sorted(existing.items())][:80]


def freeze():
    if LOCK.exists():
        result = BENCH.read(LOCK)
        for p,digest in result["pins"].items():
            verify(Path(p),digest)
        return result
    previous = original.freeze()
    prior_fit = BENCH.read(original.FIT)
    verify(original.LOCK,prior_fit["protocol_sha256"])
    if prior_fit["frozen_evaluation_opened"]:
        raise ValueError("The shared independent evaluation has already been accessed")
    source = BENCH.read(MEMO.SOURCE)
    raw = {r["id"]:r for r in source["rows"] if r["strict"] and r["finish"]=="eos"}
    teacher_protocol = BENCH.read(MEMO.ARCHIVE)
    verify(MEMO.ARCHIVE,source["protocol_sha256"])
    case_earlier = BENCH.read(original.earlier.LOCK)["cases"]
    watched = previous["math_fit"]+previous["math_eval"]+BENCH.read(TRIAL.LOCK)["support"]+case_earlier
    watched += [x["case"] for x in BENCH.read(MEMO.LOCK)["supports"]]
    excluded = {BENCH.gsm.rate.diag.words(q["question"]) for q in watched}
    tok = Tokenizer.from_file(str(Path(previous["receiver"]["path"])/"tokenizer.json"))
    selected = []
    group = lambda q: original.digest_order("earlier-plan-archive-new",q["id"])
    for q in sorted(teacher_protocol["cases"],key=group):
        source = raw.get(q["id"])
        if source is None or BENCH.gsm.rate.diag.words(q["question"]) in excluded:
            continue
        if str(source["answer"])!=q["gold"] or tok.encode(q["prompt"],add_special_tokens=False).ids!=q["input_ids"]:
            continue
        marks = plan_marks(tok,source["tokens"],q["gold"],previous["stops"])
        if len(marks)<4 or not any(m["kind"] in {"operator","operation_cue"} for m in marks):
            continue
        selected.append({"id":q["id"],"question":q["question"],"author_row_index":q["author_row_index"],"gold":q["gold"],
                         "input_ids":q["input_ids"],"reference_tokens":source["tokens"][:705],"marks":marks})
        if len(selected)==ARCHIVE_QUOTA:
            break
    if len(selected)!=ARCHIVE_QUOTA:
        raise ValueError(f"Source archive only gives {len(selected)} previously unselected proof-planning cases")
    fits = {str(p):sha(p) for p in (Path(__file__),original.LOCK,original.FIT,Path(original.__file__),MEMO.ARCHIVE,MEMO.SOURCE)}
    result = previous|{"pins":previous["pins"]|fits,"math_fit":selected,"max_action_gap":8.0,"weak_native_margin":0.75,
                       "fit":"Fresh archive only. Include the exact operation token and nearby congruent operation cues before "
                              "each verified teacher equation. Keep competitive source preferences plus fixed-margin reinforcement "
                              "of already native but low-margin numeric and planning actions. Fit a state-conditioned rank-8 residual "
                              "via the same exact local Jacobian and ridge; preserve existing code zero targets and seeded equal-dose "
                              "scrambled control. Do not touch the locked math evaluation or program check until matrix fit."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,result)
    print("frozen earlier-stage fit",len(selected),sum(len(q["marks"]) for q in selected),sha(LOCK),flush=True)
    return result


def prepare(net,plan):
    guards,positive = [],[]
    post = net.model.layers[plan["layer"]].post_feedforward_layernorm.weight.detach().float().cpu()
    final = net.model.norm.weight.detach().float().cpu()
    eps = net.config.rms_norm_eps
    for q in plan["math_fit"]:
        scores,features = original.branch_features(net,plan,q)
        proposals = []
        for i,mark in enumerate(q["marks"]):
            target = mark["token"]
            local = scores[i]
            other = local.clone()
            other[target] = -torch.inf
            rival = int(other.argmax())
            gap = float(local[rival]-local[target])
            if not -plan["weak_native_margin"]<gap<=plan["max_action_gap"]:
                continue
            readout = (net.lm_head.weight[target].float()-net.lm_head.weight[rival].float()).cpu()
            transfer = original.norm_backprop(readout,final,features["hidden"][i],eps)
            gradient = original.norm_backprop(transfer,post,features["raw"][i],eps)
            correction = gradient*((gap+1.0)/gradient.square().sum().clamp_min(1e-12))
            limit = plan["max_target_raw_fraction"]*features["raw"][i].norm()
            correction *= min(1.0,float(limit/correction.norm().clamp_min(1e-12)))
            meta = {"case":q["id"],"mark":i,"offset":mark["offset"],"kind":mark["kind"],"target":target,
                    "prior_rival":rival,"native_gap":gap,"genuinely_non_native":gap>0}
            proposals.append((features["z"][i],correction,meta))
        chosen = sorted(proposals,key=lambda x:(x[2]["native_gap"]<=0,x[2]["kind"] not in {"operator","operation_cue"},x[2]["offset"]))[:original.RUN_LIMIT]
        positive.extend(chosen)
        print(q["id"],"fitted",len(chosen),"divergences",sum(z[2]["genuinely_non_native"] for z in chosen),flush=True)
    for q in plan["code_fit"]:
        _,features = original.branch_features(net,plan,q)
        guards.extend(features["z"])
    return positive,guards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","run"))
    args = parser.parse_args()
    plan = freeze()
    if args.mode=="freeze":
        return
    with patch.multiple(original,REPORT=REPORT,WORK=WORK,LOCK=LOCK,FIT=FIT,RESULT=RESULT,PREP=PREP,prepare=prepare):
        with TRIAL.device_lease(3):
            net,tok = TRIAL.open_role({"models":{"student":plan["receiver"]}},"student",torch.device("cuda:3"))
            if FIT.exists():
                verify(LOCK,BENCH.read(FIT)["protocol_sha256"])
                merged = None
                if PREP.exists():
                    from safetensors.torch import load_file
                    verify(PREP,BENCH.read(FIT)["matrix_sha256"])
                    merged = load_file(PREP)
            else:
                merged = original.build(net,plan)
            if merged is not None:
                original.evaluate(net,tok,plan,merged)
        original.report(plan)


if __name__ == "__main__":
    main()
