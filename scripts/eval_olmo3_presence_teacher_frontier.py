"""Screen teacher transitions after the student's exact emitted code header."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_archive_prefix_bridge as reuse
from scripts import eval_olmo3_cross_shape_public_mbpp as scoring
from scripts import olmo3_presence_transfer_calibration as adapt
from scripts import olmo3_presence_transfer_holdout as challenge
from scripts.ifeval_run import sha, verify, write_json


graft, prior, source = reuse.graft, reuse.prior, reuse.reciprocal
REPORT, WORK = graft.REPORT / "presence_teacher_transfer", graft.WORK / "presence_teacher_transfer"
LOCK, BASE, TEACHER, RELEASE = (REPORT / f"{name}.json" for name in (
    "protocol","adapt_native_receipt","adapt_teacher_receipt","adapt_release_receipt"))
CAL, HOLD = (WORK / name for name in ("adapt_cases.json","sealed_holdout_cases.json"))
GPU, CAP, DOSES = 4, 512, (1,2,4)
MAX_RANK, MAX_GAP = 8, 3.0
DONORS = ("think","code31")
FENCE = chr(96)*3


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+",text.casefold()))


def freeze():
    if LOCK.exists():
        data = prior.pinned(LOCK)
        for path in (CAL,HOLD):
            verify(path,data["case_files"][str(path)])
        return data
    original = prior.pinned(source.LOCK)
    earlier = prior.pinned(graft.archive.LOCK)
    existing = [*earlier["cases"],*[row for split in original["cases"].values() for row in split]]
    names = {row["function"] for row in existing if "function" in row}
    questions = {normalize(row["question"]) for row in existing if "question" in row}
    ids = {row["id"] for row in existing}
    spec = prior.READ(graft.MODEL)
    fit = prior.pinned(graft.FIT)
    verify(graft.MODEL,fit["pins"][str(graft.MODEL)])
    if not prior.pinned(graft.FREE)["ready_for_public"]:
        raise ValueError("The exact physical receiver must have passed its existing archive gate")
    tokenizer = Path(spec["path"])/"tokenizer.json"
    verify(tokenizer,spec["files"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(tokenizer))
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    sets, references = {}, {}
    for path, fixture, distribution in (
            (CAL,adapt.panel(),{"presence":12,"structural":4}),
            (HOLD,list(challenge.cases()),{"presence":12,"structural":8})):
        if Counter(row["stratum"] for row in fixture)!=distribution:
            raise ValueError("Unexpected calibration or prospective stratum distribution")
        cases = []
        for record in fixture:
            row = {k:v for k,v in record.items() if k!="oracle"}
            q = normalize(row["question"])
            if row["id"] in ids or row["function"] in names or q in questions:
                raise ValueError(f"Calibration, prospective, or prior program overlap at {row['id']}")
            if not scoring.source.panel.program_score(row,FENCE+"python\n"+record["oracle"]+"\n"+FENCE)[0]:
                raise ValueError(f"Reference did not pass real isolated scoring for {row['id']}")
            ids.add(row["id"])
            names.add(row["function"])
            questions.add(q)
            prompt = source.prior.code_prompt(row)
            cases.append(row | {"prompt":prompt,"input_ids":tok.encode(prompt,add_special_tokens=False).ids})
            references[row["id"]] = sha256(record["oracle"].encode()).hexdigest()
        if len({tuple(r["input_ids"]) for r in cases})!=len(cases) or len(cases)%4:
            raise ValueError("Each calibration and prospective prompt group needs four distinct lanes")
        scoring.source.fixed.reserved.write_private(path,cases)
        sets[str(path)] = sha(path)
    deps = (Path(__file__),Path(adapt.__file__),Path(challenge.__file__),Path(source.__file__),
            Path(prior.__file__),source.LOCK,graft.archive.LOCK,graft.MODEL,graft.FIT,graft.FREE,
            tokenizer,Path("src/drydistill/code_test.py"),Path("src/drydistill/_isolated_python.py"))
    plan = {"pins":{str(path):sha(path) for path in deps},"case_files":sets,"reference_oracles":references,
            "model":spec,"teachers":list(DONORS),"gpu":GPU,"cap":CAP,"stops":original["stops"],
            "doses":list(DOSES),"max_rank":MAX_RANK,"max_gap":MAX_GAP,"maximum_b1_failed":8,
            "maximum_release_programs":6,"minimum_distinct_strict_supports_to_fit":2,
            "scope":"Sixteen author calibration programs plus twenty independently authored prospective programs. "
                    "Freeze both rosters, exact evaluation, and interventions before decoding. Match native left padded "
                    "calibration B4 and true B1. A full teacher receives the exact prefix the student already emitted "
                    "through its function declaration, via the same cached greedy loop. Force no teacher body tokens. "
                    "Test direct release only when teacher's remaining natural output passed execution and EOS, "
                    "and the receiver naturally failed in both shapes. At most four genuinely different close-ranked "
                    "donor actions. Then fully free. Never force EOS. Prospective outcomes cannot enter fit or choose "
                    "a teacher, a dose, a threshold, or a parent."}
    write_json(LOCK,plan)
    return plan


def words(row):
    return row["tokens"]+([] if row["terminal"] is None else [row["terminal"]])


def publish(path, data):
    raw = WORK / path.name
    scoring.source.fixed.reserved.write_private(raw,data)
    report = {"pins":{str(LOCK):sha(LOCK)},"raw":str(raw),"raw_sha256":sha(raw)}
    write_json(path,report)
    return data


def saved(path):
    receipt = prior.pinned(path)
    verify(Path(receipt["raw"]),receipt["raw_sha256"])
    return prior.READ(receipt["raw"])


def body_anchor(tokenizer, case, tokens):
    code_header = re.compile(r"(?m)^def[ \t]+"+re.escape(case["function"])+r"\([^\r\n]*\):[ \t]*\r?\n")
    rendered = tokenizer.decode(tokens,skip_special_tokens=False)
    match = code_header.search(rendered)
    if match is None:
        return None
    for offset in range(1,len(tokens)):
        beginning = tokenizer.decode(tokens[:offset],skip_special_tokens=False)
        if len(beginning)>=match.end() and not beginning[match.end():].strip():
            return tokens[:offset]
        if len(beginning)>match.end():
            return None
    return None


class Continue(LogitsProcessor):
    def __init__(self, plan, width, anchors, receiver=None):
        self.plan,self.width,self.anchors,self.receiver = plan,width,anchors,receiver
        self.actions,self.blocker,self.released = [],None,False

    def __call__(self, input_ids, scores):
        offset = input_ids.shape[-1]-self.width
        if self.receiver is None:
            for lane,anchor in self.anchors.items():
                if offset<len(anchor):
                    if input_ids[lane,self.width:].tolist()!=anchor[:offset]:
                        raise ValueError("Teacher did not receive the byte-exact native header")
                    desired = anchor[offset]
                    scores[lane].fill_(-torch.inf)
                    scores[lane,desired] = 0.
            return scores
        lane, native_prefix, suffix, budget = self.receiver
        if offset<len(native_prefix) or self.released:
            return scores
        index = offset-len(native_prefix)
        if (len(self.actions)>=budget or index>=len(suffix) or suffix[index] in self.plan["stops"]):
            self.released = True
            return scores
        if input_ids[lane,self.width:].tolist()!=native_prefix+suffix[:index]:
            self.released = True
            self.blocker = {"offset":offset,"reason":"native_prefix_mismatch"}
            return scores
        row = scores[lane]
        natural,desired = int(row.argmax()),suffix[index]
        if natural==desired:
            return scores
        rank = 1+int((row>row[desired]).sum())+int((row[:desired]==row[desired]).sum())
        gap = float(row[natural].float()-row[desired].float())
        state = {"offset":offset,"native":natural,"target":desired,"rank":rank,"gap":gap,
                 "native_logit":float(row[natural]),"teacher_logit":float(row[desired])}
        if rank>self.plan["max_rank"] or gap>self.plan["max_gap"]:
            self.blocker = state
            self.released = True
            return scores
        self.actions.append(state)
        adjusted = scores.clone()
        adjusted[lane].fill_(-torch.inf)
        adjusted[lane,desired] = row[desired]
        return adjusted


def generate(net, tok, plan, group, anchors=None, intervention=None, scored=None):
    prompt = [row["input_ids"] for row in group]
    width = max(map(len,prompt))
    pad = net.config.pad_token_id
    padded = [[pad]*(width-len(row))+row for row in prompt]
    mask = [[0]*(width-len(row))+[1]*len(row) for row in prompt]
    settings = GenerationConfig(max_new_tokens=plan["cap"],do_sample=False,pad_token_id=pad,
                                eos_token_id=plan["stops"],use_cache=True)
    processor = Continue(plan,width,anchors or {},intervention)
    with olmo_layer_rope(net):
        labels = net.generate(input_ids=torch.tensor(padded,device=net.device),
                              attention_mask=torch.tensor(mask,device=net.device),generation_config=settings,
                              logits_processor=[processor]).tolist()
    if any(ids[:width]!=expected for ids,expected in zip(labels,padded,strict=True)):
        raise ValueError("Native generation altered the prompt")
    which = range(len(group)) if scored is None else scored
    result = {i:prior.OLD.score(group[i],tok,prompt[i],labels[i][width:],set(plan["stops"])) for i in which}
    for lane,header in (anchors or {}).items():
        if labels[lane][width:width+len(header)]!=header:
            raise ValueError("Native teacher output differs before the function body")
    return result,processor


def case_groups():
    cases = prior.READ(CAL)
    return [cases[i:i+4] for i in range(0,len(cases),4)]


@torch.inference_mode()
def base(plan, device):
    if BASE.exists():
        return saved(BASE)
    net,tok = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
    all_b4,b1 = [],[]
    groups = case_groups()
    for group in groups:
        rows,_ = generate(net,tok,plan,group)
        all_b4.extend(rows.values())
        print("calibration native B4",len(all_b4),"strict",sum(r["strict"] for r in all_b4),flush=True)
    natural = {row["id"]:row for row in all_b4}
    failed = [case for group in groups for case in group if case["stratum"]=="presence"
              and not natural[case["id"]]["strict"]][:plan["maximum_b1_failed"]]
    for case in failed:
        rows,_ = generate(net,tok,plan,[case])
        b1.append(rows[0])
        print("calibration matched B1",case["id"],rows[0]["strict"],flush=True)
    return publish(BASE,{"b4":all_b4,"b1_failed_checks":b1})


@torch.inference_mode()
def teach(plan,device):
    if TEACHER.exists():
        return saved(TEACHER)
    collected = saved(BASE)
    b1 = {row["id"]:row for row in collected["b1_failed_checks"] if not row["strict"]}
    b4 = {row["id"]:row for row in collected["b4"]}
    body = Tokenizer.from_file(str(Path(plan["model"]["path"])/"tokenizer.json"))
    original = prior.pinned(source.LOCK)
    accepted = {}
    results = []
    for role in plan["teachers"]:
        todo = set(b1)-set(accepted)
        if not todo:
            break
        net,tok = source.open_role(original,role,device)
        for group in case_groups():
            wanted = [i for i,c in enumerate(group) if c["id"] in todo]
            if not wanted:
                continue
            anchors = {}
            skipped = []
            for lane in wanted:
                case = group[lane]
                anchor = body_anchor(body,case,b4[case["id"]]["tokens"])
                in_ids = case["input_ids"]
                if anchor is None or body.decode(in_ids+anchor,skip_special_tokens=False)!=tok.decode(
                        in_ids+anchor,skip_special_tokens=False):
                    skipped.append(case["id"])
                    continue
                anchors[lane] = anchor
            if not anchors:
                results.append({"role":role,"skipped":skipped,"rows":[]})
                continue
            teacher,_ = generate(net,tok,plan,group,anchors,scored=list(anchors))
            rows = []
            for lane,target in teacher.items():
                key = group[lane]["id"]
                shared = body.decode(words(target),skip_special_tokens=False)==tok.decode(words(target),skip_special_tokens=False)
                r = target | {"role":role,"anchor":anchors[lane],"shared_token_bytes":shared}
                rows.append(r)
                if r["strict"] and shared:
                    accepted.setdefault(key,r)
                print("teacher on exact header",role,key,len(target["tokens"]),r["strict"],shared,flush=True)
            results.append({"role":role,"skipped":skipped,"rows":rows})
        del net
        torch.cuda.empty_cache()
    return publish(TEACHER,{"qualified":accepted,"teacher_receipts":results})


@torch.inference_mode()
def release(plan,device):
    if RELEASE.exists():
        return saved(RELEASE)
    initial = saved(BASE)
    teacher = saved(TEACHER)["qualified"]
    if not teacher:
        return publish(RELEASE,{"paths":[],"trials":[],"distinct_both_shape_successes":[]})
    baseline = {1:{x["id"]:x for x in initial["b1_failed_checks"]},4:{x["id"]:x for x in initial["b4"]}}
    groups = case_groups()
    candidates = [(group,lane,case) for group in groups for lane,case in enumerate(group) if case["id"] in teacher]
    net,tok = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
    trials, paths = [],[]
    for a,b,case in candidates[:plan["maximum_release_programs"]]:
        key = case["id"]
        tokens = words(teacher[key])
        for shape, group,lane in ((4,a,b),(1,[case],0)):
            natural = baseline[shape][key]
            before = words(natural)
            fork = next((i for i,(x,y) in enumerate(zip(before,tokens)) if x!=y),None)
            if fork is None or fork<len(teacher[key]["anchor"]) or tokens[fork] in plan["stops"]:
                trials.append({"id":key,"shape":shape,"eligible":False,"fork":fork})
                continue
            for dose in plan["doses"]:
                result,proc = generate(net,tok,plan,group,intervention=(lane,before[:fork],tokens[fork:],dose),scored=[lane])
                after = result[lane]
                event = {"id":key,"shape":shape,"eligible":True,"fork":fork,"dose":dose,"actions":proc.actions,
                         "blocker":proc.blocker,"strict":after["strict"],"tokens":len(words(after))}
                trials.append(event)
                print(event,flush=True)
                if after["strict"] and proc.actions:
                    paths.append(event | {"input_ids":case["input_ids"],"batch_ids":[r["id"] for r in group],
                                          "case":case,"batch_cases":group,"native":False,"baseline":natural,
                                          "generated":words(after),"teacher":teacher[key]["role"]})
                    break
                if len(proc.actions)<dose:
                    break
    coverage = Counter(row["id"] for row in paths)
    return publish(RELEASE,{"paths":paths,"trials":trials,"distinct_both_shape_successes":[k for k,v in coverage.items() if v==2]})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","base","teacher","release","all"))
    args = cli.parse_args()
    plan = freeze()
    if args.stage=="freeze":
        print(LOCK,flush=True)
        return
    steps = {"base":base,"teacher":teach,"release":release}
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        for name,step in steps.items():
            if args.stage in (name,"all"):
                result = step(plan,device)
                print(name, {key:len(value) for key,value in result.items()},flush=True)


if __name__=="__main__":
    main()
