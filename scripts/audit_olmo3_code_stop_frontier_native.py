"""Measure native close/EOS competition in matched old code training contexts."""

from pathlib import Path
from collections import Counter
import re

import torch
from transformers import GenerationConfig, LogitsProcessor

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_code_stop_frontier as scan
from scripts.ifeval_run import sha, verify, write_json


prior, graft = scan.prior, scan.graft
LOCK, OUT = (scan.REPORT / name for name in ("native_protocol.json", "native_outcome.json"))
FENCE_TEXT = re.compile(r"\A[ \t\r\n]*"+scan.FENCE+r"[ \t\r\n]*\Z")


def freeze():
    if LOCK.exists():
        return prior.pinned(LOCK)
    previous = scan.freeze()
    source = graft.WORK / "joint_free.json"
    verify(source, prior.pinned(graft.FREE)["raw_sha256"])
    old = {row["id"]:row for row in prior.READ(source)["B4"]}
    tokenizer = scan.Tokenizer.from_file(previous["tokenizer"])
    items = []
    for group in previous["cohorts"]["current_registered"]:
        if len(group["cases"]) != 4:
            continue
        for lane, case in enumerate(group["cases"]):
            if case["id"] not in group["screen"]:
                continue
            row = old[case["id"]]
            if row["finish"]!="eos":
                continue
            text = tokenizer.decode(row["tokens"],skip_special_tokens=False)
            bounds = scan.first_standalone_fence(text)
            if not bounds or text[bounds[-1]:].strip():
                continue
            passed, verdict = scan.source_score(case,text[bounds[0]:bounds[1]])
            if passed!=row["strict"] or verdict=="syntax":
                continue
            items.append({"case":case,"group":group["cases"],"lane":lane,"tokens":row["tokens"],
                          "terminal":row["terminal"],"strict":row["strict"],"historical_score":verdict})
    failed = [r for r in items if not r["strict"]]
    available = [r for r in items if r["strict"]]
    pairs = []
    for negative in failed:
        control = min(available,key=lambda r:(abs(len(r["tokens"])-len(negative["tokens"])),
                                              r["case"]["id"]))
        available.remove(control)
        pairs.append({"wrong":negative,"correct":control})
    fence_ids = sorted(i for t,i in tokenizer.get_vocab().items()
                       if scan.FENCE in t and FENCE_TEXT.fullmatch(tokenizer.decode([i],skip_special_tokens=False)))
    pins = (Path(__file__),Path(scan.__file__),scan.LOCK,source,graft.MODEL,graft.FREE,graft.RELOAD)
    plan = previous | {"pins":{str(path):sha(path) for path in pins},"pairs":pairs,"fence_ids":fence_ids,
                       "negative_policy":"All archive B4 complete-fence wrong programs with native EOS and exact "
                                         "constitutional B4 geometry. Match without replacement to correct programs "
                                         "of closest native path length, stable case id for ties. Mirror in true B1. "
                                         "Only close an existing semantic pass with a competitive delimiter, or "
                                         "temporarily disallow EOS after a wrong native complete code block using the "
                                         "actual competitive nonterminal winner. Force once then release. Include "
                                         "matched correct continuations where admissible and never force EOS."}
    if not pairs or not fence_ids:
        raise ValueError("No eligible complete native fence pairs or atomic fence token")
    write_json(LOCK,plan)
    print("frozen native pairs",[(r["wrong"]["case"]["id"],r["correct"]["case"]["id"]) for r in pairs],
          "fence IDs",fence_ids,flush=True)
    return plan


def competition(scores, target, native):
    margin = float(scores[native].float()-scores[target].float())
    rank = 1+int((scores>scores[target]).sum())+int((scores[:target]==scores[target]).sum())
    return {"native":native,"target":target,"rank":rank,"gap":margin,
            "native_logit":float(scores[native]),"target_logit":float(scores[target])}


class Probe(LogitsProcessor):
    def __init__(self, tokenizer, plan, lens, width, requested, intervention=None):
        self.tokenizer, self.plan, self.lens, self.width = tokenizer,plan,lens,width
        self.requested, self.intervention = requested,intervention
        self.records = {lane:[] for lane in requested}
        self.hit = None
        self.stopped = set()

    def __call__(self, ids, scores):
        if self.intervention is not None:
            lane,event = self.intervention
            offset = ids.shape[-1]-self.width
            if offset!=event["offset"]:
                return scores
            row = scores[lane]
            native = int(row.argmax())
            actual = competition(row,event["target"],native)
            prefix = ids[lane,self.width:].tolist()
            if (prefix!=event["prefix"] or native!=event["native"] or
                    actual["gap"]>self.plan["maximum_margin"] or actual["rank"]>self.plan["maximum_rank"]):
                return scores
            adjusted = scores.clone()
            adjusted[lane].fill_(-torch.inf)
            adjusted[lane,event["target"]] = row[event["target"]]
            self.hit = actual
            return adjusted
        for lane in self.requested:
            if lane in self.stopped:
                continue
            row = scores[lane]
            native = int(row.argmax())
            if native in self.plan["stops"]:
                self.stopped.add(lane)
                best = row.clone()
                best[self.plan["stops"]] = -torch.inf
                target = int(best.argmax())
                prefix = ids[lane,self.width:].tolist()
                text = self.tokenizer.decode(prefix,skip_special_tokens=False)
                bounds = scan.first_standalone_fence(text)
                valid_frame = bounds is not None and not text[bounds[-1]:].strip()
                self.records[lane].append(competition(row,target,native) | {
                    "mode":"native_eos","offset":len(prefix),"prefix":prefix,"complete_frame":valid_frame,
                    "continuation_text":self.tokenizer.decode([target],skip_special_tokens=False)})
                continue
            fences = self.plan["fence_ids"]
            chosen = min(fences,key=lambda i:(-float(row[i]),i))
            gap = float(row[native].float()-row[chosen].float())
            if gap>self.plan["maximum_margin"]:
                continue
            event = competition(row,chosen,native)
            if event["rank"]>self.plan["maximum_rank"]:
                continue
            prefix = ids[lane,self.width:].tolist()
            text = self.tokenizer.decode(prefix,skip_special_tokens=False)
            if scan.first_standalone_fence(text) is not None:
                continue
            extended = self.tokenizer.decode(prefix+[chosen],skip_special_tokens=False)
            bounds = scan.first_standalone_fence(extended)
            if bounds and not extended[bounds[-1]:].strip():
                self.records[lane].append(event | {"mode":"fence","offset":len(prefix),"prefix":prefix,
                                                    "code":extended[bounds[0]:bounds[1]]})
        return scores


def generate(net, tokenizer, plan, group, lanes, intervention=None):
    inputs = [r["input_ids"] for r in group]
    width = max(map(len,inputs))
    pad = net.config.pad_token_id
    padded = [[pad]*(width-len(row))+row for row in inputs]
    masks = [[0]*(width-len(row))+[1]*len(row) for row in inputs]
    settings = GenerationConfig(max_new_tokens=plan["cap"],do_sample=False,pad_token_id=pad,
                                eos_token_id=plan["stops"],use_cache=True)
    proc = Probe(tokenizer,plan,list(map(len,inputs)),width,lanes,intervention)
    with olmo_layer_rope(net):
        result = net.generate(input_ids=torch.tensor(padded,device=net.device),
                              attention_mask=torch.tensor(masks,device=net.device),generation_config=settings,
                              logits_processor=[proc]).tolist()
    if any(row[:width]!=src for row,src in zip(result,padded,strict=True)):
        raise ValueError("Prompt geometry changed")
    scores = {lane:prior.OLD.score(group[lane],tokenizer,inputs[lane],result[lane][width:],set(plan["stops"]))
              for lane in lanes}
    return scores, proc.records, proc.hit


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        return prior.pinned(OUT)
    observed = []
    selected = [item | {"pair":j,"side":side} for j,pair in enumerate(plan["pairs"]) for side,item in pair.items()]
    with prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tokenizer = prior.model({"models":{graft.ROLE:plan["model"]}},graft.ROLE,device)
        for shape in (4,1):
            gathered = {}
            for spec in selected:
                group = spec["group"] if shape==4 else [spec["case"]]
                lane = spec["lane"] if shape==4 else 0
                key = tuple(case["id"] for case in group)
                gathered.setdefault(key,{"group":group,"lanes":{}})["lanes"][lane] = spec
            for block in gathered.values():
                group, specs = block["group"], block["lanes"]
                natural, records, _ = generate(net,tokenizer,plan,group,list(specs))
                for lane, spec in specs.items():
                    case = spec["case"]
                    baseline = natural[lane]
                    events = records[lane]
                    chosen = []
                    for item in events:
                        if item["mode"]=="fence":
                            item["strict_code"],item["code_score"] = scan.source_score(case,item.pop("code"))
                            item["theoretical_saving_before_eos"] = len(baseline["tokens"])-item["offset"]-1
                            qualifies = (item["target"]!=item["native"] and item["strict_code"] and
                                         item["theoretical_saving_before_eos"]>=plan["minimum_saving"])
                            if qualifies and not any(e["mode"]=="fence" for e in chosen):
                                chosen.append(item)
                        elif (item["complete_frame"] and item["gap"]<=plan["maximum_margin"] and
                              item["rank"]<=plan["maximum_rank"]):
                            chosen.append(item)
                    releases = []
                    for event in chosen:
                        scores,_,actual = generate(net,tokenizer,plan,group,[lane],(lane,event))
                        current = scores[lane]
                        before = len(baseline["tokens"])+int(baseline["terminal"] is not None)
                        after = len(current["tokens"])+int(current["terminal"] is not None)
                        releases.append({"mode":event["mode"],"event":event,"exact_prefix_matched":actual is not None,
                                         "real_new_strict":actual is not None and current["strict"] and not baseline["strict"],
                                         "real_strict_saving":actual is not None and current["strict"]
                                         and before-after>=plan["minimum_saving"],"saved":before-after,"release":current})
                    row = {"id":case["id"],"archived_strict":spec["strict"],"side":spec["side"],"pair":spec["pair"],
                           "shape":shape,"batch":[q["id"] for q in group],"input_ids":case["input_ids"],
                           "archived_exact":baseline["tokens"]==spec["tokens"] and baseline["terminal"]==spec["terminal"],
                           "baseline":baseline,"events":events,"releases":releases}
                    observed.append(row)
                    print(case["id"],shape,"strict",baseline["strict"],"n",len(baseline["tokens"]),
                          "EOS gaps",[event["gap"] for event in events if event["mode"]=="native_eos"],
                          "pre-fence",len([x for x in events if x["mode"]=="fence"]),
                          "releases",[(x["mode"],x["real_new_strict"],x["saved"]) for x in releases],flush=True)
                summary = Counter((r["shape"],r["archived_strict"],r["baseline"]["strict"]) for r in observed)
                write_json(OUT,{"pins":{str(LOCK):sha(LOCK)},"rows":observed,"counts":{str(k):v for k,v in summary.items()}})
    return prior.pinned(OUT)


if __name__=="__main__":
    run(freeze())
