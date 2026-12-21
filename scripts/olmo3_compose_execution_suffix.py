"""Guard a five-token verified development fork using one existing BF16 readout row."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
from scipy.optimize import minimize
from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_execution_prefix_readout as original
from scripts.ifeval_run import sha, verify, write_json


core, oracle = original.core, original.oracle
REPORT = original.REPORT.with_name("physical_compression_execution_suffix_joint")
WORK = original.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
FIRST = "think-author-code-last_valid_window_ending"
SECOND = "think-author-code-overlap_with_residue_bound"
ROLE = "joint_suffix_readout"
ARCHIVE = Path("reports/weight_statistics/olmo3_fused_qk_sensitivity/fixed_weight_budget/ffn31_suffix_decision")
BASELINE = "causal_readout"
MARGIN, GUARD, MAX_NORM_RATIO = .25, .125, .08
MAX_PASSES = 10


def freeze():
    read = core.panel.read
    if LOCK.exists():
        stored = read(LOCK)
        for path,h in stored["pins"].items():
            verify(Path(path),h)
        return stored
    old_spec = original.REPORT / f"{BASELINE}.json"
    execution = original.REPORT / "execution_protocol.json"
    original_plan = read(execution)
    root_readout = read(original.LOCK)
    source = read(old_spec)
    original_raw = original.WORK / f"{BASELINE}_dev_code.json"
    original_receipt = original.REPORT / f"{BASELINE}_dev_code_completion.json"
    raw_receipt = read(original_receipt)
    verify(execution, raw_receipt["protocol_sha256"])
    verify(original_raw, raw_receipt["raw_sha256"])
    verify(original.LOCK, source["protocol_sha256"])
    old = read(original_raw)["rows"]
    cases = original_plan["cases"]["dev_code"]
    delta_protocol, scout = ARCHIVE / "protocol.json", ARCHIVE / "scout.json"
    delta = read(delta_protocol)
    evidence = read(scout)
    verify(delta_protocol, evidence["protocol_sha256"])
    delta_raw, = [Path(p) for p,h in delta["pins"].items() if h == delta["source_raw_sha256"]]
    verify(delta_raw,delta["source_raw_sha256"])
    alt = delta["prospective_semantic_actuators"]["explicit_offset"]
    tested = evidence["tested"]["explicit_offset"]
    old_by_id = {x["id"]:x for x in old}
    wanted = alt["verified_fragment_ids"]
    pivot = len(alt["archived_common_tokens"])
    first = root_readout["wins"][FIRST]
    original_first = old_by_id[FIRST]
    delta_row = next(q for q in read(delta_raw)["rows"] if q["id"] == SECOND)
    if (len(cases) != 16 or [q["id"] for q in cases] != [q["id"] for q in old] or len(wanted) != 5 or
            not tested["viable"] or not tested["actual_forced_suffix"]["strict"] or
            delta_row["tokens"][:pivot+1] != alt["archived_common_tokens"]+alt["original_one_action"] or
            old_by_id[SECOND]["tokens"][:pivot+1] != delta_row["tokens"][:pivot+1] or
            old_by_id[SECOND]["strict"] or not original_first["strict"] or
            original_first["tokens"][:first["first_different"]+1] != first["branch_words"] or
            source["parameters"] != 6_933_386_752 or wanted[0] in source["changed_readout_rows"]):
        raise ValueError("Pinned old code, current parent, or the verified longer alternative changed")
    sources = (Path(__file__), Path(original.__file__), execution, original.LOCK, old_spec, original_raw,
               original_receipt, delta_protocol, delta_raw, scout, Path("src/drydistill/olmo_rope.py"),
               Path("src/drydistill/code_test.py"),Path("src/drydistill/_isolated_python.py"))
    plan={"pins":{str(p):sha(p) for p in sources},"model":source,"cases":cases,"batch":original_plan["batch"],
          "stops":original_plan["stops"],"cap":original_plan["caps"]["dev_code"],
          "first":{"id":FIRST,"position":first["first_different"],"desired":first["branch_words"][-1]},
          "second":{"id":SECOND,"prefix":alt["archived_common_tokens"],"desired":wanted,
                    "original_action":alt["original_one_action"][0],"source_margin":tested["forced_marks"][0]["margin"]},
          "edited_row":wanted[0],"compressed_parameters":source["parameters"],"margin":MARGIN,"guard":GUARD,
          "maximum_row_relative_frobenius":MAX_NORM_RATIO,"active_set_max_passes":MAX_PASSES,
          "descent":"Minimum physical perturbation of one existing output row. Capture the five-action exact "
                    "native left-padded cached path and all baseline old16 decisions, preserving the old indentation "
                    "decision and the target's original prefix. Require full-vocabulary BF16 argmax and guarded "
                    "margins on these exact states. Add violated same-state constraints after each rounded write.",
          "final":"Strict reload physical artifact. Run both arms from identical unmodified old16 prompts; "
                  "score actual isolated execution and natural EOS. No other panel, prompt intervention or tuning."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    write_json(LOCK,plan)
    return plan


@dataclass
class Decision:
    frame: int
    slot: int
    case: str
    step: int
    desired: int
    row: int
    opponent: int
    base_action: int
    base_margin: float
    floor: float
    change_margin: float
    kind: str


class Tape(LogitsProcessor):
    def __init__(self, cases, width, plan, save_frames, branch=False):
        self.cases,self.width,self.plan,self.frames,self.branch=cases,width,plan,save_frames,branch
        self.state=None
        self.decisions=[]
        self.finished=set()

    def tap(self, _module, args, output):
        self.state=args[0].detach()
        if self.state.ndim!=3 or self.state.shape[1]!=1 or output.shape[:2]!=self.state.shape[:2]:
            raise ValueError("Expected the exact B8 single-query output projection used by HF generation")

    def __call__(self, input_ids, scores):
        if self.state is None:
            raise ValueError("No native readout feature was captured for a greedy decision")
        step=input_ids.shape[1]-self.width
        alt=self.plan["second"]
        edit=self.plan["edited_row"]
        pivot=len(alt["prefix"])
        where=[]
        tops=scores.topk(2,dim=1).indices.tolist()
        actions=scores.argmax(dim=-1).tolist()
        force_slot=None
        for slot,q in enumerate(self.cases):
            if slot in self.finished:
                continue
            key=q["id"]
            if self.branch:
                loc=step-pivot
                if key!=alt["id"] or not 0<=loc<len(alt["desired"]):
                    continue
                expected=alt["prefix"]+alt["desired"][:loc]
                if input_ids[slot,self.width:].tolist()!=expected or (loc==0 and actions[slot]!=alt["original_action"]):
                    raise ValueError("Composition did not reproduce the archived exact five-token path entrance")
                desired=alt["desired"][loc]
                force_slot=slot
                label="suffix"
            else:
                if key==alt["id"] and step>=pivot:
                    continue
                desired=actions[slot]
                first=self.plan["first"]
                label="indent" if key==first["id"] and step==first["position"] else "old_guard"
                if label=="indent" and desired!=first["desired"]:
                    raise ValueError("Existing causal indentation did not survive in the starting physical artifact")
            row=scores[slot]
            # Ties are checked in native argmax order rather than topk ordering.
            rival=next(t for t in tops[slot] if t!=desired)
            native_margin=float(row[desired]-row[rival])
            change_margin=native_margin if desired==edit else float(row[desired]-row[edit])
            floor=self.plan["margin"] if label=="suffix" and step==pivot else min(
                self.plan["margin"] if label=="indent" else self.plan["guard"], max(0,native_margin))
            where.append(Decision(len(self.frames),slot,key,step,desired,edit,rival,actions[slot],native_margin,
                                  floor,change_margin,label))
            if not self.branch and actions[slot] in self.plan["stops"]:
                self.finished.add(slot)
        if where:
            self.frames.append(self.state.detach().cpu())
            self.decisions.extend(where)
        self.state=None
        if force_slot is None:
            return scores
        target=alt["desired"][step-pivot]
        forced=scores.clone()
        forced[force_slot].fill_(-torch.inf)
        forced[force_slot,target]=scores[force_slot,target]
        return forced


def generate(model,tok,plan,observe=False,branch=False):
    all_cases=plan["cases"]
    frames,decisions,results=[],[],[]
    pad=model.config.pad_token_id
    params=GenerationConfig(max_new_tokens=plan["cap"],do_sample=False,pad_token_id=pad,
                            eos_token_id=plan["stops"],use_cache=True)
    with olmo_layer_rope(model):
        for start in range(0,len(all_cases),plan["batch"]):
            group=all_cases[start:start+plan["batch"]]
            if branch and plan["second"]["id"] not in {x["id"] for x in group}:
                continue
            width=max(len(q["input_ids"]) for q in group)
            ids,masks=[],[]
            for q in group:
                native=tok.encode(q["prompt"],add_special_tokens=False).ids
                if native!=q["input_ids"]:
                    raise ValueError("The frozen original tokenizer IDs changed")
                left=width-len(native)
                ids.append([pad]*left+native)
                masks.append([0]*left+[1]*len(native))
            ids=torch.tensor(ids,device=model.device)
            attn=torch.tensor(masks,device=model.device)
            tape=None
            with ExitStack() as hooks:
                if observe:
                    tape=Tape(group,width,plan,frames,branch)
                    hooks.callback(model.lm_head.register_forward_hook(tape.tap).remove)
                words=model.generate(input_ids=ids,attention_mask=attn,generation_config=params,
                                     logits_processor=LogitsProcessorList([tape] if tape is not None else []))
            if not torch.equal(words[:,:width],ids):
                raise ValueError("Prompt changed in the canonical native batch")
            for q, suffix in zip(group,words[:,width:].tolist(),strict=True):
                stop=next((j for j,t in enumerate(suffix) if t in plan["stops"]),None)
                tokens=suffix[:stop]
                finish="eos" if stop is not None else "length"
                passed,detail=core.panel.program_score(q,tok.decode(tokens,skip_special_tokens=False))
                results.append({"id":q["id"],"tokens": tokens,"finish":finish,"score":detail,
                                "correct":passed,"strict":passed and finish=="eos"})
            if tape is not None:
                decisions.extend(tape.decisions)
    return results,frames,decisions


def minimum_delta(states,rhs):
    gram=states@states.T
    jitter=np.diag(np.maximum(np.diag(gram),1e-10))*1e-7
    hessian=gram+jitter

    def dual(x):
        response=hessian@x-rhs
        return float(.5*x@(response-rhs)),response

    solution=minimize(dual,np.zeros(len(rhs)),jac=True,method="L-BFGS-B",bounds=[(0,None)]*len(rhs),
                      options={"ftol":1e-14,"gtol":1e-9,"maxiter":4000})
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError(f"The guarded minimum-norm readout solve failed: {solution.message}")
    return solution.x@states


def batch_verify(net,frames,events):
    groups={}
    for i,e in enumerate(events):
        groups.setdefault(e.frame,[]).append(i)
    result={}
    for frame,indices in groups.items():
        all_logits=net.lm_head(frames[frame].to(net.device)).float()[:,0]
        selected=torch.tensor([events[i].slot for i in indices],device=net.device)
        desired=torch.tensor([events[i].desired for i in indices],device=net.device)
        logits=all_logits[selected]
        values=logits.gather(1,desired[:,None]).flatten()
        actual=logits.argmax(-1)
        others=logits.scatter(1,desired[:,None],-torch.inf)
        top,rival=others.max(-1)
        margins=(values-top).tolist()
        for i,margin,winner,runner in zip(indices,margins,actual.tolist(),rival.tolist(),strict=True):
            result[i]={"margin":margin,"winner":winner,"rival":runner,
                       "ok":margin>=events[i].floor and winner==events[i].desired}
    return result


def fit(net,frames,events,plan):
    edited=plan["edited_row"]
    weight=net.lm_head.weight
    anchor=weight[edited].detach().clone()
    actual=anchor.cpu().float().numpy().astype(np.float64)
    corpus=np.stack([frames[e.frame][e.slot,0].float().numpy()*(1 if e.desired==edited else -1) for e in events])
    native=batch_verify(net,frames,events)
    if any(native[i]["winner"]!=e.base_action or abs(native[i]["margin"]-e.base_margin)>1e-5
           for i,e in enumerate(events)):
        raise ValueError("Recorded original logits are not exactly reproduced by the BF16 B8 head")
    active={i:e.floor-e.change_margin for i,e in enumerate(events) if e.kind in {"suffix","indent"}}
    history=[]
    for iteration in range(plan["active_set_max_passes"]):
        selected=sorted(active)
        delta=minimum_delta(corpus[selected],np.array([active[k] for k in selected]))
        proposed=torch.from_numpy(actual+delta).to(net.device,torch.bfloat16)
        realized=(proposed.float()-anchor.float()).cpu().numpy().astype(np.float64)
        ratio=float(np.linalg.norm(realized)/np.linalg.norm(actual))
        if not np.isfinite(ratio) or ratio>plan["maximum_row_relative_frobenius"]:
            raise ValueError(f"The single-row displacement exceeds the frozen small-dose cap: {ratio}")
        weight[edited].copy_(proposed)
        checked=batch_verify(net,frames,events)
        failed=[i for i,info in checked.items() if not info["ok"]]
        history.append({"pass":iteration+1,"active":len(active),"violations":len(failed),
                        "row_relative_frobenius":ratio,"violations_by_kind":{
                            k:sum(events[i].kind==k for i in failed) for k in ("suffix","indent","old_guard")}})
        print("full-vocabulary BF16 active set",history[-1],flush=True)
        if not failed:
            metrics={"protocol_sha256":sha(LOCK),"old_guard_decisions":sum(e.kind=="old_guard" for e in events),
                     "old_indent_decisions":sum(e.kind=="indent" for e in events),"passes":history,
                     "changed_coordinates":int((anchor.view(torch.int16)!=proposed.view(torch.int16)).sum()),
                     "decisions":[e.__dict__|{"original":native[i],"written":checked[i]} for i,e in enumerate(events)
                                  if e.kind in {"suffix","indent"}]}
            return proposed.detach().cpu().clone(), metrics
        for i in failed:
            e=events[i]
            if e.desired!=edited and checked[i]["rival"]!=edited:
                raise ValueError("A fixed rival violated the protected floor independently of the edited row")
            deficit=max(0.,e.floor-checked[i]["margin"])
            now=float(corpus[i]@realized)
            bound=now+deficit+.125
            active[i]=max(active.get(i,-np.inf),bound)
    raise ValueError("The frozen BF16 active-set budget could not certify the readout proposal")


def write_model(plan,row):
    start=Path(plan["model"]["path"])
    state=load_file(start/"model.safetensors")
    parents=[load_file(start/n) for n in core.AUX]
    state[original.READOUT][plan["edited_row"]].copy_(row)
    metadata={"changed_tensors":[original.READOUT],"changed_readout_rows":[plan["edited_row"]],
              "fit_sha256":sha(REPORT/"joint_constraints.json"),"parent_manifest_sha256":sha(original.REPORT/f"{BASELINE}.json"),
              "construction":"five real cache states and original development guards; no gradients"}
    with patch.multiple(core,REPORT=REPORT,WORK=WORK,LOCK=LOCK):
        core.record_package(ROLE,state,parents,core.panel.read(start/"config.json"),
                            core.panel.read(start/"mapping.json"),start,metadata,plan)


def report(plan,old,new):
    if [r["id"] for r in old]!=[r["id"] for r in new] or len(old)!=16:
        raise ValueError("Missing or reordered physical endpoints")
    pairs={a["id"]:{k:{j:v[j] for j in ("finish","correct","strict","score")} for k,v in
                    (("before",a),("after",b))}|{"exact_same_output":(a["tokens"],a["finish"])==(b["tokens"],b["finish"])}
           for a,b in zip(old,new,strict=True)}
    totals={}
    for group, subset in (("all",pairs),("remaining14",{k:v for k,v in pairs.items() if k not in (FIRST,SECOND)})):
        totals[group]={"before":sum(x["before"]["strict"] for x in subset.values()),
                       "after":sum(x["after"]["strict"] for x in subset.values()),
                       "wins":[k for k,x in subset.items() if x["after"]["strict"] and not x["before"]["strict"]],
                       "losses":[k for k,x in subset.items() if x["before"]["strict"] and not x["after"]["strict"]],
                       "unchanged_sequences":sum(x["exact_same_output"] for x in subset.values())}
    current={r["id"]:r for r in new}
    two={k:pairs[k] for k in (FIRST,SECOND)}
    i=plan["first"]["position"]
    two[FIRST]["free_indentation"]=current[FIRST]["tokens"][i:i+1]==[plan["first"]["desired"]]
    b=plan["second"]["prefix"]+plan["second"]["desired"]
    two[SECOND]["free_five_token_branch"]=current[SECOND]["tokens"][:len(b)]==b
    write_json(REPORT/"paired_old16.json",{"protocol_sha256":sha(LOCK),"counts":totals,"fitted_cases":two,
                                          "records":pairs,"source_raw":{k:sha(WORK/f"{k}.json") for k in (BASELINE,ROLE)}})
    print("Physical old16 paired",totals,two,flush=True)


@torch.inference_mode()
def run(plan,device):
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    tok=Tokenizer.from_file(str(Path(plan["model"]["path"])/"tokenizer.json"))
    if not (REPORT/f"{ROLE}.json").exists():
        model=oracle.parent.open_model(plan["model"],device)
        print("Starting physical causal readout loaded on GPU5",flush=True)
        old,frames,base_events=generate(model,tok,plan,observe=True)
        write_json(WORK/f"{BASELINE}.json",{"protocol_sha256":sha(LOCK),"rows":old})
        forced,branch_frames,events=generate(model,tok,plan,observe=True,branch=True)
        repaired=next(q for q in forced if q["id"]==SECOND)
        if not repaired["strict"] or len(events)!=5 or any(e.desired!=e.base_action for e in events[1:]):
            raise ValueError("Five-token controlled replay does not establish a one-blocker strict passing branch")
        positions=[e.__dict__ for e in events]
        write_json(REPORT/"five_token_probe.json",{"protocol_sha256":sha(LOCK),"strict_after_release":True,
                                                    "generation_tokens":len(repaired["tokens"]),"decisions":positions})
        print("Root readout reproduces five-token suffix",positions,flush=True)
        for e in events:
            e.frame+=len(frames)
        proposed,stats=fit(model,frames+branch_frames,base_events+events,plan)
        write_json(REPORT/"joint_constraints.json",stats)
        del model,frames,branch_frames
        gc.collect()
        torch.cuda.empty_cache()
        write_model(plan,proposed)
    spec=core.panel.read(REPORT/f"{ROLE}.json")
    verify(LOCK,spec["protocol_sha256"])
    verify(REPORT/"joint_constraints.json",spec["fit_sha256"])
    if spec["parameters"]!=plan["compressed_parameters"] or spec["changed_readout_rows"]!=[plan["edited_row"]]:
        raise ValueError("Physical model violates the same-budget single-row scope")
    model=oracle.parent.open_model(spec,device)
    new,_,_=generate(model,tok,plan)
    write_json(WORK/f"{ROLE}.json",{"protocol_sha256":sha(LOCK),"rows":new})
    report(plan,core.panel.read(WORK/f"{BASELINE}.json")["rows"],new)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    plan=freeze()
    with (core.panel.WORK.parent/"cuda5.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(plan,torch.device("cuda:5"))
