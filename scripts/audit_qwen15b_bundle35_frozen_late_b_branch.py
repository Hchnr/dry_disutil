"""Isolate the adaptive late-B attention increment in the fixed two-swap counterfactual."""

from contextlib import ExitStack
from pathlib import Path
import csv

import torch

import audit_qwen15b_bundle35_two_swap as previous
from drydistill.eval_data import sha256
from drydistill.eval_run import save


EX=previous.ex
REPORT=EX.REPORT/"frozen_late_b_branch_diagnostic"
READOUT,DEV=EX.READOUT,EX.DEV
read=EX.read
LATE=13


def freeze():
    prior=read(previous.R/"protocol.json")
    static=[tuple(x) for x in prior["static_only"]]
    move=[tuple(x) for x in prior["sequential_only"]]
    if static!=[(1,0,25),(1,0,32)] or move!=[(11,0,4),(13,1,7)]:
        raise ValueError("Expected the fixed predecessor two swaps, no new selection")
    files=(Path(__file__),Path(previous.__file__),Path(EX.__file__),Path(READOUT.__file__),
           previous.R/"protocol.json",previous.R/"summary.json",previous.R/"original_probe_per_position.csv",
           previous.R/"fresh_blind_per_position.csv",EX.REPORT/"plan.json",EX.REPORT/"fit_schedule.json",
           EX.REPORT/"static_rank_transfer.json")
    protocol={"source_sha256":{str(f):sha256(f) for f in files},
              "scope":"Already observed original English and four fresh English texts only, no candidate selection. "
                      "A restores the fixed first layer-2 plane and deletes one layer-12 plane. B restores a different "
                      "layer-2 plane and deletes one layer-14 plane. The late effects do not overlap. The earlier "
                      "B restore is held present when toggling late-B, so at A=0 it matches the true B endpoint. "
                      "On the common A=0, B-early-present layer-14 input x0, cache native BF16 attention projection "
                      "delta-B = attention-B(x0)-attention-unablated(x0) in FP32. With A=1 feed the original, "
                      "unablated attention on its own new input x1 and add the frozen delta-B before native residual and "
                      "MLP. Only the late B branch increment is replayed. No modifications of candidate on disk.",
              "checks":"Exact common layer-14 input within each B-off/on pair; A=0 patched native attention output "
                       "and all measured BF16 vocabulary logits must exactly equal the real B endpoint. All four true endpoints "
                       "must reproduce their earlier full-vocab per-position NLL and KL on the same inputs. Measure a difference in "
                       "differences with and without frozen B; report remaining interaction without gate or promotion."}
    lock=REPORT/"protocol.json"
    REPORT.mkdir(exist_ok=True)
    if lock.exists() and read(lock)!=protocol:
        raise ValueError("Frozen late-B isolated mechanism protocol changed")
    if not lock.exists():
        save(lock,protocol)
    result=read(EX.REPORT/"static_rank_transfer.json")
    fit=read(EX.REPORT/"fit_schedule.json")
    fixed=previous.unpack(result["static_allocation"])&previous.unpack(fit["frozen_real_allocation"])
    if len(fixed)!=33:
        raise ValueError("Expected original 33 common bundles")
    return fixed,static,move


@torch.inference_mode()
def record(net,qk,mask,seqs,reference,tag,delta=None,logits=False):
    by={}
    for layer,g,k in sorted(mask):
        by.setdefault(layer,[]).append((g,k))
    for i in range(1,28):
        EX.prior.set_layer(net,qk,i,by.get(i,[]),True)
    inputs,outputs,head=[],[],[]
    layer=net.model.layers[LATE].self_attn
    def pre(_module,args,kw):
        x=kw["hidden_states"] if "hidden_states" in kw else args[0]
        inputs.append(x.detach().clone())
    def post(_module,_args,out):
        y=out[0]
        if delta is not None:
            v=(y.float()+delta).bfloat16()
            outputs.append(v.detach().clone())
            return (v,*out[1:])
        outputs.append(y.detach().clone())
    def head_trace(_module,_args,y):
        head.append(y.detach().clone())
    with ExitStack() as stack:
        stack.enter_context(layer.register_forward_pre_hook(pre,with_kwargs=True))
        stack.enter_context(layer.register_forward_hook(post))
        if logits:
            stack.enter_context(net.lm_head.register_forward_hook(head_trace))
        raw=READOUT.measure(net,tag,DEV,seqs,reference)
    if len(inputs)!=1 or len(outputs)!=1 or inputs[0].dtype!=torch.bfloat16 or outputs[0].dtype!=torch.bfloat16:
        raise ValueError("Did not capture exact single native attention branch at the late side of B")
    return raw,inputs[0],outputs[0],head


def verify_endpoint(data,archive):
    for r in data:
        k=(r["model"],r["domain"],r["probe_document_one_indexed"],r["input_position_zero_indexed"])
        known=archive[k]
        if int(known["input_id"])!=r["input_id"]:
            raise ValueError("The input changed within an already seen endpoint")
        if r["target_id"] is None:
            if known["target_id"]:
                raise ValueError("The ignored terminal target changed")
            continue
        if (int(known["target_id"])!=r["target_id"] or float(known["nll"])!=r["nll"]
                or float(known["kl_reference_to_candidate_nats"])!=r["kl_reference_to_candidate_nats"]
                or float(known["reference_nll"])!=r["reference_nll"]):
            raise ValueError(f"True native four-arm archived endpoint changed at {k}")


def evaluate(fixed,static,replacements):
    plan=read(EX.REPORT/"plan.json")
    net=EX.OLD.value_loader.load_qwen_rank128_compact_value(plan["start"]["path"],DEV,EX.SOURCE.STATE)
    qk={i:(layer.self_attn.q_proj,layer.self_attn.k_proj) for i,layer in enumerate(net.model.layers)}
    teacher=EX.OLD.EXCHANGE.QUALIFIED.native(DEV)
    _,orig,_,_=EX.OLD.previous.DEPTH.prior.calibration.inputs()
    panels={"original_probe":{("en",j+1):x for j,x in enumerate(orig["en"]["probe"])},
            "fresh_blind":{k:v for k,v in EX.VALUES.sequence_inputs(plan["data"]["blind_probe"]).items() if k[0]=="en"}}
    a,b=static; aa,bb=replacements
    masks={"00_static":fixed|{a,b},"10_layer12":fixed|{aa,b},"01_layer14":fixed|{a,bb},"11_joint":fixed|{aa,bb},
           "late_B_off_at_A0":fixed|{a},"late_B_off_at_A1":fixed|{aa}}
    report={}
    for panel,seq in panels.items():
        anchor=READOUT.run_reference(teacher,seq,DEV)
        with (previous.R/f"{panel}_per_position.csv").open() as fp:
            old={(x["model"],x["domain"],int(x["probe_document_one_indexed"]),int(x["input_position_zero_indexed"])):x
                 for x in csv.DictReader(fp) if x["domain"]=="en"}
        docs=[]; raw=[]
        for key,ids in seq.items():
            outcomes={}
            true={}
            for tag in ("00_static","10_layer12","01_layer14","11_joint","late_B_off_at_A0","late_B_off_at_A1"):
                true[tag]=record(net,qk,masks[tag],{key:ids},anchor,tag,logits=tag=="01_layer14")
                if tag in ("00_static","10_layer12","01_layer14","11_joint"):
                    verify_endpoint(true[tag][0],old)
            contexts=(("late_B_off_at_A0","01_layer14"),("late_B_off_at_A1","11_joint"))
            if not all(torch.equal(true[a][1].view(torch.int16),true[b][1].view(torch.int16)) for a,b in contexts):
                raise ValueError("B-on/off tests did not share the exact late-layer pre-attention inputs")
            early=true["late_B_off_at_A0"]
            delta0=true["01_layer14"][2].float()-early[2].float()
            delta1=true["11_joint"][2].float()-true["late_B_off_at_A1"][2].float()
            frozen0=record(net,qk,masks["late_B_off_at_A0"],{key:ids},anchor,"B_frozen_original_A0",delta0,logits=True)
            frozen1=record(net,qk,masks["late_B_off_at_A1"],{key:ids},anchor,"B_frozen_original_A1",delta0)
            if (not torch.equal(frozen0[2].view(torch.int16),true["01_layer14"][2].view(torch.int16))
                    or not all(torch.equal(a.view(torch.int16),b.view(torch.int16))
                               for a,b in zip(frozen0[3],true["01_layer14"][3],strict=True))):
                raise ValueError("A=0 failed bitwise faithful restoration of real B, abort mechanism report")
            for name,rows in [(k,v[0]) for k,v in true.items()]+[("B_frozen_original_A0",frozen0[0]),
                                                               ("B_frozen_original_A1",frozen1[0])]:
                outcomes[name]=previous.average(rows)
                raw.extend(rows)
            base=outcomes["10_layer12"]["mean_ref_NLL_gap"]+outcomes["01_layer14"]["mean_ref_NLL_gap"]-outcomes["00_static"]["mean_ref_NLL_gap"]
            organic=outcomes["11_joint"]["mean_ref_NLL_gap"]-base
            manual=outcomes["B_frozen_original_A1"]["mean_ref_NLL_gap"]-base
            docs.append({"doc":key[1],"sentences":len(ids),"B_patch_A0_all_native_vocab_logits_and_branch_bitwise":True,
                         "true_interaction_nll":organic,"frozen_increment_interaction_nll":manual,
                         "interaction_delta_nll":manual-organic,"all_arms":outcomes,
                         "B_adaptation_relative_branch_L2":float((delta1-delta0).norm()/delta1.norm()),
                         "late_attention_input_relative_L2":float((early[1].float()-true["late_B_off_at_A1"][1].float()).norm()/early[1].float().norm())})
        file=REPORT/f"{panel}_per_position.csv"
        EX.SOURCE.DEPTH.prior.csv_save(file,raw)
        report[panel]={"documents":docs,"native_true_endpoint_authentication":"per-token exact old NLL/KL",
                       "raw_sha256":sha256(file)}
        print("Frozen B endogenous attention test",panel,[(x["true_interaction_nll"],x["frozen_increment_interaction_nll"]) for x in docs],flush=True)
    save(REPORT/"summary.json",{"source_protocol_sha256":sha256(REPORT/"protocol.json"),"original_masks_immutable":True,
                              "candidate_selected":False,"panels":report})


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    evaluate(*freeze())
