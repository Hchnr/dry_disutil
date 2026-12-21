"""Post-hoc replay of the actually written final FFN direction on exact held states."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo31_closed_loop_held as held
from scripts import olmo31_fit_code_prefix_closed_loop as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "held_excitation"
LOCK = REPORT / "protocol.json"
STEPS = 8
READ = fit.old.READ


def frozen():
    dev, hold = fit.freeze(), held.freeze()
    build = READ(fit.BUILD)
    verify(fit.LOCK, build["protocol_sha256"])
    checkpoint = build["checkpoints"]["writeback"]
    target = checkpoint["model"]
    if hold["teacher_models"]["math31"] != dev["source"]:
        raise ValueError("Development recipient and original held checkpoint differ")
    if target["changed_keys"] != [fit.prior.KEY] or target["parameters"] != dev["parameters"]:
        raise ValueError("Unexpected physical candidate change")
    casebook = READ(held.ROWS)
    summary = READ(held.REPORT / "result.json")
    verify(held.LOCK, summary["protocol_sha256"])
    batches = []
    files = [Path(__file__), Path(fit.__file__), Path(held.__file__), fit.LOCK, fit.CASES,
             fit.BUILD, fit.REPORT / "physical_matrix_audit.json", held.LOCK, held.ROWS,
             held.REPORT / "result.json", Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/olmo_fixed_shape_decode.py")]
    for group, cases in casebook.items():
        for k in range(0, len(cases), hold["batch"]):
            suffix = f"{group}_{k:02d}.json"
            receipt = held.REPORT / "math31" / suffix
            writeback = held.REPORT / "writeback" / suffix
            for file, spec in ((receipt, dev["source"]), (writeback, target)):
                verify(file, summary["evidence"][str(file)])
                proof = READ(file)
                verify(held.LOCK, proof["protocol_sha256"])
                verify(proof["raw"], proof["sha256"])
                if proof["model"] != spec:
                    raise ValueError("Unexpected artifact in held receipt")
                files.append(file)
            prior_data = {q["id"]: q for q in READ(READ(receipt)["raw"])}
            winner_data = {q["id"]: q for q in READ(READ(writeback)["raw"])}
            items = cases[k:k + hold["batch"]]
            if prior_data.keys() != {q["id"] for q in items} or prior_data.keys() != winner_data.keys():
                raise ValueError("Unexpected actual held token packet inventory")
            batches.append((group,k,items,prior_data,winner_data))
    p = {"source":dev["source"],"target":target,"expected_dose_square":checkpoint["dose_square"],
         "pins":{str(f):sha(f) for f in files},"steps":STEPS,"shape":hold["shape"],"batch":hold["batch"],
         "parameters":dev["parameters"],"key":fit.prior.KEY,
         "scope":"Post-hoc only. Recompute development donor-forced states at all 72 target positions and "
                 "original Math3.1 pre-fork development states using the fitting collector. On held tasks, "
                 "replay exactly the first eight actual emitted Math3.1 decisions (shorter if the trajectory "
                 "ended) in the original physical batches and prompt shapes. Compare the same physical "
                 "writeback delta using FP32 same-input matrix response and BF16 same-kernel differencing. "
                 "Compare target positions below eight separately to limit depth confounding. Do not modify "
                 "any candidate, checkpoint, eligibility rule or held score."}
    REPORT.mkdir(exist_ok=True,parents=True)
    if LOCK.exists():
        if READ(LOCK)!=p:
            raise ValueError("The independent post-hoc audit changed")
    else:
        write_json(LOCK,p)
    return p,batches


def collect_held(net,p,batches):
    cache={}
    block=net.model.layers[-1]
    out=[]
    with ExitStack() as stack:
        stack.enter_context(decoder_layer_rope())
        stack.enter_context(block.mlp.down_proj.register_forward_pre_hook(fit.ray.capture_arguments(cache,"features")))
        stack.enter_context(block.mlp.down_proj.register_forward_hook(fit.ray.capture_output(cache)))
        for group,k,rows,prior,actual in batches:
            s=p["shape"][group]
            d=FixedShapeDecoder(net,batch=p["batch"],physical_batch=p["batch"],
                                context=s["context"],max_prompt=s["prompt_width"])
            graph=cache.copy()
            prompts=[q["input_ids"] for q in rows]
            lengths=[len(q) for q in prompts]
            trace=[prior[q["id"]]["tokens"][:STEPS] for q in rows]
            actual_trace=[actual[q["id"]]["tokens"][:STEPS] for q in rows]
            pad=[0]*(p["batch"]-len(rows))
            bins={}
            for j,n in enumerate(lengths):
                width=(n+d.prompt_bucket-1)//d.prompt_bucket*d.prompt_bucket
                bins.setdefault(width,[]).append(j)
            initial={}

            def first_states(_,args,raw,bins=bins,lengths=lengths,initial=initial):
                for line,j in enumerate(bins.pop(raw.shape[1])):
                    position=lengths[j]-1
                    initial[j]={"features":args[0][line,position].clone(),
                                "raw":raw[line,position].clone()}

            with block.mlp.down_proj.register_forward_hook(first_states):
                logits=d.prefill(prompts,list(range(len(rows))))
            if bins or initial.keys()!=set(range(len(rows))):
                raise ValueError("Missing bucket-correct held prefill state")
            for t in range(max(map(len,trace))):
                tops=logits.argmax(-1).tolist()
                for j,q in enumerate(rows):
                    if t>=len(trace[j]):
                        continue
                    if tops[j]!=trace[j][t]:
                        raise ValueError(f"Held native token mismatch at {group}/{k}/{q['id']}/{t}")
                    state=initial[j] if t==0 else {name:graph[name][j,0].clone() for name in ("features","raw")}
                    out.append(state | {
                        "id":q["id"],"group":group,"step":t,"kind":"held","token":trace[j][t],
                        "writeback_same_prefix":actual_trace[j][:t]==trace[j][:t],
                        "writeback_token_diff_at_same_prefix":actual_trace[j][:t]==trace[j][:t]
                        and len(actual_trace[j])>t and actual_trace[j][t]!=trace[j][t]})
                if t+1==max(map(len,trace)):
                    break
                tasks=[t+1<len(q) for q in trace]
                tokens=[q[t] if keep else 0 for q,keep in zip(trace,tasks,strict=True)]
                start=[length+t if keep else 0 for length,keep in zip(lengths,tasks,strict=True)]
                d.step(tokens+pad,start+pad)
                logits=d.decode_logits
            del d
            print("held",group,k,"matched",sum(map(len,trace)),flush=True)
    return out


def physical_axis(base,target,dose):
    update=target.float()-base.float()
    axes=update.abs().amax(1).nonzero().flatten()
    small=update[axes]
    ds=small.double()
    energy=ds.square().sum()
    if not np.isclose(float(energy),dose,rtol=2e-6):
        raise ValueError("Actual BF16 dose differs from saved construction")
    spectrum,u=torch.linalg.eigh(ds@ds.T)
    sigma=spectrum[-8:].clamp_min(1e-30).sqrt()
    right=(u[:,-8:].T@ds)/sigma[:,None]
    if not torch.allclose(right@right.T,torch.eye(8,dtype=right.dtype,device=right.device),atol=1e-7,rtol=1e-7):
        raise ValueError("Update right singular directions did not normalize")
    return axes,small,right.float(),float(energy),float(spectrum[-8:].sum()/energy)


def metrics(entries,base,target,axes,delta,right,total_dose):
    report=[]
    full_d=base.shape[1]
    target_down=target[axes].contiguous()
    base_down=base[axes].contiguous()
    for i in range(0,len(entries),8):
        batch=entries[i:i+8]
        x=torch.stack([r["features"] for r in batch])
        y=torch.stack([r["raw"] for r in batch]).float()
        if x.dtype!=torch.bfloat16 or any(q["raw"].dtype!=torch.bfloat16 for q in batch):
            raise ValueError("Captured native tensors were not BF16")
        x_f=x.float()
        effect=F.linear(x_f,delta)
        spacing=(0,0,0,8-len(batch))
        y_b=F.linear(F.pad(x,spacing),base_down).float()[:len(batch)]
        y_t=F.linear(F.pad(x,spacing),target_down).float()[:len(batch)]
        err=effect.norm(dim=1)
        original=y.square().sum(1).sqrt().clamp_min(1e-20)
        norm=x_f.norm(dim=1).clamp_min(1e-20)
        stats=torch.stack((err,original,norm,100*err/original,100*(y_t-y_b).norm(dim=1)/original,
                           100*(y_b-y[:,axes]).norm(dim=1)/original,
                           err/norm*(full_d/total_dose)**.5,
                           100*F.linear(x_f,right).square().sum(1)/norm.square()),dim=1)
        for q,row in zip(batch,stats.cpu().tolist(),strict=True):
            clean={k:v for k,v in q.items() if k not in ("raw","features","skip")}
            keys=("delta_output_norm","original_output_norm","input_norm","delta_relative_rms_percent",
                  "bf16_relative_rms_percent","base_recompute_error_rms_percent","normalized_gain",
                  "top8_input_energy_percent")
            report.append(clean | dict(zip(keys,row,strict=True)))
    return report


def summary(rows):
    def quantile(key):
        v=np.asarray([q[key] for q in rows])
        p10,p50,p90,p99,vmax=np.quantile(v,(.1,.5,.9,.99,1.))
        return {"p10":p10,"median":p50,"p90":p90,"p99":p99,"max":vmax}
    stats={key:quantile(key) for key in ("delta_relative_rms_percent","bf16_relative_rms_percent",
            "base_recompute_error_rms_percent","normalized_gain","top8_input_energy_percent")}
    y=sum(q["original_output_norm"]**2 for q in rows)
    d=sum(q["delta_output_norm"]**2 for q in rows)
    return {"n":len(rows),"unique_cases":len({q["id"] for q in rows}),
            "pooled_relative_rms_percent":100*(d/y)**.5,"statistics":stats}


@torch.inference_mode()
def run(device):
    p,batches=frozen()
    torch.backends.cuda.matmul.allow_tf32=False
    net=fit.old.OLD.BASE.common.load_model(Path(p["source"]["path"]),device)
    if sum(q.numel() for q in net.parameters())!=p["parameters"]:
        raise ValueError("Original physical parameter count differs")
    with ExitStack() as stack:
        real_base=fit.Checkpoint(stack,p["source"])
        candidate=fit.Checkpoint(stack,p["target"])
        base=real_base.tensor(p["key"]).to(device)
        target=candidate.tensor(p["key"]).to(device)
        if not torch.equal(base,net.model.layers[-1].mlp.down_proj.weight):
            raise ValueError("Native recipient's projection differs from the verified source file")
    axes,delta,right,dose,rank8=physical_axis(base,target,p["expected_dose_square"])
    dev=fit.collect(net,READ(fit.CASES))
    for q in dev:
        q["kind"]="dev_target" if q["in_window"] else "dev_nontarget"
    if sum(q["in_window"] for q in dev)!=72:
        raise ValueError("Wrong number of actual fitted development positions")
    held_states=collect_held(net,p,batches)
    rows=metrics(dev+held_states,base,target,axes,delta,right,dose)
    development=[q for q in rows if q["kind"]=="dev_target"]
    background=[q for q in rows if q["kind"]=="dev_nontarget"]
    actual=[q for q in rows if q["kind"]=="held"]
    panels={"dev_target":summary(development),"dev_nontarget":summary(background),
            "dev_target_before_8":summary([q for q in development if q["step"]<STEPS]),
            "dev_nontarget_before_8":summary([q for q in background if q["step"]<STEPS]),
            "held_first_8":summary(actual)}
    for group in p["shape"]:
        subset=[q for q in actual if q["group"]==group]
        panels[group]=summary(subset) | {
            "first8_writeback_changes_at_matched_prefix":sum(q["writeback_token_diff_at_same_prefix"] for q in subset),
            "matched_prefix_positions":sum(q["writeback_same_prefix"] for q in subset)}
    write_json(REPORT/"result.json",{"lock_sha256":sha(LOCK),"matrix": {"shape":list(base.shape),
               "changed_rows":len(axes),"delta_square_norm":dose,"rank8_fraction":rank8,
               "isotropic_rank8_energy_reference_percent":100*right.shape[0]/base.shape[1]},
               "panels":panels,"rows":rows})
    print({k:(q["n"],round(q["pooled_relative_rms_percent"],6),
                round(q["statistics"]["delta_relative_rms_percent"]["median"],6),
                round(q["statistics"]["normalized_gain"]["median"],6))
           for k,q in panels.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    run(args.device)
