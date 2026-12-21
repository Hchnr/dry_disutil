"""Retune a fixed native Qwen FFN fold using only the parent's full output distribution."""

import argparse
import gc
from hashlib import sha256 as raw_sha
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F

import confirm_qwen15b_ffn224_unconstrained_qp as previous
import confirm_qwen15b_vocab_low_columns as formal
import score_qwen15b_vocab_low_columns as fresh
import score_qwen15b_ffn224_readout_qp as qp

from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = qp.REPORT.with_name("qwen15b_rank128_ffn224_softmax_transfer")
OUT, STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
WORK = qp.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_ffn584_softmax_transfer"
DEVICE, DEPTH, READOUT, LAYERS = qp.DEVICE, qp.DEPTH, qp.READOUT, qp.LAYERS
ENDPOINT, DOMAINS = qp.endpoint,qp.cohorts.DOMAINS
STEPS, RATE, TRUST = 8, .035, .35
read = qp.read


def old_natural_inputs():
    scope = previous.OUT/"protocol.json"
    old = read(previous.OUT/"decision.json")
    if old["passed_to_old_strict"] or old["protocol_sha256"]!=sha256(scope):
        raise ValueError("The exact prior rejected natural protocol changed")
    with patch.object(fresh.S.scorer,"OUT",previous.OUT),patch.object(fresh.S.replay,"save",lambda *a,**k:None):
        _,cases,_ = fresh.S.replay.prepare_replay()
    return [row for docs in cases.values() for row in docs]


def freeze():
    older = read(qp.REPORT/"plan.json")
    inherited = read(previous.REPORT/"construction.json")
    trained = read(qp.REPORT/"fit_schedule.json")
    tested = read(previous.REPORT/"exact_replay_receipt.json")
    if (inherited["parameters"]!=older["parameters"] or trained["protocol_sha256"]!=sha256(qp.REPORT/"plan.json")
            or tested["replay_per_variant"]["unconstrained_output_fold"]["verified_target_labels"]!=3574):
        raise ValueError("The starting physical QP arm no longer matches its frozen matched resource identity")
    for f,digest in inherited["files"].items():
        if sha256(Path(inherited["path"])/f)!=digest:
            raise ValueError(f"Original physical baseline file changed: {f}")
    _, ordinary,_,_ = DEPTH.prior.calibration.inputs()
    old_refs = (qp.cohorts.REPORT/"plan.json",qp.traces.REPORT/"plan.json",qp.REPORT/"plan.json")
    old_witnesses = [read(old_refs[0])["data"],read(old_refs[1])["sample_inputs"],older["samples"]]
    used_ids, used_title, seen = set(),set(),set()
    for v in ordinary.values():
        for groups in v.values():
            for ts in groups:
                seen.update(qp.cohorts.shingles(ts))
    for all_scopes in old_witnesses:
        for scope in all_scopes.values():
            for data in scope.values():
                for obj in data:
                    used_ids.add(obj["id"])
                    used_title.add(obj["normalized_prefix_sha256"])
                    seen.update(qp.cohorts.shingles(obj["input_ids"]))
    natural = old_natural_inputs()
    for name,ids in natural:
        used_ids.add(name)
        seen.update(qp.cohorts.shingles(ids))
    tokenizer = Tokenizer.from_file(str(Path(inherited["path"])/"tokenizer.json"))
    samples = {name:{d:[] for d in DOMAINS} for name in ("fit","blind_probe")}
    for part,groups in samples.items():
        for domain, subgroup in groups.items():
            for path in qp.cohorts.SOURCES[domain]:
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                def order(r):
                    return raw_sha(f"qwen224-softmax-mapping-v1/{part}/{domain}/{path}/{r['id']}".encode()).digest()
                count = 0
                for row in sorted(rows,key=order):
                    prefix = raw_sha(qp.cohorts.text_key(row["text"]).encode()).hexdigest()
                    if row["id"] in used_ids or prefix in used_title:
                        continue
                    ids = tokenizer.encode(row["text"],add_special_tokens=False).ids[:qp.cohorts.WINDOW]
                    pieces = qp.cohorts.shingles(ids)
                    if len(ids)!=qp.cohorts.WINDOW or seen & pieces:
                        continue
                    subgroup.append({"id":row["id"],"path":str(path),"input_ids":ids,"normalized_prefix_sha256":prefix,
                                     "source_text_sha256":raw_sha(row["text"].encode()).hexdigest()})
                    used_ids.add(row["id"])
                    used_title.add(prefix)
                    seen.update(pieces)
                    count += 1
                    if count==qp.cohorts.PER_SOURCE:
                        break
                if count!=qp.cohorts.PER_SOURCE:
                    raise ValueError(f"No enough fresh unrelated {part} {domain} text from {path}")
    files = (Path(__file__),Path(previous.__file__),Path(qp.__file__),Path(READOUT.__file__),*old_refs,
             qp.REPORT/"fit_schedule.json",previous.REPORT/"construction.json",previous.REPORT/"exact_replay_receipt.json",
             previous.OUT/"protocol.json",previous.OUT/"decision.json",*(p for a in qp.cohorts.SOURCES.values() for p in a))
    return {**{k:older[k] for k in ("start","anchor","teacher","teacher_parameters","parameters","additional_parameters_removed",
                                   "incremental_parameters_removed","parent_physical_mask","frozen_paired_retained_columns")},
            "source_sha256":{str(p):sha256(p) for p in files},"previous_persisted_arm":inherited,
            "previous_natural_exclusions":{"documents":len(natural),"target_score_values_read_for_fit":0},
            "samples":samples,"training":{"input_positions":7168,"label_positions_used":0,"steps":STEPS,"learning_rate":RATE,
                "objective":"Use only unchanged qualified 3.109334% BF16 teacher probabilities over all 151936 IDs. "
                            "Exactly eight Adam updates with one frozen document per domain each update; each of the 28 fit "
                            "docs appears twice. Distill forward KL on input-conditioned positions; no actual gold target read. "
                            "Each document loss normalized by max(initial true KL, 0.0005). Weight per step is half uniform "
                            "and half softmax of four times the vector of detached normalized domain losses. "
                            "Follow exact native BF16 matrix evaluation through the 224 casts during fitting. The physical "
                            "postfit coefficients must stay within plus/minus 0.35 of their fixed source values and within "
                            "the original [-1,1] relative 2%-per-column dose. No softmax temperature or further trials.",
                "changed_persistent_elements":0,"max_temporary_scalar_train_parameters":224},
            "probe":"New blind 28 docs excluding all earlier fit/probe 32-token runs, previous failed 256 natural texts, "
                    "and current calibration. Original disjoint PROBE retained unchanged. Both must pass true-label NLL "
                    "<=0.005 each domain and <=0.002 macro, complete softmax KL <=0.003 each domain. "
                    "Only if both pass persist, run the original new natural gates versus qualified 3.109334%, original "
                    "full teacher 800 and complete common utility. Controls fixed as original 3.176198% straight and initial physical QP."},ordinary


class FixedFold(nn.Module):
    def __init__(self, base, locations, direction, initial):
        super().__init__()
        self.register_buffer("base",base)
        self.register_buffer("locations",locations)
        self.register_buffer("direction",direction)
        self.register_buffer("initial",initial)
        self.register_buffer("retained",base[:,locations].float())
        self.scale = nn.Parameter(initial.clone())

    def weight(self):
        columns = (self.retained + self.direction*self.scale).bfloat16()
        return self.base.index_copy(1,self.locations,columns).contiguous()

    def forward(self, x):
        return F.linear(x,self.weight())


def teacher_logits(model,sequences):
    with torch.no_grad():
        refs = {}
        for key, ids in sequences.items():
            x = torch.tensor(ids[:-1],device=DEVICE)[None]
            hidden = model.model(input_ids=x,use_cache=False).last_hidden_state[0]
            refs[key] = [model.lm_head(h).detach() for h in hidden.split(READOUT.CHUNK)]
        return refs


def kl(model,ids,anchor):
    x = torch.tensor(ids[:-1],device=DEVICE)[None]
    hidden = model.model(input_ids=x,use_cache=False).last_hidden_state[0]
    parts = []
    for h,y in zip(hidden.split(READOUT.CHUNK),anchor,strict=True):
        logits = model.lm_head(h)
        if logits.dtype!=torch.bfloat16 or logits.shape!=y.shape or logits.shape[-1]!=READOUT.VOCAB:
            raise ValueError("Exact native full vocabulary required for distillation")
        a,b = y.float().log_softmax(-1),logits.float().log_softmax(-1)
        parts.append((a.exp()*(a-b)).sum(1))
    value = torch.cat(parts).mean()
    if not torch.isfinite(value) or float(value.detach()) < -5e-6:
        raise ValueError("Unexpected BF16 softmax divergence")
    return value


def fit_model(model, learners, seq, refs):
    parameters = [m.scale for m in learners.values()]
    opt = torch.optim.Adam(parameters,lr=RATE,eps=1e-8)
    with torch.no_grad():
        initial = {key:float(kl(model,ids,refs[key])) for key,ids in seq.items()}
    steps = []
    for step in range(STEPS):
        accum, raw = [],[]
        j = 1+step%4
        for domain in DOMAINS:
            key = (domain,j)
            loss = kl(model,seq[key],refs[key])/max(initial[key],.0005)
            raw.append(float(loss.detach()))
            accum.append(torch.autograd.grad(loss,parameters))
        w = .5/len(DOMAINS)+.5*torch.softmax(4*torch.tensor(raw,device=DEVICE),dim=0)
        opt.zero_grad(set_to_none=True)
        for k,p in enumerate(parameters):
            p.grad = sum((w[j]*row[k] for j,row in enumerate(accum)),torch.zeros_like(p))
        opt.step()
        with torch.no_grad():
            for learner in learners.values():
                learner.scale.clamp_((learner.initial-TRUST).clamp_min(-1),(learner.initial+TRUST).clamp_max(1))
        steps.append({"pass":step+1,"fit_doc_index":j,"normalized_domain_KL":dict(zip(DOMAINS,raw,strict=True)),
                      "objective_domain_weights":dict(zip(DOMAINS,w.tolist(),strict=True))})
        print("Full native softmax fold update",step+1,raw,flush=True)
    with torch.no_grad():
        after = {key:float(kl(model,v,refs[key])) for key,v in seq.items()}
    return initial,after,steps


def coefs_and_controls(model, original, keep, straight, plan):
    proof = read(qp.REPORT/"fit_schedule.json")["variants"]["unconstrained_output_fold"]["writeback"]
    learners, initial = {},{}
    parent = read(previous.REPORT/"exact_replay_receipt.json")["bf16_folded_tensor_sha256"]["unconstrained_output_fold"]
    for i in LAYERS:
        drop = torch.tensor(plan["parent_physical_mask"][str(i+1)],device=DEVICE)
        pos = torch.tensor(plan["frozen_paired_retained_columns"][str(i+1)],device=DEVICE)
        slots = torch.searchsorted(keep[i],pos)
        if not torch.equal(keep[i][slots],pos):
            raise ValueError("Initial measured QP supports must survive the fixed exact mask")
        down = original[i]["down_proj"][:,drop].float()
        retained = straight[i][:,slots].float()
        limit = qp.MAX_STEP*retained.norm(dim=0)/down.norm(dim=0).clamp_min(1e-20)
        vector = torch.tensor(proof[str(i+1)]["coefficients"],device=DEVICE,dtype=torch.float32)
        learner = FixedFold(straight[i],slots,down*limit,vector)
        with torch.no_grad():
            initial[i] = learner.weight().detach()
            observed = raw_sha(initial[i].cpu().view(torch.int16).numpy().tobytes()).hexdigest()
        if observed!=parent[str(i+1)]:
            raise ValueError("New KL fit did not initialize at the exact previous physical matrix")
        model.model.layers[i].mlp.down_proj = learner
        learners[i] = learner
    if sum(v.scale.numel() for v in learners.values())!=224:
        raise ValueError("The fixed KL transfer may train exactly 224 temporary coefficients")
    return learners,initial


def build(plan, original_probe):
    with patch.object(DEPTH.prior.capacity,"REPORT",ENDPOINT.qualified.REPORT):
        model = DEPTH.prior.capacity.load_native.__wrapped__(DEVICE)
    model = ENDPOINT.qualified.attach_input_complement(model)
    model.requires_grad_(False)
    original = {i:{n:getattr(model.model.layers[i].mlp,n).weight.detach() for n in ("gate_proj","up_proj","down_proj")} for i in LAYERS}
    old_masks = {i:plan["parent_physical_mask"][str(i+1)] for i in LAYERS}
    keep,straight = qp.traces.physical_rows(original,old_masks)
    seq = qp.cohorts.sequence_inputs(plan["samples"]["fit"])
    refs = teacher_logits(model,seq)
    qp.traces.install_for_derivatives(model,original,keep,straight)
    learn,initial = coefs_and_controls(model,original,keep,straight,plan)
    before,after,history = fit_model(model,learn,seq,refs)
    final,updates = {},{}
    with torch.no_grad():
        for i,l in learn.items():
            final[i] = l.weight().detach().contiguous()
            exact_delta = final[i][:,l.locations].float()-l.retained
            b = exact_delta.norm(dim=0)/l.retained.norm(dim=0).clamp_min(1e-20)
            updates[str(i+1)] = {"coefficients":l.scale.tolist(),"relative_delta_from_initial":(l.scale-l.initial).tolist(),
                                 "new_BF16_changed_columns":int((final[i]!=initial[i]).any(0).sum()),"max_actual_update":float(b.max())}
        DEPTH.prior.install(model,original,keep,final)
        # Check the differentiable temporary BF16 wrapper against the real final
        # stock down layers on all calibration inputs before opening any probe.
        plain = {key:float(kl(model,v,refs[key])) for key,v in seq.items()}
    del refs,learn
    gc.collect()
    if plain!=after:
        raise ValueError("Same rounded BF16 weights changed actual native KL between fit and physical inference paths")
    count = sum(p.numel() for p in model.parameters())
    if count!=plan["parameters"]:
        raise ValueError("The native matched-parameter fold has the wrong total")
    fit_receipt = REPORT/"fit_schedule.json"
    save(fit_receipt,{"plan_sha256":sha256(REPORT/"plan.json"),"steps":history,"directly_folded_coefficients":updates,
         "per_fit_doc_KL_before_and_after":{f"{key[0]}:{key[1]}":(before[key],plain[key]) for key in seq},
         "final_native_BF16_fit_KL_exact":len(plain)})
    shapes = [l.mlp.gate_proj.out_features for l in model.model.layers]
    controls = {"same_mask_slice":straight,"original_unconstrained":initial,"compact_KL_transfer":final}
    old = {(d,i+1):v for d,g in original_probe.items() for i,v in enumerate(g["probe"])}
    configs = {"new_blind_probe":qp.cohorts.sequence_inputs(plan["samples"]["blind_probe"]),"original_probe":old}
    tabs = {}
    for name,docs in configs.items():
        with torch.inference_mode():
            reference = ENDPOINT.qualified.native(DEVICE)
            cache = READOUT.run_reference(reference,docs,DEVICE)
            del reference
            raw = {}
            for label,weights in controls.items():
                DEPTH.prior.install(model,original,keep,weights)
                raw[label] = READOUT.measure(model,label,DEVICE,docs,cache)
            del cache
        raw_path = REPORT/f"{name}_per_position.csv"
        DEPTH.prior.csv_save(raw_path,[r for batch in raw.values() for r in batch])
        summary = qp.cohorts.by_domain(docs,raw)
        decision = qp.cohorts.verdict({d:{"constrained":x["compact_KL_transfer"]} for d,x in summary.items()})
        tabs[name] = {"native_probe_each_domain":summary,"admission":decision,"raw_sha256":sha256(raw_path)}
        print("Full-distribution native probe",name,decision,flush=True)
    accepted = all(s["admission"]["passed"] for s in tabs.values())
    save(REPORT/"static_rank_transfer.json",{"intermediate_sizes_after":shapes,"same_vm_loaded_parameter_count":count,
         "fit_schedule_sha256":sha256(fit_receipt),"native_probes":tabs,"admitted_for_export":accepted})
    if accepted:
        with patch.multiple(DEPTH,REPORT=REPORT,WORK=WORK,ARM=ARM,DELTA=ENDPOINT.DELTA):
            DEPTH.persist(model,plan,shapes)


def native(device):
    with patch.object(DEPTH.prior.capacity,"REPORT",REPORT):
        model = DEPTH.prior.capacity.load_native(device)
    return ENDPOINT.qualified.attach_input_complement(model)


def follow(action):
    anchor = ENDPOINT.anchor
    scope = SimpleNamespace(REPORT=REPORT,WORK=WORK,OUT=OUT,DEVICE=DEVICE,ARM=ARM,__file__=__file__,anchor=anchor,native=native,read=read)
    if action=="fresh":
        def register():
            refs = (Path(__file__),REPORT/"plan.json",REPORT/"fit_schedule.json",REPORT/"static_rank_transfer.json",REPORT/"construction.json")
            OUT.mkdir(exist_ok=True)
            save(OUT/"preregistered_fit_scope.json",{"source_sha256":{str(f):sha256(f) for f in refs},"unchanged_gates":True})
        with patch.multiple(fresh,experiment=scope,REPORT=REPORT,OUT=OUT,DEVICE=DEVICE,BASE=ENDPOINT.REFERENCE,
                            SALT="qwen15b-ffn224-full-output-distill-v1",collect_rule=register):
            fresh.screen("freeze")
            with patch.object(fresh.S.scorer,"OUT",OUT):
                _,docs,_ = fresh.S.replay.prepare_replay()
            samples = read(REPORT/"plan.json")["samples"]
            prior_text = set().union(*(qp.cohorts.shingles(r["input_ids"]) for b in samples.values() for a in b.values() for r in a))
            if any(prior_text & qp.cohorts.shingles(ids) for g in docs.values() for _,ids in g):
                raise ValueError("Before scoring, the existing fresh source selection overlapped a fit or probe token window")
            save(OUT/"no_train_window_overlap.json",{"protocol_sha256":sha256(OUT/"protocol.json"),"fit_windows":len(prior_text),"shared_windows":0})
            fresh.screen("run")
        return
    with patch.object(formal.screen,"OUT",OUT),patch.multiple(formal,trial=scope,REPORT=REPORT,OUT=STRICT):
        with patch.multiple(formal.gates.evaluator,ARM=ARM,FOUR=anchor.REPORT,REPORT=REPORT,OUT=STRICT,BASE=ENDPOINT.REFERENCE,
                            prepare=formal.prepare,native=formal.model):
            formal.gates.evaluator.run(SimpleNamespace(action=action,work=WORK,report=REPORT,device=DEVICE))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("export","fresh","freeze","run","utility"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if action=="export":
        plan,old = freeze()
        lock = REPORT/"plan.json"
        if lock.exists() and read(lock)!=plan:
            raise ValueError("Frozen sparse native full-distribution transfer changed")
        if not lock.exists():
            save(lock,plan)
        if (REPORT/"fit_schedule.json").exists():
            raise ValueError("The single fixed fit already ran")
        build(plan,old)
    else:
        follow(action)
