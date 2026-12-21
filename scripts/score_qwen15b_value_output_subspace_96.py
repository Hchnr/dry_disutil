"""Test a measured GQA-context deletion subspace at the frozen 96-direction budget."""

import argparse
import gc
from hashlib import sha256 as raw_sha
import json
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

import audit_qwen15b_value_full_width_counterfactual as precision
import score_qwen15b_value_coordinate_96 as prior
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = prior.REPORT.with_name("qwen15b_rank128_causal_subspace_96")
OUT, STRICT = REPORT/"fresh_capacity_screen", REPORT/"strict_prior_natural"
WORK = prior.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_value_subspace_96"
READOUT,DEVICE = prior.READOUT,prior.DEVICE
WIDTH,DIM,GROUPS,HEADS,LAYERS = prior.WIDTH,prior.DIM,prior.GROUPS,prior.HEADS,prior.LAYERS
VALUES, DOMAINS = prior.history.qp.cohorts, prior.history.DOMAINS
STEPS, FIT_LENGTH, BLIND_LENGTH = 32,128,256
read = prior.read


def freeze():
    old = read(prior.REPORT/"plan.json")
    schedule = read(prior.REPORT/"fit_schedule.json")
    _,original,_,_ = prior.DEPTH.prior.calibration.inputs()
    if (schedule["source_plan_sha256"]!=sha256(prior.REPORT/"plan.json") or old["parameters"]!=1494682784
            or sum(DIM-r for widths in schedule["value_ranks"] for r in widths)!=96):
        raise ValueError("Fixed prior causal V/O budget or matched rank schedule changed")
    previous_scopes = ((VALUES.REPORT/"plan.json","data"),
                       (prior.history.qp.traces.REPORT/"plan.json","sample_inputs"),
                       (prior.history.qp.REPORT/"plan.json","samples"),
                       (prior.history.REPORT/"plan.json","samples"),(prior.REPORT/"plan.json","data"))
    used_ids, used_prefix, windows = set(),set(),set()
    for path,key in previous_scopes:
        for d in read(path)[key].values():
            for rows in d.values():
                for row in rows:
                    used_ids.add(row["id"])
                    used_prefix.add(row["normalized_prefix_sha256"])
                    windows.update(VALUES.shingles(row["input_ids"]))
    for d in original.values():
        for seq in d.values():
            for ids in seq:
                windows.update(VALUES.shingles(ids))
    for i,seq in prior.history.old_natural_inputs():
        used_ids.add(i)
        windows.update(VALUES.shingles(seq))
    selected = {role:{k:[] for k in DOMAINS} for role in ("fit","blind_probe")}
    tokenizer = Tokenizer.from_file(str(Path(old["start"]["path"])/"tokenizer.json"))
    for role,groups in selected.items():
        width, needed = (FIT_LENGTH,1) if role=="fit" else (BLIND_LENGTH,2)
        for domain, hold in groups.items():
            for p in VALUES.SOURCES[domain]:
                items = [json.loads(line) for line in p.read_text().splitlines()]
                def order(r):
                    return raw_sha(f"qwen15b-context-vo-rank96-v1/{role}/{domain}/{p}/{r['id']}".encode()).digest()
                n = 0
                for row in sorted(items,key=order):
                    prefix = raw_sha(VALUES.text_key(row["text"]).encode()).hexdigest()
                    if row["id"] in used_ids or prefix in used_prefix:
                        continue
                    ids = tokenizer.encode(row["text"],add_special_tokens=False).ids[:width]
                    sh = VALUES.shingles(ids)
                    if len(ids)!=width or sh & windows:
                        continue
                    hold.append({"id":row["id"],"path":str(p),"input_ids":ids,"normalized_prefix_sha256":prefix,
                                 "source_text_sha256":raw_sha(row["text"].encode()).hexdigest()})
                    used_ids.add(row["id"])
                    used_prefix.add(prefix)
                    windows.update(sh)
                    n += 1
                    if n==needed:
                        break
                if n!=needed:
                    raise ValueError(f"New fixed {role} source {p} cannot provide enough disjoint texts for {domain}")
    paths = (Path(__file__),Path(prior.__file__),Path(precision.__file__),prior.REPORT/"fit_schedule.json",
             prior.REPORT/"static_rank_transfer.json",prior.REPORT/"full_width_counterfactual/summary.json",
             prior.history.previous.OUT/"protocol.json",prior.history.previous.OUT/"decision.json",
             *(p for p,_ in previous_scopes),*(p for files in VALUES.SOURCES.values() for p in files))
    return {**{k:old[k] for k in ("start","teacher","teacher_parameters","parameters","new_removed_parameters")},
            "source_sha256":{str(p):sha256(p) for p in paths},"same_value_widths":schedule["value_ranks"],
            "positions":{"unlabeled_fit":1792,"new_heldout":7168},"samples":selected,
            "mechanism":"Use only native GQA activations at the actual O input from 14 fit docs, with no logits or labels. "
                        "Each group projects deletion directions out of the native V bias and the leading two real "
                        "RMS-response directions of every one of its six heads. Minimize the squared summed deleted "
                        "O response over each normalized document, including cross-head interactions, on the "
                        "protected orthogonal complement. Initialization is the lowest eigenvectors of equally trace "
                        "normalized contextual and fanout Grams. Exactly 32 projected tangent-gradient steps with QR "
                        "retraction and fixed decaying step, hard rank and no candidate search over iterations.",
            "objective":"Feature elements z[t,h] are real native attention outputs, h ranges over 6 queries. "
                        "For each 1-2-column orthonormal deletion U, measure sum_t ||sum_h (z[t,h] U)(O_h U)^T||^2 "
                        "divided by the observed original full-layer O-output energy for that document. Equal weight "
                        "mean and log-mean-exp tail at 0.25 relative to initial average. First layer entirely unchanged "
                        "so rank128 input complement is exact. Keep logical vocabulary, FFN, Q/K and original RoPE.",
            "controls":"Identical previous rank metadata and count: reproduce the earlier physical spectral and causal "
                       "coordinate-fold models. Measure a new full-128 companion with the same rotations but all omitted "
                       "axes retained against native anchor. No control can substitute the frozen candidate.",
            "admission":"Both new 28-document and original seven-domain probe must pass the same per-domain NLL +.005, "
                        "macro +.002, full-vocab KL +.003 gates. Then use the same independently constructed raw 256 "
                        "documents, ten-group 800 and original full utility when each previous gate passes."}, original,schedule


@torch.inference_mode()
def bases(x, energy, output, bias, drop):
    weighted = x / energy[:,None,None,None].sqrt()
    gram = torch.einsum('bthd,bthe->hde',weighted,weighted)/len(x)
    cross = output.transpose(1,2)@output
    protected = [bias/bias.norm().clamp_min(1e-20)]
    for h in range(HEADS):
        lam,frame = torch.linalg.eigh((gram[h]+gram[h].T)*.5)
        clamp = 1e-6*lam.mean().clamp_min(1e-20)
        root = (frame*(lam.clamp_min(0)+clamp).sqrt())@frame.T
        C = root@cross[h]@root
        _,eig = torch.linalg.eigh((C+C.T)*.5)
        modes = root@eig[:,-2:]
        protected.extend((modes/modes.norm(dim=0).clamp_min(1e-20)).T.unbind())
    hard = torch.stack(protected,dim=1)
    frame,s,_ = torch.linalg.svd(hard,full_matrices=True)
    rank = int((s>1e-7*s[0]).sum())
    allowed = frame[:,rank:].contiguous()
    A = gram.sum(0)
    B = cross.sum(0)
    initial_metric = A/A.trace().clamp_min(1e-20)+B/B.trace().clamp_min(1e-20)
    C = allowed.T@initial_metric@allowed
    _,eig = torch.linalg.eigh((C+C.T)*.5)
    return hard,allowed,eig[:,:drop].contiguous()


def errors(x, output, energy, lost):
    token = torch.einsum('bthd,dr->bthr',x,lost).flatten(-2)
    proj = (output@lost).transpose(1,2).reshape(-1,WIDTH)
    gram = token.transpose(1,2)@token
    metric = proj@proj.T
    return (gram*metric[None]).sum((1,2))/energy


def choose_subspace(x, output, bias, energy, count):
    # Convert inference-mode hook values to normal constants for the small solve.
    actual = x.clone().double()
    O = output.clone().double()
    b = bias.clone().double()
    e = energy.clone().double().clamp_min(1e-20)
    protected,free,initial = bases(actual,e,O,b,count)
    N, Q = free.clone(), initial.clone()
    with torch.no_grad():
        before = errors(actual,O,e,N@Q)
        scale = float(before.mean().clamp_min(1e-12))
    with torch.enable_grad():
        for step in range(STEPS):
            q = Q.detach().requires_grad_(True)
            val = errors(actual,O,e,N@q)/scale
            J = .5*val.mean()+.5*torch.logsumexp(4*val,dim=0)/4
            g, = torch.autograd.grad(J,q)
            with torch.no_grad():
                normal = q.T@g
                tangent = g-q@((normal+normal.T)*.5)
                eta = .065-.06*step/(STEPS-1)
                Q,_ = torch.linalg.qr(q-eta*tangent/tangent.norm().clamp_min(1),mode="reduced")
    with torch.no_grad():
        lost = N@Q
        after = errors(actual,O,e,lost)
        v,_ = torch.linalg.qr(lost,mode="complete")
        axes = torch.cat((v[:,count:],v[:,:count]),dim=1)
        eye = torch.eye(DIM,device=axes.device,dtype=axes.dtype)
        if not torch.allclose(axes.T@axes,eye,atol=1e-10,rtol=0):
            raise ValueError("The kept and dropped GQA subspaces are not complementary")
        return axes, {"bias_and_head_mode_rank":DIM-N.shape[1],"maximum_protected_projection":float((protected.T@lost).abs().max()),
                      "mean_normalized_error_before":float(before.mean()),"mean_normalized_error_after":float(after.mean()),
                      "worst_normalized_error_before":float(before.max()),"worst_normalized_error_after":float(after.max()),
                      "actual_fit_document_error_before":before.tolist(),"actual_fit_document_error_after":after.tolist()}


def build_weights(source,samples,ranks):
    narrow, full, details = [],[],{}
    for i,(V,B,O,_) in enumerate(source):
        if i==0:
            identity = precision.compose(list(V),list(B),list(O))
            narrow.append(identity)
            full.append(identity)
            continue
        a,b = ([],[],[]),([],[],[])
        for g,r in enumerate(ranks[i]):
            start,end = g*HEADS*DIM,(g+1)*HEADS*DIM
            x = torch.stack([row[i][0][:,start:end].reshape(-1,HEADS,DIM) for row in samples.values()])
            energy = torch.stack([row[i][1] for row in samples.values()])
            axes,stat = choose_subspace(x,O[g],B[g],energy,DIM-r)
            w = axes.T@V[g].double()
            c = axes.T@B[g].double()
            o = O[g].double()@axes
            scale = (o.reshape(HEADS*WIDTH,DIM).norm(dim=0)/(w.square().sum(1)+c.square()).clamp_min(1e-20).sqrt()).sqrt()
            raw = (w*scale[:,None],c*scale,o/scale)
            identity = torch.eye(DIM,device=axes.device,dtype=axes.dtype)
            err = axes@axes.T-identity
            affine = raw[2]@raw[1]-O[g].double()@B[g].double()
            if float(err.abs().max())>1e-10 or float(affine.abs().max())>1e-9:
                raise ValueError("Full width GQA affine equivalence failed before BF16 rounding")
            bf16 = [node.bfloat16() for node in raw]
            arrays = (bf16[0][:r],bf16[1][:r],bf16[2][:,:,:r])
            for c,v in zip(a,arrays,strict=True):
                c.append(v)
            for c,v in zip(b,bf16,strict=True):
                c.append(v)
            stat["max_full_rotation_identity_error"] = float(err.abs().max())
            stat["max_full_rotation_affine_error"] = float(affine.abs().max())
            stat["omitted_rotary_independent_V_bias_norm"] = float(raw[1][r:].norm())
            stat["kept_width"] = r
            details[str(i+1)+":"+str(g+1)] = stat
        narrow.append(precision.compose(*a))
        full.append(precision.compose(*b))
        print("Fixed contextual orthogonal V/O subspace",i+1,ranks[i],flush=True)
    return narrow,full,details


def run(plan,old,predecessor):
    model = prior.ENDPOINT.qualified.native(DEVICE)
    weights = prior.parts(model)
    fit = VALUES.sequence_inputs(plan["samples"]["fit"])
    context = prior.capture(model,fit)
    ranks = predecessor["value_ranks"]
    candidate,full,dest = build_weights(weights,context,ranks)
    del context
    gc.collect()
    old_spec = {tuple(int(j)-1 for j in key.split(":")):value for key,value in predecessor["groups"].items()}
    widths,arms = prior.values_weights(weights,old_spec)
    if widths!=ranks:
        raise ValueError("Matched prior 96-axis width changed")
    full_ranks = [[DIM]*GROUPS for _ in range(LAYERS)]
    lock = REPORT/"fit_schedule.json"
    save(lock,{"plan_sha256":sha256(REPORT/"plan.json"),"groups":dest,"fit_input_tokens":sum(len(x) for x in fit.values()),
               "fit_native_causal_forwards":len(fit),"physical_ranks":ranks})
    roles = (("prior_same_rank_weight_spectral",arms["same_rank_weight_spectral"],ranks),
             ("prior_causal_coordinate_fold",arms["causal_context_fold"],ranks),
             ("new_orthogonal_full128",full,full_ranks),("new_same_width_omission",candidate,ranks))
    old_seq = {(d,j+1):v for d,s in old.items() for j,v in enumerate(s["probe"])}
    new_seq = VALUES.sequence_inputs(plan["samples"]["blind_probe"])
    rows = {}
    for label,seq in (("new_blind_probe",new_seq),("original_probe",old_seq)):
        with torch.inference_mode():
            teacher = prior.ENDPOINT.qualified.native(DEVICE)
            base = READOUT.run_reference(teacher,seq,DEVICE)
            del teacher
            raw = {}
            for role,value,width in roles:
                precision.set_native(model,value,width)
                n = sum(t.numel() for t in model.parameters())
                want = plan["start"]["parameters"] if role=="new_orthogonal_full128" else plan["parameters"]
                if n!=want:
                    raise ValueError("Loaded same-width attention budget did not reproduce")
                raw[role] = READOUT.measure(model,role,DEVICE,seq,base)
            del base
        path = REPORT/f"{label}_per_position.csv"
        prior.DEPTH.prior.csv_save(path,[row for xs in raw.values() for row in xs])
        stats = VALUES.by_domain(seq,raw)
        result = VALUES.verdict({d:{"constrained":x["new_same_width_omission"]} for d,x in stats.items()})
        rows[label] = {"native_probe_each_domain":stats,"admission":result,"raw_sha256":sha256(path)}
        print("Context protected grouped values",label,result,flush=True)
    admits = all(x["admission"]["passed"] for x in rows.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":sum(p.numel() for p in model.parameters()),
         "intermediate_sizes_after":[l.mlp.gate_proj.out_features for l in model.model.layers],
         "fit_schedule_sha256":sha256(lock),"native_probes":rows,"admitted_for_export":admits})
    if admits:
        with patch.multiple(prior,REPORT=REPORT,WORK=WORK,ARM=ARM):
            prior.export(ranks,candidate,plan)
            net = prior.native(DEVICE)
            inputs = torch.tensor(next(iter(new_seq.values()))[:64],device=DEVICE)[None]
            with torch.inference_mode():
                logits = net(input_ids=inputs,use_cache=True)
                greedy = net.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),do_sample=False,max_new_tokens=8)
            if logits.logits.shape!=(1,64,151936) or greedy.shape!=(1,72):
                raise ValueError("Verified compact native reload generation shape changed")
            save(REPORT/"generation_probe.json",{"logits_shape":list(logits.logits.shape),"greedy_ids":greedy[0,-8:].tolist(),
                 "cached_prefix":logits.past_key_values.get_seq_length(),"construction_sha256":sha256(REPORT/"construction.json")})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("export","fresh","freeze","run","utility"))
    action = p.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if action=="export":
        plan,old,predecessor = freeze()
        lock = REPORT/"plan.json"
        if lock.exists() and read(lock)!=plan:
            raise ValueError("The new fixed orthogonal subspace plan changed")
        if not lock.exists():
            save(lock,plan)
        if (REPORT/"static_rank_transfer.json").exists():
            raise ValueError("Same-budget value route already evaluated")
        run(plan,old,predecessor)
    else:
        with patch.multiple(prior,REPORT=REPORT,OUT=OUT,STRICT=STRICT,WORK=WORK,ARM=ARM):
            prior.continue_gate(action)
