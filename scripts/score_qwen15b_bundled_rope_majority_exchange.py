"""Move most new FFN savings to exact-shape, physically compact Q/K bundles."""

import argparse
from collections import defaultdict
from hashlib import sha256 as digest
import json
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch
from torch import nn

import audit_qwen15b_qk_bundle_query_arithmetic as arithmetic
import score_qwen15b_bundled_rope_ffn_exchange as old
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_query_planes import BiasFilledQuery

SOURCE,VALUES,DEV,READOUT = old.SOURCE,old.VALUES,old.DEVICE,old.READOUT
REPORT = old.REPORT.with_name("qwen15b_rank128_bundled_rope_majority_exchange")
WORK = old.WORK.with_name(REPORT.name)
OUT,STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM = "rank128_value48_ffn132_bundle30"
TARGET = WORK/ARM
BUNDLES,FFN,TRIALS,MAX_LAYER = 30,20,3,2
SAVE_VALUES = BUNDLES*(old.REPEATS+1)*2*old.WIDTH+FFN*3*old.WIDTH
read = old.read


def freeze():
    prior = read(old.REPORT/"plan.json")
    origin = read(old.EXCHANGE.REPORT/"qualification_receipt.json")
    old_bundle = read(old.REPORT/"construction.json")
    _,registered,_,_ = old.previous.DEPTH.prior.calibration.inputs()
    if origin["qualification"]!="pass" or old_bundle["parameters"]!=origin["parameters"]-SAVE_VALUES:
        raise ValueError("Use unchanged fully qualified source and exact equal physical comparator")
    registry = ((VALUES.REPORT/"plan.json","data"),(SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
                (SOURCE.history.qp.REPORT/"plan.json","samples"),(SOURCE.history.REPORT/"plan.json","samples"),
                (SOURCE.REPORT/"plan.json","data"),(old.PRIOR.REPORT/"plan.json","samples"),
                (old.previous.BASE.REPORT/"plan.json","data"),(old.EXCHANGE.BASE_FOLD.REPORT/"plan.json","data"),
                (old.previous.tail.REPORT/"plan.json","data"),(old.EXCHANGE.REPORT/"plan.json","data"),
                (old.previous.REPORT/"plan.json","data"),(old.REPORT/"plan.json","data"))
    ids,prefixes,shingles = set(),set(),set()
    for file,k in registry:
        for groups in read(file)[k].values():
            for docs in groups.values():
                for x in docs:
                    if "id" in x:
                        ids.add(x["id"])
                        prefixes.add(x["normalized_prefix_sha256"])
                    shingles.update(VALUES.shingles(x["input_ids"]))
    for sources in registered.values():
        for rows in sources.values():
            for tokens in rows:
                shingles.update(VALUES.shingles(tokens))
    natural = old.EXCHANGE.REPORT/"fresh_capacity_screen/protocol.json"
    with (patch.object(SOURCE.fresh.S.scorer,"OUT",natural.parent),
          patch.object(SOURCE.fresh.S.replay,"save",lambda *_args,**_kwargs:None)):
        _,old_cases,_ = SOURCE.fresh.S.replay.prepare_replay()
    for docs in old_cases.values():
        for ident,tokens in docs:
            ids.add(ident)
            shingles.update(VALUES.shingles(tokens))
    for ident,tokens in SOURCE.history.old_natural_inputs():
        ids.add(ident)
        shingles.update(VALUES.shingles(tokens))
    tok = Tokenizer.from_file(str(Path(prior["start"]["path"])/"tokenizer.json"))
    fresh = {k:[] for k in old.PRIOR.DOMAINS}
    for d,paths in VALUES.SOURCES.items():
        per = 12 if d=="web" else 2
        for j,path in enumerate((*paths,paths[0])):
            need = per if j<len(paths) else len(paths)*per-len(fresh[d])
            if not need:
                continue
            records = [json.loads(line) for line in path.read_text().splitlines()]
            salt = f"qwen-rope-majority30-ffn20-v1/{d}/{path}/"
            found = 0
            for doc in sorted(records,key=lambda r:digest((salt+r["id"]).encode()).digest()):
                key = digest(VALUES.text_key(doc["text"]).encode()).hexdigest()
                if doc["id"] in ids or key in prefixes:
                    continue
                tokens = tok.encode(doc["text"],add_special_tokens=False).ids[:256]
                win = VALUES.shingles(tokens)
                if len(tokens)!=256 or win & shingles:
                    continue
                fresh[d].append({"id":doc["id"],"input_ids":tokens,"path":str(path),"normalized_prefix_sha256":key,
                                 "source_text_sha256":digest(doc["text"].encode()).hexdigest()})
                ids.add(doc["id"])
                prefixes.add(key)
                shingles.update(win)
                found += 1
                if found==need:
                    break
            if found!=need and (d=="web" or j==len(paths)):
                raise ValueError(f"Insufficient genuinely new {d} samples: {path}")
    train = {d:[{"input_ids":seq} for seq in g["fit"]] for d,g in registered.items()}
    refs = (Path(__file__),Path(old.__file__),Path(arithmetic.__file__),Path(old.previous.__file__),
            Path(old.previous.DEPTH.prior.calibration.__file__),natural,old.REPORT/"construction.json",
            old.REPORT/"query_arithmetic_audit/summary.json",old.EXCHANGE.REPORT/"qualification_receipt.json",
            old.EXCHANGE.REPORT/"construction.json",*(p for p,_ in registry),*(p for a in VALUES.SOURCES.values() for p in a))
    plan = {"start":prior["start"],"teacher":prior["teacher"],"teacher_parameters":prior["teacher_parameters"],
            "parameters":origin["parameters"]-SAVE_VALUES,"new_removed_parameters":SAVE_VALUES,
            "source_sha256":{str(p):sha256(p) for p in refs},
            "data":{"fit":{d:[*rows,*train[d]] for d,rows in prior["data"]["fit"].items()},"blind_probe":fresh},
            "fixed_FFN20_training_prefix":prior["FFN_train_only_prefix_packs"][:FFN//4],
            "source_K_fit_1344":prior["data"]["fit"],"separate_registered_joint_FIT_3584":train,"new_training_tokens":0,
            "weights":"30 shared K complete zero planes and six corresponding Q physical planes per group, "
                      "plus 20 FFN channels frozen in the first five training-only packs of the original 160 FFN plan. "
                      "Restore other 84 of prior 104 FFN. Inactive K biases exactly zero. Original Q biases unchanged. "
                      "Recreate original Q and K GEMM shapes per execution with zero temporary rows, no nonzero "
                      "teacher rows at inference, no duplicate persistent tensors. First projection and original vocabulary unchanged.",
            "selection":"Recompute the prior real causal six-head O response and risk shortlist on 1344 registered FIT "
                       "positions in the lighter FFN20 condition. Max two distinct bundles per layer, excluding the first. "
                       "Greedily choose one against the current physically modified native model from three lowest "
                       "remaining local-risk bundles at distinct layers; score full vocab on a separate registered "
                       "3584 FIT tokens. Prioritize true NLL domain/macro excess against the qualified parent FIT loss "
                       "and the worst-document C4/global KL against the old qualified 3.109 source. Exact fixed "
                       "30-group outcome and no fold, weight updating or use of any old/new probe labels.",
            "samples":"24 new C4 (12 per source) plus 24 in six other domains; preserve old dedup and use Wiki fallback only for non-C4.",
            "gates":"The sole real final candidate must pass both new short probe and original fixed probe at .005 "
                    "max domain NLL, .002 macro, .003 max domain KL. Then original gated natural/800/formal remain in force."}
    lock = REPORT/"plan.json"
    if lock.exists():
        if read(lock)!=plan:
            raise ValueError("The prelocked stronger same-budget protocol changed")
    else:
        save(lock,plan)
    return plan,registered


def masks(bundles):
    q,k=[],[]
    for group,plane in bundles:
        qs,ks = old.groups_for((group,plane))
        q.extend(qs)
        k.extend(ks)
    return sorted(q),sorted(k)


def structure(model,value_widths):
    old.plain_value_setup(model,value_widths)
    spec = getattr(model.config,old.FIELD)
    if spec[0] is not None or len(spec)!=len(model.model.layers):
        raise ValueError("Unsupported bundled native metadata or altered first input-complement layer")
    for layer,groups in zip(model.model.layers,spec,strict=True):
        if groups is None:
            continue
        a = layer.self_attn
        for name,h,planes in zip(("q_proj","k_proj"),(old.HEADS,old.GROUPS),masks(groups),strict=True):
            prior = getattr(a,name)
            thin = BiasFilledQuery(old.WIDTH,h,old.DIM,planes,device=prior.weight.device,dtype=prior.weight.dtype)
            setattr(a,name,arithmetic.DenseShapeQuery(thin))


def native(device):
    case = read(REPORT/"construction.json")
    runtime = Path(case["path"])/"qk_shape_runtime.json"
    if sha256(runtime)!=case["exact_shape_runtime_sha256"]:
        raise ValueError("Default exact GEMM shape metadata changed")
    with patch.object(old.value_loader,"install_modules",structure):
        return old.value_loader.load_qwen_rank128_compact_value(case["path"],device,SOURCE.STATE)


def set_layer(net, qk, i,mask, pad, key_only=False):
    current = net.model.layers[i].self_attn
    if not mask:
        current.q_proj,current.k_proj = qk[i]
        return
    for j,(name,h,coords,initial) in enumerate(zip(("q_proj","k_proj"),(old.HEADS,old.GROUPS),masks(mask),qk[i],strict=True)):
        if j==0 and key_only:
            setattr(current,name,initial)
            continue
        bias = initial.bias.detach().clone()
        layer = BiasFilledQuery(old.WIDTH,h,old.DIM,coords,device=DEV,dtype=torch.bfloat16)
        weight = initial.weight.detach()
        if j==1:
            zero = torch.tensor([g*old.DIM+axis+off for g,axis in mask for off in (0,old.HALF)],device=DEV)
            bias.index_fill_(0,zero,0)
        layer.weight = nn.Parameter(weight.index_select(0,layer.keep).contiguous(),requires_grad=False)
        layer.bias = nn.Parameter(bias,requires_grad=False)
        setattr(current,name,arithmetic.DenseShapeQuery(layer) if pad else layer)


def select(net,initial,local,reference):
    truth = old.previous.tail.measure_decision(net,reference)
    chosen, remaining, reports = defaultdict(list),list(local),[]
    for step in range(BUNDLES):
        alternatives, active = [],set()
        for item in remaining:
            i=item["layer"]-1
            if i in active or len(chosen[i])>=MAX_LAYER:
                continue
            i_axis = (item["kv_group"],item["plane"])
            if i_axis in chosen[i]:
                continue
            active.add(i)
            set_layer(net,initial,i,[*chosen[i],i_axis],True)
            rows = old.previous.tail.measure_decision(net,reference)
            alternatives.append({"item":item,"score":old.previous.objective(rows,truth),"actual_documents":rows})
            set_layer(net,initial,i,chosen[i],True)
            if len(alternatives)==TRIALS:
                break
        winner = min(alternatives,key=lambda x:(*x["score"],x["item"]["score"],x["item"]["layer"]))
        item = winner["item"]
        i = item["layer"]-1
        chosen[i].append((item["kv_group"],item["plane"]))
        set_layer(net,initial,i,chosen[i],True)
        remaining.remove(item)
        reports.append({"step":step+1,"selected":item,"fit_score":winner["score"],"trials":alternatives})
        print("Actual sequential full-vocab shared K bundle",step+1,item["layer"],winner["score"],flush=True)
    return {i:v for i,v in chosen.items() if v},reports


def restore_main_ffn(net,plan):
    by_layer = defaultdict(list)
    for item in plan["fixed_FFN20_training_prefix"]:
        group = item["selected"]
        by_layer[group["layer"]].extend(group["channels"])
    if sum(map(len,by_layer.values()))!=FFN:
        raise ValueError("Wrong number of retained experimental FFN cuts")
    fs = {i:{n:getattr(net.model.layers[i].mlp,n).weight.detach() for n in old.EXCHANGE.NAMES} for i in by_layer}
    for i,m in by_layer.items():
        old.previous.materialize(net,i,fs,m)
    return dict(by_layer)


def run(plan,original):
    make = lambda:old.value_loader.load_qwen_rank128_compact_value(plan["start"]["path"],DEV,SOURCE.STATE)
    net,parent = make(),make()
    ffn = restore_main_ffn(net,plan)
    base_qk = {i:(layer.self_attn.q_proj,layer.self_attn.k_proj) for i,layer in enumerate(net.model.layers)}
    source = plan["source_K_fit_1344"]
    sample = VALUES.sequence_inputs(source)
    layers = old.captures(net,sample)
    _,local = old.choose(old.local_scores(net,layers))
    del layers
    teacher = old.EXCHANGE.QUALIFIED.native(DEV)
    ref = old.previous.tail.decision_reference(teacher,old.previous.tail.decision_batches(plan["separate_registered_joint_FIT_3584"]))
    selected, history = select(net,base_qk,local,ref)
    del ref
    assert sum(map(len,selected.values()))==BUNDLES and 0 not in selected and sum(p.numel() for p in net.parameters())==plan["parameters"]
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"physical_FFN20":ffn,
         "local_risk":local,"real_sequential_full_vocabulary":history,"exact_selected_KV_planes":selected})
    with patch.multiple(old,REPORT=REPORT,TARGET=TARGET,SAVE_VALUES=SAVE_VALUES):
        old.export(net,plan,selected,ffn)
    side = TARGET/"qk_shape_runtime.json"
    save(side,{"mode":"full_BF16_GEMM_transient_zero_scatter","Q_shape":[1536,1536],"K_shape":[256,1536],
         "no_duplicate_persistent_weights":True,"not_quantized":True,"shortened_tensor_budget":plan["parameters"]})
    info = read(REPORT/"construction.json")
    save(REPORT/"construction.json",{**info,"exact_shape_runtime_sha256":sha256(side)})
    candidate = native(DEV)
    x = torch.tensor(list(sample.values())[:2],device=DEV)
    scratch = make()
    restore_main_ffn(scratch,plan)
    qk = {i:(layer.self_attn.q_proj,layer.self_attn.k_proj) for i,layer in enumerate(scratch.model.layers)}
    for i,bundles in selected.items():
        set_layer(scratch,qk,i,bundles,True,key_only=True)
    with torch.inference_mode():
        actual = candidate(input_ids=x,use_cache=True)
        original_bf16 = scratch(input_ids=x,use_cache=True)
        mem = net(input_ids=x,use_cache=True)
        cache_equal = all(torch.equal(a.view(torch.int16),b.view(torch.int16))
                          for left,right in zip(actual.past_key_values.layers,original_bf16.past_key_values.layers,strict=True)
                          for a,b in ((left.keys,right.keys),(left.values,right.values)))
        bits = torch.equal(actual.logits.view(torch.int16),original_bf16.logits.view(torch.int16))
        same_export = torch.equal(actual.logits.view(torch.int16),mem.logits.view(torch.int16))
        response = candidate.generate(input_ids=x[:1,:64],attention_mask=torch.ones_like(x[:1,:64]),
                                      do_sample=False,max_new_tokens=8)
    if not bits or not same_export or not cache_equal or response.shape!=(1,72):
        raise ValueError("The saved Q/K bundle artifact failed exact native reference arithmetic or reload")
    save(REPORT/"generation_probe.json",{"native_Padded_K_only_logits_bitwise":bits,"in_memory_compact_QK_logits_bitwise":same_export,
         "native_KV_all_layers_bitwise":cache_equal,"shape":list(actual.logits.shape),"recorded_ids":response[0,-8:].tolist(),
         "construction_sha256":sha256(REPORT/"construction.json")})
    del net,actual,mem,original_bf16
    # Retain the matched 20-FFN-only arm by restoring the original K projections.
    for i,(_,key) in qk.items():
        scratch.model.layers[i].self_attn.k_proj = key
    previous = old.native(DEV)
    for i in read(old.REPORT/"fit_schedule.json")["12_KV_shared_bundles"]:
        module = previous.model.layers[int(i)].self_attn
        module.q_proj = arithmetic.DenseShapeQuery(module.q_proj)
    arms = {"qualified_3p1762":parent,"FFN20_only":scratch,
            "same_budget_QK12_FFN104_exact_Q":previous,"QK30_FFN20_exact_QK":candidate}
    panels = (("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
              ("original_probe",{(d,j+1):xs for d,g in original.items() for j,xs in enumerate(g["probe"])}))
    result={}
    for label,seqs in panels:
        anchor = READOUT.run_reference(teacher,seqs,DEV)
        raw={}
        for role,model in arms.items():
            n=sum(p.numel() for p in model.parameters())
            target={"qualified_3p1762":plan["start"]["parameters"],"FFN20_only":plan["start"]["parameters"]-20*4608}.get(role,plan["parameters"])
            if n!=target:
                raise ValueError(f"Wrong measured physical shape for {role}")
            raw[role]=READOUT.measure(model,role,DEV,seqs,anchor)
        del anchor
        stats=VALUES.by_domain(seqs,raw)
        gates={k:VALUES.verdict({d:{"constrained":row[k]} for d,row in stats.items()}) for k in arms}
        dest=REPORT/f"{label}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(dest,[x for rows in raw.values() for x in rows])
        result[label]={"native_probe_each_domain":stats,"gates":gates,"raw_sha256":sha256(dest)}
        print("Shift majority budget into exact-shape K/Q",label,gates,flush=True)
    passed=all(x["gates"]["QK30_FFN20_exact_QK"]["passed"] for x in result.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],
         "fit_schedule_sha256":sha256(REPORT/"fit_schedule.json"),"native_probes":result,
         "admitted_for_export":passed,"admitted_for_natural_qualification":passed})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","export","fresh","run","utility"))
    args=p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if args.action in ("freeze","export"):
        settings=freeze()
        if args.action=="export" and not (REPORT/"static_rank_transfer.json").exists():
            run(*settings)
    else:
        with patch.multiple(SOURCE,REPORT=REPORT,WORK=WORK,OUT=OUT,STRICT=STRICT,ARM=ARM,native=native):
            SOURCE.continue_gate(args.action)
