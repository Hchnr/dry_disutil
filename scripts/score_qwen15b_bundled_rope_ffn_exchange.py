"""Pay for restored FFN width with zero-key RoPE planes and their six Q planes."""

import argparse
from contextlib import ExitStack
from hashlib import sha256 as digest
import json
from pathlib import Path
import shutil
from unittest.mock import patch

from safetensors.torch import load_file,save_file
from tokenizers import Tokenizer
import torch
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

import score_qwen15b_sequential_ffn_capacity_step as previous
from drydistill import qwen_rank128_compact_value as value_loader
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_query_planes import BiasFilledQuery


SOURCE,EXCHANGE,VALUES,READOUT = previous.SOURCE,previous.exchange,previous.VALUES,previous.READOUT
PRIOR,DEVICE = previous.PRIOR,previous.DEVICE
REPORT = previous.REPORT.with_name("qwen15b_rank128_bundled_rope_ffn_exchange")
WORK = previous.WORK.with_name(REPORT.name)
OUT,STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM = "rank128_value48_ffn216_bundle12"
TARGET = WORK/ARM
WIDTH,HEADS,GROUPS,DIM = 1536,12,2,128
REPEATS,HALF = HEADS//GROUPS,DIM//2
BUNDLES,FFN_ROWS,SHORT = 12,104,8
SAVE_VALUES = BUNDLES*(1+REPEATS)*2*WIDTH+FFN_ROWS*3*WIDTH
FIELD = "drydistill_qwen_zero_key_plane_bundles"
read = previous.read
plain_value_setup = value_loader.install_modules


def freeze():
    initial = read(EXCHANGE.REPORT/"construction.json")
    issued = read(EXCHANGE.REPORT/"qualification_receipt.json")
    failed = read(previous.REPORT/"construction.json")
    prior_fit = read(previous.REPORT/"fit_schedule.json")
    previous_scope = read(previous.REPORT/"plan.json")
    geom = read(PRIOR.REPORT/"plan.json")["samples"]["fit"]
    _,registered,_,_ = previous.DEPTH.prior.calibration.inputs()
    if (initial["parameters"]!=issued["parameters"] or issued["qualification"]!="pass"
            or initial["parameters"]-SAVE_VALUES!=failed["parameters"]
            or prior_fit["plan_sha256"]!=sha256(previous.REPORT/"plan.json")):
        raise ValueError("Changed eligible qualified parent, fixed equal-budget control or train-only 104 FFN prefix")
    scopes = ((VALUES.REPORT/"plan.json","data"),(SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
              (SOURCE.history.qp.REPORT/"plan.json","samples"),(SOURCE.history.REPORT/"plan.json","samples"),
              (SOURCE.REPORT/"plan.json","data"),(PRIOR.REPORT/"plan.json","samples"),(previous.BASE.REPORT/"plan.json","data"),
              (EXCHANGE.BASE_FOLD.REPORT/"plan.json","data"),(previous.tail.REPORT/"plan.json","data"),
              (EXCHANGE.REPORT/"plan.json","data"),(previous.REPORT/"plan.json","data"))
    ids,prefixes,windows = set(),set(),set()
    for file,key in scopes:
        for group in read(file)[key].values():
            for docs in group.values():
                for r in docs:
                    if "id" in r:
                        ids.add(r["id"])
                        prefixes.add(r["normalized_prefix_sha256"])
                    windows.update(VALUES.shingles(r["input_ids"]))
    for group in registered.values():
        for docs in group.values():
            for r in docs:
                windows.update(VALUES.shingles(r))
    for identifier,tokens in SOURCE.history.old_natural_inputs():
        ids.add(identifier)
        windows.update(VALUES.shingles(tokens))
    natural = EXCHANGE.REPORT/"fresh_capacity_screen/protocol.json"
    with (patch.object(SOURCE.fresh.S.scorer,"OUT",natural.parent),
          patch.object(SOURCE.fresh.S.replay,"save",lambda *_args,**_kwargs:None)):
        _,old_natural,_ = SOURCE.fresh.S.replay.prepare_replay()
    for rows in old_natural.values():
        for ident,tokens in rows:
            ids.add(ident)
            windows.update(VALUES.shingles(tokens))
    tok = Tokenizer.from_file(str(Path(initial["path"])/"tokenizer.json"))
    new = {d:[] for d in PRIOR.DOMAINS}
    for d,paths in VALUES.SOURCES.items():
        tiled = 12 if d=="web" else 2
        for j,path in enumerate((*paths,paths[0])):
            needed = tiled if j<len(paths) else len(paths)*tiled-len(new[d])
            if not needed:
                continue
            salt = f"qwen-rope-bundle12-ffn104-v1/{d}/{path}/"
            candidates = [json.loads(l) for l in path.read_text().splitlines()]
            selected = 0
            for doc in sorted(candidates,key=lambda r:digest((salt+r["id"]).encode()).digest()):
                key = digest(VALUES.text_key(doc["text"]).encode()).hexdigest()
                if doc["id"] in ids or key in prefixes:
                    continue
                seq = tok.encode(doc["text"],add_special_tokens=False).ids[:256]
                sh = VALUES.shingles(seq)
                if len(seq)!=256 or sh & windows:
                    continue
                new[d].append({"id":doc["id"],"input_ids":seq,"path":str(path),"normalized_prefix_sha256":key,
                               "source_text_sha256":digest(doc["text"].encode()).hexdigest()})
                ids.add(doc["id"])
                prefixes.add(key)
                windows.update(sh)
                selected+=1
                if selected==needed:
                    break
            if selected!=needed and (d=="web" or j==len(paths)):
                raise ValueError(f"No independent remaining {d} cohort in {path}")
    refs = (Path(__file__),Path(previous.__file__),Path(EXCHANGE.__file__),Path(READOUT.__file__),natural,
            Path("src/drydistill/qwen_query_planes.py"),Path("src/drydistill/qwen_rank128_compact_value.py"),
            EXCHANGE.REPORT/"qualification_receipt.json",EXCHANGE.REPORT/"construction.json",
            previous.REPORT/"construction.json",previous.REPORT/"fit_schedule.json",*(p for p,_ in scopes),
            *(p for paths in VALUES.SOURCES.values() for p in paths))
    plan = {"source_sha256":{str(p):sha256(p) for p in refs},"start":initial,"teacher":previous_scope["teacher"],
            "teacher_parameters":previous_scope["teacher_parameters"],"parameters":failed["parameters"],
            "data":{"blind_probe":new,"fit":{d:[{**r,"input_ids":r["input_ids"][:96]} for r in rows] for d,rows in geom.items()}},
            "old_equal_budget":failed,"FFN_train_only_prefix_packs":prior_fit["true_readout_iterated"][:FFN_ROWS//4],
            "physical_new_param_saving":SAVE_VALUES,
            "method":"Original qualified 3.1762 body. Keep the first 26 four-channel groups already selected on training "
                     "only by the previous 160-FFN experiment; restore the last 56 physical FFN channels. On that "
                     "context, shortlist 8 shared key planes per KV group with weights' K plane energy times the sum "
                     "of energies of the six corresponding Q planes. Evaluate each complete two-coordinate K removal "
                     "with actual native BF16 Q/K/V plus RoPE, causal probability and full cross-head O response. "
                     "Risk is the worst domain after mixing 75% normalized projected response energy and 25% "
                     "normalized actual softmax KL. Choose the lowest risk at most one bundle per layer, excluding "
                     "the first layer. The key plane bias is zero, and all 6 Q heads' complete matching planes "
                     "have no mathematical logit contribution. Delete those 12 Q rows plus 2 K rows physically; "
                     "unchanged Q bias slots stay. Exact 12*21504+104*4608 =737280 saved from 3.1762.",
            "control":"Exact matched pure FFN160 prior failed checkpoint, re-evaluated on new documents only after freeze, "
                      "qualified parent and partial fixed FFN104. K-only vs real K+Q structural comparison on retained "
                      "calibration prefixes independently audits physical GEMM numerical impact.",
            "fit_actual_inputs":1344,"new_fit_texts":0,
            "gate":"Both new independently paired short probe (fresh C4 24 and six other domains 24) and old PROBE "
                   "must pass original .005 domains/.002 macro NLL and .003 domain full vocab KL vs 3.109 anchor. "
                   "Only then inherited natural high-tail qualification, original 800 and official utility."}
    lock = REPORT/"plan.json"
    if lock.exists():
        if read(lock)!=plan:
            raise ValueError("Frozen GQA bundle exchange plan changed")
    else:
        save(lock,plan)
    return plan,registered,geom


def groups_for(bundle):
    group,plane = bundle
    return [head*HALF+plane for head in range(group*REPEATS,(group+1)*REPEATS)], [group*HALF+plane]


def setup_and_value(model,value_widths):
    plain_value_setup(model,value_widths)
    schedule = getattr(model.config,FIELD)
    if len(schedule)!=len(model.model.layers) or schedule[0] is not None:
        raise ValueError("Invalid full metadata or changed input-complement first layer")
    for layer,bundle in zip(model.model.layers,schedule,strict=True):
        if bundle is None:
            continue
        for name,heads,planes in zip(("q_proj","k_proj"),(HEADS,GROUPS),groups_for(bundle),strict=True):
            block = layer.self_attn
            old = getattr(block,name)
            setattr(block,name,BiasFilledQuery(WIDTH,heads,DIM,planes,device=old.weight.device,dtype=old.weight.dtype))


def native(device):
    record = read(REPORT/"construction.json")
    with patch.object(value_loader,"install_modules",setup_and_value):
        return value_loader.load_qwen_rank128_compact_value(record["path"],device,SOURCE.STATE)


@torch.inference_mode()
def captures(net, sequences):
    layer_data,cache = [dict() for _ in range(28)],[dict() for _ in range(28)]
    name = None
    def install(i, layer,stack):
        a = layer.self_attn
        def projection(typ):
            def observed(_module,_args,out):
                if out.dtype!=torch.bfloat16:
                    raise ValueError("Expected native BF16 Q/K/V setup")
                cache[i][typ] = out[0].detach()
            return observed
        def finish(_module,_args,kw,result):
            cache[i]["rope"] = kw["position_embeddings"]
            cache[i]["output"] = result[0][0].detach()
            layer_data[i][name] = cache[i].copy()
            cache[i].clear()
        for kind in ("q","k","v"):
            stack.enter_context(getattr(a,kind+"_proj").register_forward_hook(projection(kind)))
        stack.enter_context(a.register_forward_hook(finish,with_kwargs=True))
    with ExitStack() as stack:
        for i,l in enumerate(net.model.layers):
            if i:
                install(i,l,stack)
        for name,seq in sequences.items():
            net.model(input_ids=torch.tensor(seq,device=DEVICE)[None],use_cache=False)
    return layer_data


@torch.inference_mode()
def local_scores(net,observations):
    outputs = []
    for i in range(1,len(observations)):
        attention = net.model.layers[i].self_attn
        q_energy = attention.q_proj.weight.float().square().sum(1).view(GROUPS,REPEATS,DIM)
        k_energy = attention.k_proj.weight.float().square().sum(1).view(GROUPS,DIM)
        q = (q_energy[:,:,:HALF]+q_energy[:,:,HALF:]).sum(1)
        k = k_energy[:,:HALF]+k_energy[:,HALF:]
        shortlist = (q*k).argsort(stable=True)[:,:SHORT]
        dense = torch.zeros((WIDTH,HEADS*DIM),device=DEVICE)
        if hasattr(attention.o_proj,"keep"):
            dense[:,attention.o_proj.keep] = attention.o_proj.weight.float()
        else:
            dense = attention.o_proj.weight.float()
        per_doc = []
        for key,t in observations[i].items():
            s = len(t["q"])
            Q = t["q"].view(1,s,HEADS,DIM).transpose(1,2)
            K = t["k"].view(1,s,GROUPS,DIM).transpose(1,2)
            Q,K = apply_rotary_pos_emb(Q,K,*t["rope"])
            Q,K = Q[0].float().reshape(GROUPS,REPEATS,s,DIM),K[0].float()
            V = t["v"].view(s,GROUPS,DIM).permute(1,0,2).float()
            fut = torch.ones((s,s),device=DEVICE,dtype=torch.bool).triu(1)
            div, response = [],[]
            energy = t["output"].float().square().sum().clamp_min(1e-20)
            for g,plane in enumerate(shortlist):
                Q0,K0,V0 = Q[g],K[g],V[g]
                full = ((Q0@K0.T)*DIM**-.5).masked_fill(fut,-torch.inf)
                p = full.softmax(-1)
                effect = sum(Q0[:,:,x].permute(2,0,1)[...,None]*K0[:,x].T[:,None,None,:] for x in (plane,plane+HALF))
                effect = effect * DIM**-.5
                removed = full[None]-effect
                qnew = removed.softmax(-1)
                kl = (effect*p[None]).sum(-1)+removed.logsumexp(-1)-full.logsumexp(-1)[None]
                change = (qnew-p[None])@V0
                mixed = change.transpose(1,2).reshape(SHORT,s,-1)
                O = dense[:,g*REPEATS*DIM:(g+1)*REPEATS*DIM]
                e = (mixed@O.T).square().sum((1,2))/energy
                div.append(kl.clamp_min(0).mean((1,2)))
                response.append(e)
            per_doc.append((key[0],torch.stack(div),torch.stack(response)))
        regions = [torch.stack([(torch.stack([r[1] for r in per_doc if r[0]==d]).mean(0)),
                                (torch.stack([r[2] for r in per_doc if r[0]==d]).mean(0))]) for d in PRIOR.DOMAINS]
        outputs.append((i,shortlist,torch.stack(regions)))
        print("Native measured GQA key-plane bundle risk",i+1,flush=True)
    return outputs


def choose(scores):
    scale = torch.stack([r[2] for r in scores]).mean((0,3,4)).clamp_min(1e-20)
    table = []
    for layer, shortlist, per_domain in scores:
        normalized = per_domain / scale[:,:,None,None]
        worst = (.25*normalized[:,0]+.75*normalized[:,1]).amax(0)
        for g,axis in enumerate(shortlist.tolist()):
            for j,k in enumerate(axis):
                table.append((float(worst[g,j]),layer,g,k,per_domain[:,:,g,j].tolist()))
    table.sort()
    fixed = {}
    for risk,layer,g,k,checks in table:
        if layer not in fixed:
            fixed[layer] = (g,k)
        if len(fixed)==BUNDLES:
            break
    return fixed, [{"layer":i+1,"kv_group":g,"plane":k,"score":risk,"domains_KL_and_output_sq":v,
                     "chosen":fixed.get(i)==(g,k)} for risk,i,g,k,v in table]


def alter(net,schedule,both):
    for i,bundle in schedule.items():
        layer = net.model.layers[i].self_attn
        spec = list(zip(("q_proj","k_proj"),(HEADS,GROUPS),groups_for(bundle),strict=True))
        for name,heads,planes in (spec if both else spec[1:]):
            before = getattr(layer,name)
            target = BiasFilledQuery(WIDTH,heads,DIM,planes,device=DEVICE,dtype=torch.bfloat16)
            target.weight = nn.Parameter(before.weight.detach().index_select(0,target.keep).contiguous(),requires_grad=False)
            bias = before.bias.detach().clone()
            if name=="k_proj":
                g,ax = bundle
                bias[g*DIM+ax] = 0.
                bias[g*DIM+ax+HALF] = 0.
            target.bias = nn.Parameter(bias,requires_grad=False)
            setattr(layer,name,target)


def export(net,plan,schedule,ffn):
    base = Path(plan["start"]["path"])
    TARGET.mkdir(exist_ok=True)
    state = load_file(base/"model.safetensors")
    edited = {}
    for i in ffn:
        module = net.model.layers[i].mlp
        for key in EXCHANGE.NAMES:
            edited[f"model.layers.{i}.mlp.{key}.weight"] = getattr(module,key).weight.detach().cpu().contiguous()
    for i in schedule:
        layer = net.model.layers[i].self_attn
        prefix = f"model.layers.{i}.self_attn"
        for key in ("q_proj","k_proj"):
            tensor = getattr(layer,key)
            edited[f"{prefix}.{key}.weight"] = tensor.weight.detach().cpu().contiguous()
            edited[f"{prefix}.{key}.bias"] = tensor.bias.detach().cpu().contiguous()
    savings = sum(state[k].numel()-v.numel() for k,v in edited.items())
    if savings!=SAVE_VALUES or any(t.dtype!=torch.bfloat16 for t in edited.values()):
        raise ValueError("The experiment did not actually save the prelocked Q/K and FFN dimensions")
    state.update(edited)
    for file in (*previous.DEPTH.prior.ASSETS,"vocabulary.safetensors"):
        shutil.copyfile(base/file,TARGET/file)
    table = [list(schedule[i]) if i in schedule else None for i in range(28)]
    shape = [layer.mlp.gate_proj.out_features for layer in net.model.layers]
    save(TARGET/"config.json",{**read(base/"config.json"),"intermediate_sizes":shape,FIELD:table})
    save(TARGET/"mapping.json",{**read(base/"mapping.json"),"parameters":plan["parameters"]})
    temporary = TARGET/"model.partial"
    save_file(state,temporary,metadata={"format":"pt"})
    temporary.replace(TARGET/"model.safetensors")
    verify = load_file(TARGET/"model.safetensors")
    if not all(verify[k].view(torch.int16).equal(v.view(torch.int16)) for k,v in state.items()):
        raise ValueError("BF16 values were not preserved exactly on disk")
    count = sum(x.numel() for x in state.values())+sum(x.numel() for x in load_file(TARGET/"vocabulary.safetensors").values())
    files = {file:sha256(TARGET/file) for file in (*previous.DEPTH.prior.FILES,"vocabulary.safetensors")}
    if count!=plan["parameters"] or any(files[f]!=plan["start"]["files"][f] for f in ("vocabulary.safetensors","tokenizer.json")):
        raise ValueError("Dry physical Q/K/FFN file count or original vocabulary hash changed")
    save(TARGET/SOURCE.MANIFEST,{**read(SOURCE.RELEASE),"tensor_and_mapping_sha256":files,"parameters":count})
    save(REPORT/"construction.json",{**plan["start"],"path":str(TARGET),"parameters":count,"files":files,
         "plan_sha256":sha256(REPORT/"plan.json"),"qk_shared_zero_plane_bundles":table,
         "ffn_intermediate_sizes":shape,"physical_BF16_payload_bytes_saved":2*savings,"verified_tensors":len(verify),
         "input_complement_manifest_sha256":sha256(TARGET/SOURCE.MANIFEST)})


def run(plan,registered,geom):
    Source = Path(plan["start"]["path"])
    net = value_loader.load_qwen_rank128_compact_value(Source,DEVICE,SOURCE.STATE)
    parent = value_loader.load_qwen_rank128_compact_value(Source,DEVICE,SOURCE.STATE)
    ffn = {}
    for entry in plan["FFN_train_only_prefix_packs"]:
        p = entry["selected"]
        ffn.setdefault(p["layer"],[]).extend(p["channels"])
    if sum(map(len,ffn.values()))!=FFN_ROWS:
        raise ValueError("Incorrect locked train-only 104-channel FFN prefix")
    original = {i:{key:getattr(net.model.layers[i].mlp,key).weight.detach() for key in EXCHANGE.NAMES} for i in ffn}
    for i,rows in ffn.items():
        previous.materialize(net,i,original,rows)
    reduced = value_loader.load_qwen_rank128_compact_value(Source,DEVICE,SOURCE.STATE)
    for i,rows in ffn.items():
        previous.materialize(reduced,i,original,rows)
    sample = VALUES.sequence_inputs(plan["data"]["fit"])
    buffers = captures(net,sample)
    hits,risk = choose(local_scores(net,buffers))
    del buffers
    if len(hits)!=BUNDLES or 0 in hits:
        raise ValueError("Incorrect protected first layer or total bundle cost")
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"12_KV_shared_bundles":hits,
         "full_candidate_risk_Fisher_and_actual_O":risk,"same_base_fixed_104_FFN":ffn})
    alter(reduced,hits,False)
    alter(net,hits,True)
    export(net,plan,hits,ffn)
    candidate = native(DEVICE)
    scope = torch.tensor(list(sample.values()),device=DEVICE)
    with torch.inference_mode():
        opt = candidate(input_ids=scope,use_cache=True)
        before = net(input_ids=scope,use_cache=True)
        key_only = reduced(input_ids=scope,use_cache=True)
        delta = opt.logits.float()-key_only.logits.float()
        local = key_only.logits.float()
        comparisons = {"shape":list(opt.logits.shape),"bitwise_load_logits":torch.equal(opt.logits.view(torch.int16),before.logits.view(torch.int16)),
            "K_only_vs_QK_unequal_logit_coordinates":int((opt.logits!=key_only.logits).sum()),
            "K_only_vs_QK_relative_logit_L2":float(delta.norm()/local.norm()),
            "K_only_vs_QK_logits_max_abs_difference":float(delta.abs().max()),
            "K_only_vs_QK_top1_equal":int((opt.logits.argmax(-1)==key_only.logits.argmax(-1)).sum())}
        greedy = candidate.generate(input_ids=scope[:1,:64],attention_mask=torch.ones_like(scope[:1,:64]),
                                    do_sample=False,max_new_tokens=8)
    if not comparisons["bitwise_load_logits"] or greedy.shape!=(1,72) or opt.logits.shape[-1]!=151936:
        raise ValueError("Reloaded combined real checkpoint differed in full logical output")
    save(REPORT/"generation_probe.json",{**comparisons,"greedy_tail_ids":greedy[0,-8:].tolist(),
         "cache_prefix":opt.past_key_values.get_seq_length(),"construction_sha256":sha256(REPORT/"construction.json")})
    del opt,before,key_only,delta,local,net
    # The K-only arm is only a numerical interface counterfactual, not an equal-parameter candidate.
    for i in hits:
        reduced.model.layers[i].self_attn.k_proj = parent.model.layers[i].self_attn.k_proj
    matched = value_loader.load_qwen_rank128_compact_value(plan["old_equal_budget"]["path"],DEVICE,SOURCE.STATE)
    teacher = EXCHANGE.QUALIFIED.native(DEVICE)
    controls = {"qualified_3p1762_parent":parent,"FFN104_partial":reduced,"same_budget_FFN160":matched,"QK_bundle_and_FFN104":candidate}
    counts_goal = (plan["start"]["parameters"],plan["start"]["parameters"]-FFN_ROWS*3*WIDTH,plan["parameters"],plan["parameters"])
    panels = (("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
              ("original_probe",{(d,j+1):v for d,g in registered.items() for j,v in enumerate(g["probe"])}))
    rv = {}
    for label,seqs in panels:
        ref = READOUT.run_reference(teacher,seqs,DEVICE)
        raw, actual = {},{}
        for (arm,model),goal in zip(controls.items(),counts_goal,strict=True):
            size = sum(p.numel() for p in model.parameters())
            if size!=goal:
                raise ValueError(f"Physical budget mismatch {arm}: {size} vs {goal}")
            actual[arm] = size
            raw[arm] = READOUT.measure(model,arm,DEVICE,seqs,ref)
        del ref
        stats = VALUES.by_domain(seqs,raw)
        verdicts = {role:VALUES.verdict({d:{"constrained":v[role]} for d,v in stats.items()}) for role in controls}
        csv_path = REPORT/f"{label}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(csv_path,[r for rows in raw.values() for r in rows])
        rv[label] = {"physical_counts":actual,"native_probe_each_domain":stats,"gates":verdicts,"raw_sha256":sha256(csv_path)}
        print("Actual matched QK/FFN bundle", label,verdicts,flush=True)
    admitted = all(v["gates"]["QK_bundle_and_FFN104"]["passed"] for v in rv.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],
         "native_probes":rv,"admitted_for_export":admitted,"admitted_for_natural_qualification":admitted,
         "fit_schedule_sha256":sha256(REPORT/"fit_schedule.json")})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","export","fresh","run","utility"))
    args = p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if args.action in ("freeze","export"):
        settings = freeze()
        if args.action=="export" and not (REPORT/"static_rank_transfer.json").exists():
            run(*settings)
    else:
        with patch.multiple(SOURCE,REPORT=REPORT,WORK=WORK,OUT=OUT,STRICT=STRICT,ARM=ARM,native=native):
            SOURCE.continue_gate(args.action)
