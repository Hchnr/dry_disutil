"""Exchange 48 restored V/O axes for 112 true Qwen FFN channels."""

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
import shutil
from unittest.mock import patch

from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch import nn

import score_qwen15b_ffn_weighted_merge_224 as weighted
import score_qwen15b_value_tail_guarded_fold as tail
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.width_search import optimal_widths


BASE,SOURCE,PRIOR,VALUES,READOUT = tail.BASE,tail.SOURCE,tail.PRIOR,tail.VALUES,tail.READOUT
QUALIFIED,DEPTH = weighted.qualified,weighted.DEPTH
BASE_FOLD = tail.fold
REPORT = tail.REPORT.with_name("qwen15b_rank128_value_ffn_capacity_exchange")
WORK = tail.WORK.with_name(REPORT.name)
OUT,STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM = "rank128_exchange_value48_ffn112"
TARGET = WORK/ARM
DEVICE,DIM = BASE.DEVICE,BASE.DIM
VALUE_AXES,FFN_ROWS,V_AXIS_COST,FFN_COST = 48,112,10753,4608
TENSOR_DELTA = VALUE_AXES*V_AXIS_COST+FFN_ROWS*FFN_COST
NAMES = ("gate_proj","up_proj","down_proj")
read = tail.read


def freeze():
    predecessor = read(tail.REPORT/"plan.json")
    current = read(BASE.REPORT/"plan.json")
    previous_value = read(BASE.REPORT/"frozen_rank_choices.json")
    prior_observations = ((VALUES.REPORT/"plan.json","data"),
                          (SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
                          (SOURCE.history.qp.REPORT/"plan.json","samples"),
                          (SOURCE.history.REPORT/"plan.json","samples"),
                          (SOURCE.REPORT/"plan.json","data"),(PRIOR.REPORT/"plan.json","samples"),
                          (BASE.REPORT/"plan.json","data"),(BASE_FOLD.REPORT/"plan.json","data"),
                          (tail.REPORT/"plan.json","data"))
    _,original,training_metadata,counts = DEPTH.prior.calibration.inputs()
    old_ids,prefixes,windows = set(),set(),set()
    for path,key in prior_observations:
        for groups in read(path)[key].values():
            for docs in groups.values():
                for doc in docs:
                    if "id" in doc:
                        old_ids.add(doc["id"])
                        prefixes.add(doc["normalized_prefix_sha256"])
                    windows.update(VALUES.shingles(doc["input_ids"]))
    for group in original.values():
        for docs in group.values():
            for ids in docs:
                windows.update(VALUES.shingles(ids))
    for sample,ids in SOURCE.history.old_natural_inputs():
        old_ids.add(sample)
        windows.update(VALUES.shingles(ids))
    tokenizer = Tokenizer.from_file(str(Path(current["start"]["path"])/"tokenizer.json"))
    fresh = {domain:[] for domain in PRIOR.DOMAINS}
    for domain,sources in VALUES.SOURCES.items():
        per_source = 12 if domain=="web" else 2
        for ordinal,path in enumerate((*sources,sources[0])):
            required = per_source if ordinal<len(sources) else len(sources)*per_source-len(fresh[domain])
            if not required:
                continue
            salt = f"qwen-v48-ffn112-exchange-v1/{domain}/{path}/"
            docs = [json.loads(line) for line in path.read_text().splitlines()]
            n = 0
            for doc in sorted(docs,key=lambda x:digest((salt+x["id"]).encode()).digest()):
                signature = digest(VALUES.text_key(doc["text"]).encode()).hexdigest()
                if doc["id"] in old_ids or signature in prefixes:
                    continue
                ids = tokenizer.encode(doc["text"],add_special_tokens=False).ids[:256]
                pieces = VALUES.shingles(ids)
                if len(ids)!=256 or pieces & windows:
                    continue
                fresh[domain].append({"id":doc["id"],"path":str(path),"input_ids":ids,
                                      "normalized_prefix_sha256":signature,
                                      "source_text_sha256":digest(doc["text"].encode()).hexdigest()})
                old_ids.add(doc["id"])
                prefixes.add(signature)
                windows.update(pieces)
                n += 1
                if n==required:
                    break
            if n!=required and (domain=="web" or ordinal==len(sources)):
                raise ValueError(f"Missing genuine independent {domain} records in {path}")
    if counts!={"fit":3584,"probe":3584} or current["parameters"]!=current["start"]["parameters"]-96*V_AXIS_COST:
        raise ValueError("The original FIT or V96 baseline count changed")
    if previous_value["interventions_sha256"]!=sha256(BASE.REPORT/"allocation_interventions.json"):
        raise ValueError("Original activation geometry ledger changed")
    refs = (Path(__file__),Path(BASE.__file__),Path(PRIOR.__file__),Path(weighted.__file__),Path(QUALIFIED.__file__),
            Path(DEPTH.__file__),Path(DEPTH.prior.calibration.__file__),Path(READOUT.__file__),
            BASE.REPORT/"allocation_interventions.json",BASE.REPORT/"frozen_rank_choices.json",
            BASE.REPORT/"omitted_axes_fp64.safetensors",weighted.REPORT/"fit_schedule.json",
            QUALIFIED.REPORT/"fit_merged_selection.json",QUALIFIED.REPORT/"qualification_receipt.json",
            *(p for p,_ in prior_observations),*(p for sources in VALUES.SOURCES.values() for p in sources))
    plan = {k:current[k] for k in ("start","teacher","teacher_parameters")}
    plan.update({"source_sha256":{str(p):sha256(p) for p in refs},
                 "parameters":current["start"]["parameters"]-TENSOR_DELTA,
                 "new_removed_parameters":TENSOR_DELTA,"pure_V_control_parameters":current["parameters"],
                 "physical_parameter_mismatch_vs_pure_V":48,"physical_BF16_bytes_mismatch_vs_pure_V":96,
                 "pure_FFN224_control_parameters":current["start"]["parameters"]-224*FFN_COST,
                 "parent_versus_denser_teacher_count":{"value_axis_cost":V_AXIS_COST,"FFN_row_cost":FFN_COST},
                 "fit_initial_geometry_tokens":1792,"fit_true_label_vjp_input_tokens":3584,"fit_new_texts":0,
                 "raw_original_training_fingerprints":training_metadata,
                 "source_value_R96":previous_value["arm_results"]["local_O_rank"]["removed_per_group"],
                 "data":{"fit":{d:[*read(PRIOR.REPORT/"plan.json")["samples"]["fit"][d],
                                   *[{"input_ids":row} for row in original[d]["fit"]]] for d in original},
                         "blind_probe":fresh},
                 "method":"Restore exactly 48 out of 96 original local-O V/O axes. Within the existing orientation, "
                          "keep no more deletions than the original local-O group widths. Allocate the remaining 48 "
                          "by integer DP minimizing the previous local 75% mean + 25% worst-document O error. "
                          "No V/O fit or rerank from old test output. Within the new V48 causal background, run the "
                          "old registered FIT through the whole logical 151936 head with actual target NLL VJP. "
                          "Existing joint FFN greedy allocates 112 physical channels with 2-8 per layers 4-25, "
                          "protected original folding columns kept, paired corrected local and true signed gradient "
                          "energies plus correlations. Apply the existing weighted sparse low-dose fold only "
                          "where rounded local BF16 error does not increase in any individual FIT domain.",
                 "physical":"Actual 48*(7*1536+1) + 112*(3*1536) removal, 48 fewer scalar cuts than V96 because "
                            "V bias contributes one parameter per direction. FFN224 control removes 48 fewer "
                            "parameters than this hybrid. Store compact BF16 weights physically and replay original "
                            "151936 logical IDs. No third change solely to erase a 96-byte mismatch.",
                 "comparison":"Inputs and references exact-matched. Compare V96 pure, V48-only partial capacity, "
                              "prior FFN224 straight, V48+FFN112 straight and V48+FFN112 folded. The folded hybrid "
                              "is the only predeclared promotion candidate. Fresh C4 24 docs and six domains with 24"
                               " on-disk docs are primary; if a non-C4 source exhausts independent excerpts, fill from "
                              "the first existing source, with exact provenance in the frozen sample set. Original PROBE "
                              "is historical but required gate. Export "
                              "separate provisional physical artifact before evaluating either; passing both "
                              "frozen NLL/KL gates is needed to proceed to natural qualification.",
                 "gate":"Each domain NLL<=.005, macro<=.002, full logical vocab KL<=.003 under original gates."})
    lock = REPORT/"plan.json"
    if lock.exists():
        if read(lock)!=plan:
            raise ValueError("Fixed rate-capacity exchange protocol changed")
    else:
        save(lock,plan)
    return plan,original


def ff_originals(model):
    return {i:{name:getattr(model.model.layers[i].mlp,name).weight.detach() for name in NAMES}
            for i in QUALIFIED.LAYERS}


def ff_full(model,weights):
    width = {i:torch.arange(x["gate_proj"].shape[0],device=DEVICE) for i,x in weights.items()}
    DEPTH.prior.install(model,weights,width,{i:x["down_proj"] for i,x in weights.items()})


def choose_value(plan):
    groups = read(BASE.REPORT/"allocation_interventions.json")["groups"]
    bound = [k for r in plan["source_value_R96"] for k in r]
    choices = [list(range(k+1)) for k in bound]
    costs = [[BASE.robust(docs) for docs in x["construction_O_energy_per_doc_per_width"][:k+1]]
             for x,k in zip(groups,bound,strict=True)]
    selection = optimal_widths(choices,costs,VALUE_AXES)
    return [selection[i:i+2] for i in range(0,len(selection),2)]


def backward_compatible_weights(model):
    for layer in model.model.layers[1:]:
        for component in (layer.self_attn.v_proj,layer.self_attn.o_proj):
            component.keep = component.keep.clone()
            component.weight = nn.Parameter(component.weight.detach().clone(),requires_grad=False)
            if component.bias is not None:
                component.bias = nn.Parameter(component.bias.detach().clone(),requires_grad=False)


def ff_select(model,original,fit):
    supports = weighted.prior_support(original)
    captured,receipt = DEPTH.fit_traces(model,fit)
    proposals = {i:weighted.draft(DEPTH.prior.by_domain(captured,i),ff,supports[i]) for i,ff in original.items()}
    with patch.multiple(QUALIFIED,CUT=FFN_ROWS,MIN_CUT=2,MAX_CUT=8):
        chosen,schedule = QUALIFIED.allocation(proposals)
    keep, straight, adjusted, details = {},{},{},{}
    with torch.inference_mode():
        for i,(removed,partner,folded,*_) in proposals.items():
            selected = chosen[i]
            gone = torch.as_tensor(removed[selected],device=DEVICE)
            anchor_cols = torch.as_tensor(partner[selected],device=DEVICE)
            w = original[i]["down_proj"]
            mask = torch.ones(w.shape[1],device=DEVICE,dtype=torch.bool)
            mask[gone] = False
            ids = mask.nonzero().flatten()
            plain = w[:,ids].contiguous()
            mixed = plain.clone()
            new_ids = torch.searchsorted(ids,anchor_cols)
            mixed[:,new_ids] = folded[:,selected]
            trace = DEPTH.prior.residual_stats(DEPTH.prior.by_domain(captured,i),w,ids,mixed)
            amplitude = float(((mixed[:,new_ids].float()-plain[:,new_ids].float()).norm(dim=0)
                                /plain[:,new_ids].float().norm(dim=0)).max())
            apply = all(row["change_pct"]<=0 for row in trace.values()) and any(
                row["change_pct"]<0 for row in trace.values()) and amplitude<=.027
            keep[i],straight[i],adjusted[i] = ids,plain,mixed if apply else plain
            details[str(i+1)] = {"deleted":gone.tolist(),"survivor":anchor_cols.tolist(),"selected_writeback":apply,
                                 "actual_max_col_ratio":amplitude,"paired_fit_by_domain":trace}
    if sum(len(x["deleted"]) for x in details.values()) != FFN_ROWS:
        raise ValueError("The physical FFN exchange did not cut its one locked integer budget")
    return (keep,straight,adjusted),{"actual_fit":receipt,"ordered_allocation":schedule,"layer_detail":details}


def old_ffn_control(original):
    record = read(weighted.REPORT/"fit_schedule.json")["layers"]
    keep,down = {},{}
    for i,x in original.items():
        w = x["down_proj"]
        removed = torch.tensor(record[str(i+1)]["removed"],device=DEVICE)
        mask = torch.ones(w.shape[1],device=DEVICE,dtype=torch.bool)
        mask[removed] = False
        ids = mask.nonzero().flatten()
        keep[i],down[i] = ids,w[:,ids].contiguous()
    if sum(x["down_proj"].shape[1]-len(keep[i]) for i,x in original.items())!=224:
        raise ValueError("The independent FFN224 straight-cut allocation changed")
    return keep,down


def export(plan,net,group_widths):
    source = Path(plan["start"]["path"])
    TARGET.mkdir(exist_ok=True)
    state = load_file(source/"model.safetensors")
    changes = {}
    for i,layer in enumerate(net.model.layers):
        base = f"model.layers.{i}."
        if i:
            a = layer.self_attn
            changes.update({base+k:v.detach().cpu().contiguous() for k,v in (
                ("self_attn.v_proj.weight",a.v_proj.weight),("self_attn.v_proj.bias",a.v_proj.bias),
                ("self_attn.o_proj.weight",a.o_proj.weight))})
        if i in QUALIFIED.LAYERS:
            changes.update({base+"mlp."+name+".weight":getattr(layer.mlp,name).weight.detach().cpu().contiguous()
                            for name in NAMES})
    cut = {k:state[k].numel()-v.numel() for k,v in changes.items()}
    if sum(cut.values())!=TENSOR_DELTA or any(v.dtype!=torch.bfloat16 for v in changes.values()):
        raise ValueError("Native compact artifact no longer matches exactly counted BF16 savings")
    state.update(changes)
    for file in (*DEPTH.prior.ASSETS,"vocabulary.safetensors"):
        shutil.copyfile(source/file,TARGET/file)
    config = read(source/"config.json")
    sizes = [layer.mlp.gate_proj.out_features for layer in net.model.layers]
    save(TARGET/"config.json",{**config,"compact_value":group_widths,"intermediate_sizes":sizes})
    save(TARGET/"mapping.json",{**read(source/"mapping.json"),"parameters":plan["parameters"]})
    pending = TARGET/"model.pending"
    target = TARGET/"model.safetensors"
    save_file(state,pending,metadata={"format":"pt"})
    pending.replace(target)
    files = {name:sha256(TARGET/name) for name in (*DEPTH.prior.FILES,"vocabulary.safetensors")}
    if any(files[n]!=plan["start"]["files"][n] for n in ("vocabulary.safetensors","tokenizer.json")):
        raise ValueError("Hybrid did not reuse the validated exact tokenizer and rank128 vocabulary artifact")
    reread = load_file(target)
    if not all(torch.equal(reread[k],v) for k,v in state.items()):
        raise ValueError("The physically exported BF16 weights changed on readback")
    independent_count = sum(x.numel() for x in state.values())+sum(
        x.numel() for x in load_file(TARGET/"vocabulary.safetensors").values())
    if independent_count!=plan["parameters"]:
        raise ValueError("Mismatching stored physical vocabulary+backbone element count")
    receipt = {**read(SOURCE.RELEASE),"tensor_and_mapping_sha256":files,"parameters":independent_count}
    save(TARGET/SOURCE.MANIFEST,receipt)
    save(REPORT/"construction.json",{**plan["start"],"path":str(TARGET),"parameters":independent_count,
         "plan_sha256":sha256(REPORT/"plan.json"),"files":files,"value_ranks":group_widths,
         "ffn_intermediate_sizes":sizes,"exact_BF16_reread_matrix_count":len(reread),
         "saved_body_payload_BF16_bytes":2*sum(cut.values()),"actual_parameter_deltas_by_matrix":cut,
         "input_complement_manifest_sha256":sha256(TARGET/SOURCE.MANIFEST)})


def run(plan,original):
    with patch.object(DEPTH.prior.capacity,"REPORT",QUALIFIED.REPORT):
        net = DEPTH.prior.capacity.load_native.__wrapped__(DEVICE)
    net = QUALIFIED.attach_input_complement(net)
    net.requires_grad_(False)
    source_ff = ff_originals(net)
    source_value = read(BASE.REPORT/"plan.json")["original_value_ranks"]
    geometry = VALUES.sequence_inputs(read(PRIOR.REPORT/"plan.json")["samples"]["fit"])
    with patch.object(BASE,"REPORT",REPORT):
        factors,_,_ = BASE.make_factors(net,geometry,[[DIM-r for r in pair] for pair in source_value[1:]])
    a = load_file(REPORT/"omitted_axes_fp64.safetensors")
    known = load_file(BASE.REPORT/"omitted_axes_fp64.safetensors")
    if a.keys()!=known.keys() or any(not torch.equal(v,known[k]) for k,v in a.items()):
        raise ValueError("Reconstructed source directions changed")
    schedule = choose_value(plan)
    BASE.set_all(net,factors,schedule)
    backward_compatible_weights(net)
    (keep,straight,adjusted),detail = ff_select(net,source_ff,original)
    ranks = [[DIM]*2,*[[DIM-k for k in row] for row in schedule]]
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),
         "V_widths":ranks,"raw_FFN":detail,"matched_source_axes_bitwise":True})
    controls_ff = old_ffn_control(source_ff)
    DEPTH.prior.install(net,source_ff,keep,adjusted)
    if sum(x.numel() for x in net.parameters())!=plan["parameters"]:
        raise ValueError("Frozen mixture did not use the physical agreed parameters")
    export(plan,net,ranks)
    with patch.object(SOURCE,"REPORT",REPORT):
        candidate = SOURCE.native(DEVICE)
    test = torch.tensor(next(iter(geometry.values()))[:64],device=DEVICE)[None]
    with torch.inference_mode():
        expected = net(input_ids=test,use_cache=True).logits
        actual = candidate(input_ids=test,use_cache=True)
        greedy = candidate.generate(input_ids=test,attention_mask=torch.ones_like(test),do_sample=False,max_new_tokens=8)
    if expected.shape!=(1,64,151936) or actual.logits.shape!=expected.shape or greedy.shape!=(1,72):
        raise ValueError("Physical native reload did not restore proper output or cache generation")
    if not torch.equal(actual.logits,expected):
        raise ValueError("Reloaded physical export changed checked native BF16 logits")
    save(REPORT/"generation_probe.json",{"constructed_BF16_logits_bitwise":True,"vocab_logits_shape":list(expected.shape),
         "actual_cache_prefix":actual.past_key_values.get_seq_length(),"continued_ids":greedy[0,-8:].tolist(),
         "construction_sha256":sha256(REPORT/"construction.json")})
    teacher = QUALIFIED.native(DEVICE)
    original_v = {i:(layer.self_attn.v_proj,layer.self_attn.o_proj) for i,layer in enumerate(teacher.model.layers)}
    def stock_value():
        for i,layer in enumerate(net.model.layers):
            layer.self_attn.v_proj,layer.self_attn.o_proj = original_v[i]
    panels = (("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
              ("original_probe",{(d,j+1):v for d,s in original.items() for j,v in enumerate(s["probe"])}))
    roles = ("pure_V96","partial_V48","pure_FFN224","mixed_straight","mixed_folded")
    expected_size = (plan["pure_V_control_parameters"],plan["start"]["parameters"]-VALUE_AXES*V_AXIS_COST,
                     plan["pure_FFN224_control_parameters"],plan["parameters"],plan["parameters"])
    outcomes = {}
    for name,rows in panels:
        reference = READOUT.run_reference(teacher,rows,DEVICE)
        raw,counts = {},{}
        for arm,want in zip(roles,expected_size,strict=True):
            if arm in ("pure_V96","partial_V48"):
                ff_full(net,source_ff)
                BASE.set_all(net,factors,plan["source_value_R96"] if arm=="pure_V96" else schedule)
                active = net
            elif arm=="pure_FFN224":
                stock_value()
                DEPTH.prior.install(net,source_ff,*controls_ff)
                active = net
            elif arm=="mixed_straight":
                BASE.set_all(net,factors,schedule)
                DEPTH.prior.install(net,source_ff,keep,straight)
                active = net
            else:
                active = candidate
            count = sum(p.numel() for p in active.parameters())
            if count!=want:
                raise ValueError(f"{arm} actual parameter count {count} differs from pre-locked {want}")
            counts[arm] = count
            raw[arm] = READOUT.measure(active,arm,DEVICE,rows,reference)
        del reference
        output = REPORT/f"{name}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(output,[x for arm in raw.values() for x in arm])
        stats = VALUES.by_domain(rows,raw)
        gates = {arm:VALUES.verdict({d:{"constrained":result[arm]} for d,result in stats.items()}) for arm in roles}
        outcomes[name] = {"native_probe_each_domain":stats,"physical_counts":counts,"gates":gates,"raw_sha256":sha256(output)}
        print("Value/FFN physical exchange",name,gates,flush=True)
    admitted = all(x["gates"]["mixed_folded"]["passed"] for x in outcomes.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],
         "native_probes":outcomes,"fit_schedule_sha256":sha256(REPORT/"fit_schedule.json"),
         "admitted_for_export":admitted,"candidate_experimental_exported_before_scoring":True,
         "admitted_for_natural_qualification":admitted})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","export","fresh","run","utility"))
    args = p.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if args.action in ("freeze","export"):
        plan,inputs = freeze()
        if args.action=="export" and not (REPORT/"static_rank_transfer.json").exists():
            run(plan,inputs)
    else:
        with patch.multiple(SOURCE,REPORT=REPORT,OUT=OUT,STRICT=STRICT,WORK=WORK,ARM=ARM):
            SOURCE.continue_gate(args.action)
