"""Allocate additional physical SwiGLU width with native sequential readout."""

import argparse
from collections import defaultdict
from hashlib import sha256 as digest
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

import score_qwen15b_value_ffn_capacity_exchange as exchange
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.qwen_rank128_compact_value import load_qwen_rank128_compact_value


SOURCE, DEPTH, BASE, PRIOR = exchange.SOURCE,exchange.DEPTH,exchange.BASE,exchange.PRIOR
VALUES, READOUT, DEVICE, tail = exchange.VALUES,exchange.READOUT,exchange.DEVICE,exchange.tail
REPORT = exchange.REPORT.with_name("qwen15b_rank128_sequential_ffn_capacity_step")
WORK = exchange.WORK.with_name(REPORT.name)
OUT, STRICT = REPORT/"fresh_capacity_screen",REPORT/"strict_prior_natural"
ARM = "rank128_value48_ffn272_sequential"
TARGET = WORK/ARM
LAYERS = tuple(range(1,28))
ROWS, PACK, CHOICES = 160,4,3
DELTA = ROWS*exchange.FFN_COST
read = exchange.read


def freeze():
    receipt = read(exchange.REPORT/"qualification_receipt.json")
    anchor = read(exchange.REPORT/"construction.json")
    before = read(exchange.REPORT/"plan.json")
    axis_fitting = read(PRIOR.REPORT/"plan.json")["samples"]["fit"]
    _,registered,_,counts = DEPTH.prior.calibration.inputs()
    if (receipt["qualification"]!="pass" or receipt["strict_original_panel_passes"]!=10
            or receipt["parameters"]!=anchor["parameters"] or counts!={"fit":3584,"probe":3584}):
        raise ValueError("Use the exact verified 3.1762% checkpoint and original registered FIT")
    for name,hash_ in receipt["source_sha256"].items():
        if sha256(exchange.REPORT/name)!=hash_:
            raise ValueError(f"Unchanged qualified source file required: {name}")
    scopes = ((VALUES.REPORT/"plan.json","data"),(SOURCE.history.qp.traces.REPORT/"plan.json","sample_inputs"),
              (SOURCE.history.qp.REPORT/"plan.json","samples"),(SOURCE.history.REPORT/"plan.json","samples"),
              (SOURCE.REPORT/"plan.json","data"),(PRIOR.REPORT/"plan.json","samples"),(BASE.REPORT/"plan.json","data"),
              (exchange.BASE_FOLD.REPORT/"plan.json","data"),(tail.REPORT/"plan.json","data"),(exchange.REPORT/"plan.json","data"))
    ids,prefixes,seen = set(),set(),set()
    for filename,key in scopes:
        for groups in read(filename)[key].values():
            for records in groups.values():
                for r in records:
                    if "id" in r:
                        ids.add(r["id"])
                        prefixes.add(r["normalized_prefix_sha256"])
                    seen.update(VALUES.shingles(r["input_ids"]))
    natural = exchange.REPORT/"fresh_capacity_screen/protocol.json"
    with patch.object(tail.BASE.SOURCE.fresh.S.scorer,"OUT",natural.parent):
        _,previous_natural,_ = tail.BASE.SOURCE.fresh.S.replay.prepare_replay()
    for records in previous_natural.values():
        for identity,tokens in records:
            ids.add(identity)
            seen.update(VALUES.shingles(tokens))
    for group in registered.values():
        for rows in group.values():
            for r in rows:
                seen.update(VALUES.shingles(r))
    for identity,tokens in SOURCE.history.old_natural_inputs():
        ids.add(identity)
        seen.update(VALUES.shingles(tokens))
    tok = Tokenizer.from_file(str(Path(anchor["path"])/"tokenizer.json"))
    fresh = {k:[] for k in PRIOR.DOMAINS}
    for d,paths in VALUES.SOURCES.items():
        per = 12 if d=="web" else 2
        for ordinal,path in enumerate((*paths, paths[0])):
            need = per if ordinal<len(paths) else len(paths)*per-len(fresh[d])
            if not need:
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            salt = f"qwen-v48-ffn272-step-a-v1/{d}/{path}/"
            found = 0
            for doc in sorted(rows,key=lambda x:digest((salt+x["id"]).encode()).digest()):
                prefix = digest(VALUES.text_key(doc["text"]).encode()).hexdigest()
                if doc["id"] in ids or prefix in prefixes:
                    continue
                tokens = tok.encode(doc["text"],add_special_tokens=False).ids[:256]
                sh = VALUES.shingles(tokens)
                if len(tokens)!=256 or sh & seen:
                    continue
                fresh[d].append({"id":doc["id"],"path":str(path),"input_ids":tokens,
                                 "normalized_prefix_sha256":prefix,"source_text_sha256":digest(doc["text"].encode()).hexdigest()})
                ids.add(doc["id"])
                prefixes.add(prefix)
                seen.update(sh)
                found += 1
                if found==need:
                    break
            if found!=need and (d=="web" or ordinal==len(paths)):
                raise ValueError(f"Insufficient strict new {d} records at {path}")
    refs = (Path(__file__),Path(exchange.__file__),Path(DEPTH.__file__),Path(tail.__file__),
            Path(BASE.__file__),Path(READOUT.__file__),Path(DEPTH.prior.calibration.__file__),
            exchange.REPORT/"qualification_receipt.json",exchange.REPORT/"fit_schedule.json",
            exchange.REPORT/"construction.json",exchange.QUALIFIED.REPORT/"fit_merged_selection.json",natural,
            *(f for f,_ in scopes),*(p for paths in VALUES.SOURCES.values() for p in paths))
    plan = {"start":anchor,"teacher":before["teacher"],"teacher_parameters":before["teacher_parameters"],
            "source_sha256":{str(p):sha256(p) for p in refs},"parameters":anchor["parameters"]-DELTA,
            "new_removed_parameters":DELTA,"removed_FFN":ROWS,"new_fit_texts":0,"native_pool_fit_inputs":3584,
            "actual_sequential_fit_inputs":1792,"prior_3p109_anchor":before["start"],
            "data":{"fit":{d:[*axis_fitting[d],*[{"input_ids":r} for r in registered[d]["fit"]]] for d in registered},
                    "blind_probe":fresh},
            "method":"Keep teacher, tokenizer, shared vocabulary, prior V/O and Q/K unchanged. From exact 3.1762 parent "
                     "in active native mode, take actual all-vocabulary loss VJP from original 3584 FIT inputs. Attribute "
                     "candidate feature responses using their downstream weight and the true sensitive direction. "
                     "For each domain, divide local energy and VJP moment by each layer's average channel moment, "
                     "then score the maximum over domains of 75% readout plus 25% local magnitude. Take 12 eligible "
                     "channels per layer (2..28) and split them into three four-channel packs in ascending stable risk. "
                     "Protect all previous fitted supports. Static control picks 40 packs by summed risk. Primary "
                     "picks one at a time jointly through the actual BF16 student, among the 3 statically cheapest "
                     "remaining packs from different layers. Use two fresh-to-selection 128-token training excerpts "
                     "per domain already registered for the preceding GQA construction. Evaluate actual full 151936 "
                     "logical softmax KL to original 3.109 anchor and real label NLL increment to the 3.176 parent. "
                     "Rank first by worst paired domain dNLL overdose relative to 0.002 and macro overdose relative "
                     "to .001; then by equal mixture of peak C4 document and overall peak KL plus half macro KL. "
                     "No folds or changed surviving weights. Freeze exact selected masks at 40 packs.",
            "gate":"Both prospective fresh 48 docs (24 C4, 24 six other domains) and original fixed PROBE use original "
                   "3.109 anchor and unchanged .005 domain/.002 macro NLL plus .003 domain KL gate. Compare same-doc "
                   "to exact qualified 3.1762 parent as an attributed control. Original 256/800/full utility all "
                   "remain mandatory before qualification. Recover exhausted non-C4 validation excerpts from the "
                   "first existing registered source, no replacement after scoring."}
    lock = REPORT/"plan.json"
    if lock.exists():
        if read(lock)!=plan:
            raise ValueError("Frozen larger capacity-step protocol changed")
    else:
        save(lock,plan)
    return plan,registered,axis_fitting


def materialize(net,i,original,removed):
    w = original[i]["down_proj"]
    mask = torch.ones(w.shape[1],device=w.device,dtype=torch.bool)
    if removed:
        mask[torch.tensor(removed,device=w.device)]=False
    ids = mask.nonzero().flatten()
    DEPTH.prior.install(net,original,{i:ids},{i:w.index_select(1,ids).contiguous()})


def release_protected(original):
    merge = read(exchange.QUALIFIED.REPORT/"fit_merged_selection.json")["layers"]
    hybrid = read(exchange.REPORT/"fit_schedule.json")["raw_FFN"]["layer_detail"]
    protects = {}
    for i,tensors in original.items():
        k = str(i+1)
        protects[i] = []
        if k not in hybrid:
            continue
        a, b = merge[k], hybrid[k]
        current = tensors["down_proj"].shape[1]
        gone = a["removed_physical_swiglu_channels"]
        survive = np.delete(np.arange(current+len(gone)+len(b["deleted"])),gone)
        known = set(a["previously_protected_columns"])
        if a["fit_only_accepted"]:
            known.update(a["paired_kept_columns"])
        known = np.array(sorted(known),dtype=int)
        old_slots = np.searchsorted(survive,known)
        if not np.array_equal(survive[old_slots],known):
            raise ValueError("Old FFN merge protects a removed physical channel")
        support = set(old_slots.tolist())
        if b["selected_writeback"]:
            support.update(b["survivor"])
        remain = np.delete(np.arange(current+len(b["deleted"])),b["deleted"])
        support = np.array(sorted(support),dtype=int)
        slots = np.searchsorted(remain,support)
        if not np.array_equal(remain[slots],support):
            raise ValueError("Old hybrid changed an earlier protected channel")
        protects[i] = slots.tolist()
    return protects


@torch.inference_mode()
def pool(captured, original, protected):
    all_rows = []
    for i,v in original.items():
        w = v["down_proj"].float()
        p,groups = [],DEPTH.prior.by_domain(captured,i)
        for clips in groups.values():
            local, adjoint = [],[]
            for x in clips:
                h = x["features"].float()
                local.append((h*x["normalizer"][:,None]).square().mean(0)*w.square().sum(0))
                influence = h*(x["gradient"].float()@w)
                adjoint.append(influence.square().sum(0).sqrt()+influence.sum(0).abs())
            a,b = torch.stack(local).mean(0),torch.stack(adjoint).mean(0)
            p.append(.25*a/a.mean().clamp_min(1e-20)+.75*b/b.mean().clamp_min(1e-20))
        rank = torch.stack(p).amax(0)
        rank[torch.tensor(protected[i],device=DEVICE,dtype=torch.long)] = torch.inf
        chosen = rank.argsort(stable=True)[:12]
        for j,node in enumerate(chosen.split(PACK)):
            all_rows.append({"layer":i,"ordered_pack":j,"channels":node.tolist(),"rank_score":float(rank[node].sum())})
    return sorted(all_rows,key=lambda x:(x["rank_score"],x["layer"],x["ordered_pack"]))


def objective(raw, anchor):
    joined = defaultdict(list)
    values = []
    for a,b in zip(raw,anchor,strict=True):
        if (a["domain"],a["document"])!=(b["domain"],b["document"]):
            raise ValueError("Sequential active-model decisions lost document pairing")
        joined[a["domain"]].append(a["dNLL"]-b["dNLL"])
        values.append(a["KL"])
    nll = [sum(x)/len(x) for x in joined.values()]
    macro = sum(nll)/len(nll)
    c4 = max(x["KL"] for x in raw if x["domain"]=="web")
    safety = max(0.,max(nll)-.002)+max(0.,macro-.001)
    divergence = .5*c4+.5*max(values)+.5*sum(values)/len(values)
    return safety,divergence


def sequential(net, original, shortlist, train_ref):
    ref = tail.measure_decision(net,train_ref)
    remaining = list(shortlist)
    current = {i:[] for i in LAYERS}
    history = []
    for j in range(ROWS//PACK):
        probes,layers = [],set()
        for item in remaining:
            i = item["layer"]
            if i not in layers:
                probes.append(item)
                layers.add(i)
                if len(probes)==CHOICES:
                    break
        outputs = []
        for proposal in probes:
            i = proposal["layer"]
            materialize(net,i,original,current[i]+proposal["channels"])
            trial = tail.measure_decision(net,train_ref)
            criterion = objective(trial,ref)
            outputs.append({"candidate":proposal,"decision_metric":criterion,"real_full_head_documents":trial})
            materialize(net,i,original,current[i])
        best = min(outputs,key=lambda x:(*x["decision_metric"],x["candidate"]["rank_score"],x["candidate"]["layer"]))
        selected = best["candidate"]
        idx = selected["layer"]
        remaining.remove(selected)
        current[idx].extend(selected["channels"])
        materialize(net,idx,original,current[idx])
        history.append({"iteration":j+1,"trials":outputs,"selected":selected,"decision_metric":best["decision_metric"]})
        print("FFN physical joint selection",j+1,"of",ROWS//PACK,"layer",idx+1,best["decision_metric"],flush=True)
    if sum(len(x) for x in current.values())!=ROWS:
        raise ValueError("A real physical sequential allocation lost capacity")
    return current,history,ref


def run(plan,registered,decision_set):
    source = Path(plan["start"]["path"])
    if sha256(source/"model.safetensors")!=plan["start"]["files"]["model.safetensors"]:
        raise ValueError("Qualified 3.1762 BF16 source was altered")
    net = load_qwen_rank128_compact_value.__wrapped__(source,DEVICE,SOURCE.STATE)
    net.requires_grad_(False)
    parent = load_qwen_rank128_compact_value(source,DEVICE,SOURCE.STATE)
    original = {i:{name:getattr(net.model.layers[i].mlp,name).weight.detach() for name in exchange.NAMES} for i in LAYERS}
    support = release_protected(original)
    with patch.multiple(DEPTH,DEVICE=DEVICE,LAYERS=LAYERS):
        captured,trace = DEPTH.fit_traces(net,registered)
    possible = pool(captured,original,support)
    del captured
    static = {i:[] for i in LAYERS}
    for item in possible[:ROWS//PACK]:
        static[item["layer"]].extend(item["channels"])
    teacher = exchange.QUALIFIED.native(DEVICE)
    ref = tail.decision_reference(teacher,tail.decision_batches(decision_set))
    selected,traceback,initial = sequential(net,original,possible,ref)
    save(REPORT/"fit_schedule.json",{"plan_sha256":sha256(REPORT/"plan.json"),"fit_VJP":trace,"protected":support,
         "pool":possible,"static_removed":static,"true_readout_iterated":traceback,"exact_final_removed":selected,
         "initial_3p1762_fit_base":initial,"one_based_mutated_layer_count":sum(bool(x) for x in selected.values())})
    del ref
    if sum(p.numel() for p in net.parameters())!=plan["parameters"]:
        raise ValueError("Active physical shape failed predeclared incremental FFN count")
    with patch.multiple(exchange,REPORT=REPORT,TARGET=TARGET,TENSOR_DELTA=DELTA),patch.object(exchange.QUALIFIED,"LAYERS",LAYERS):
        exchange.export(plan,net,plan["start"]["value_ranks"])
    with patch.object(SOURCE,"REPORT",REPORT):
        candidate = SOURCE.native(DEVICE)
    test = torch.tensor(decision_set["web"][0]["input_ids"][:64],device=DEVICE)[None]
    with torch.inference_mode():
        expect = net(input_ids=test,use_cache=True).logits
        actual = candidate(input_ids=test,use_cache=True)
        steps = candidate.generate(input_ids=test,attention_mask=torch.ones_like(test),do_sample=False,max_new_tokens=8)
    if (actual.logits.shape!=(1,64,151936) or steps.shape!=(1,72)
            or not torch.equal(expect.view(torch.int16),actual.logits.view(torch.int16))):
        raise ValueError("Stock native FFN checkpoint reload/generation differed from audited matrices")
    save(REPORT/"generation_probe.json",{"exact_BF16_logits":True,"native_logits_shape":list(expect.shape),
         "cache_length":actual.past_key_values.get_seq_length(),"eight_output_ids":steps[0,-8:].tolist(),
         "construction_sha256":sha256(REPORT/"construction.json")})
    for i,rows in static.items():
        materialize(net,i,original,rows)
    roles = {"qualified_3p1762_parent":parent,"same_budget_static_FFN":net,"sequential_FFN":candidate}
    panels = (("fresh_blind",VALUES.sequence_inputs(plan["data"]["blind_probe"])),
              ("original_probe",{(d,j+1):v for d,g in registered.items() for j,v in enumerate(g["probe"])}))
    output = {}
    for panel,examples in panels:
        reference = READOUT.run_reference(teacher,examples,DEVICE)
        raw,counts = {},{}
        for name,model in roles.items():
            count = sum(p.numel() for p in model.parameters())
            required = plan["start"]["parameters"] if name=="qualified_3p1762_parent" else plan["parameters"]
            if count!=required:
                raise ValueError(f"{name} physical budget {count} differs from {required}")
            raw[name] = READOUT.measure(model,name,DEVICE,examples,reference)
            counts[name] = count
        del reference
        stats = VALUES.by_domain(examples,raw)
        gates = {name:VALUES.verdict({d:{"constrained":a[name]} for d,a in stats.items()}) for name in roles}
        dest = REPORT/f"{panel}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(dest,[x for records in raw.values() for x in records])
        output[panel] = {"native_probe_each_domain":stats,"gates":gates,"physical_counts":counts,"raw_sha256":sha256(dest)}
        print("Native joint FFN capacity-step result",panel,gates,flush=True)
    passed = all(v["gates"]["sequential_FFN"]["passed"] for v in output.values())
    save(REPORT/"static_rank_transfer.json",{"same_vm_loaded_parameter_count":plan["parameters"],
         "native_probes":output,"fit_schedule_sha256":sha256(REPORT/"fit_schedule.json"),
         "admitted_for_export":passed,"admitted_for_natural_qualification":passed,"candidate_exported_prospectively":True})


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
        with patch.multiple(SOURCE,REPORT=REPORT,OUT=OUT,STRICT=STRICT,WORK=WORK,ARM=ARM):
            SOURCE.continue_gate(args.action)
