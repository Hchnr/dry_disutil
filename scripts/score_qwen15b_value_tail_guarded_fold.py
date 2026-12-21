"""Test true full-vocabulary minimax acceptance of physical Qwen O updates."""

import argparse
from collections import defaultdict
from hashlib import sha256 as digest
import json
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from torch import nn

import score_qwen15b_value_sequential_output_fold as fold
from drydistill.eval_data import sha256
from drydistill.eval_run import save


BASE, SOURCE, PRIOR, VALUES, READOUT = fold.base, fold.SOURCE, fold.PRIOR, fold.VALUES, fold.READOUT
REPORT = fold.REPORT.with_name("qwen15b_rank128_value_tail_guarded_fold")
WORK = fold.WORK.with_name(REPORT.name)
OUT, STRICT = REPORT / "fresh_capacity_screen", REPORT / "strict_prior_natural"
ARM = "rank128_value_tail_guarded_fold96"
DEVICE, DIM = BASE.DEVICE, BASE.DIM
BLOCKS = ((2,4),(5,8),(9,12),(13,16),(17,20),(21,24),(25,28))
LEVELS = (0.,.25,.50,1.)
DOC_KL_ALLOWANCE, DOMAIN_NLL_ALLOWANCE = .00025, .001
read = fold.read


def freeze():
    predecessor = read(fold.REPORT / "plan.json")
    first_axis_plan = read(PRIOR.REPORT / "plan.json")
    allocation_plan = read(BASE.REPORT / "plan.json")
    train = SOURCE.DEPTH.prior.calibration.inputs()
    prior_inputs = {d: group["fit"] for d,group in train[1].items()}
    reused_fit = predecessor["data"]["fit"]
    prior_fit_pieces = set().union(*(VALUES.shingles(ids) for rows in prior_inputs.values() for ids in rows))
    if any(prior_fit_pieces & VALUES.shingles(x["input_ids"]) for group in reused_fit.values() for x in group):
        raise ValueError("The separate registered FIT decision data overlap O-fitting inputs")
    exclusions = ((VALUES.REPORT / "plan.json", "data"),
                  (SOURCE.history.qp.traces.REPORT / "plan.json", "sample_inputs"),
                  (SOURCE.history.qp.REPORT / "plan.json", "samples"),
                  (SOURCE.history.REPORT / "plan.json", "samples"),
                  (SOURCE.REPORT / "plan.json", "data"), (PRIOR.REPORT / "plan.json", "samples"),
                  (BASE.REPORT / "plan.json", "data"), (fold.REPORT / "plan.json", "data"))
    ids_seen, text_seen, windows = set(), set(), set(prior_fit_pieces)
    for path,key in exclusions:
        for domains in read(path)[key].values():
            for rows in domains.values():
                for doc in rows:
                    ids_seen.add(doc["id"])
                    text_seen.add(doc["normalized_prefix_sha256"])
                    windows.update(VALUES.shingles(doc["input_ids"]))
    for groups in train[1].values():
        for rows in groups.values():
            for ids in rows:
                windows.update(VALUES.shingles(ids))
    for record,ids in SOURCE.history.old_natural_inputs():
        ids_seen.add(record)
        windows.update(VALUES.shingles(ids))
    new = {d: [] for d in PRIOR.DOMAINS}
    tok = Tokenizer.from_file(str(Path(predecessor["start"]["path"]) / "tokenizer.json"))
    for domain, sources in VALUES.SOURCES.items():
        for path in sources:
            needed = 12 if domain == "web" else 2
            salt = f"qwen-truekl-safe-fold-v1/{domain}/{path}/"
            records = [json.loads(line) for line in path.read_text().splitlines()]
            n = 0
            for doc in sorted(records,key=lambda x:digest((salt+x["id"]).encode()).digest()):
                mark = digest(VALUES.text_key(doc["text"]).encode()).hexdigest()
                if doc["id"] in ids_seen or mark in text_seen:
                    continue
                ids = tok.encode(doc["text"],add_special_tokens=False).ids[:256]
                fragments = VALUES.shingles(ids)
                if len(ids) != 256 or (fragments & windows):
                    continue
                new[domain].append({"id":doc["id"],"input_ids":ids,"path":str(path),
                                    "normalized_prefix_sha256":mark,
                                    "source_text_sha256":digest(doc["text"].encode()).hexdigest()})
                ids_seen.add(doc["id"])
                text_seen.add(mark)
                windows.update(fragments)
                n += 1
                if n == needed:
                    break
            if n != needed:
                raise ValueError(f"Insufficient fresh {domain} validation documents at {path}")
    refs = (Path(__file__),Path(fold.__file__),Path(BASE.__file__),Path(PRIOR.__file__),Path(READOUT.__file__),
            Path(SOURCE.DEPTH.prior.calibration.__file__),
            *(p for p,_ in exclusions), *(p for files in VALUES.SOURCES.values() for p in files),
            fold.REPORT / "fit_schedule.json", fold.REPORT / "archive_verification.json")
    rule = {k:predecessor[k] for k in ("start","teacher","teacher_parameters","parameters","new_removed_parameters",
                                     "fixed_removed_per_group")}
    fit_tokens = sum(len(ids) for rows in prior_inputs.values() for ids in rows)
    rule.update({"source_sha256":{str(x):sha256(x) for x in refs},
                 "data":{"fit":reused_fit,"blind_probe":new,
                         "decision_training":{d:[{"input_ids":ids} for ids in rows] for d,rows in prior_inputs.items()}},
                 "total_reused_optimization_positions":3136+fit_tokens,
                 "new_training_data":0,"new_panel_positions":sum(len(x) for x in new.values())*256,
                 "fixed_layer_blocks":[list(x) for x in BLOCKS],"dose_actions":list(LEVELS),
                 "method":"Recreate exact BF16 sequential O directions from the prior 3136 calibration positions. "
                          "Only read the original independent registered FIT subset to choose their scales by true "
                          "end-to-end native BF16 scores on 151936 logical IDs. No previous probe or fresh test scores. "
                          "Start all widths on the no-fold arm. Exactly one forward then one backward block pass. "
                          "At each block evaluate the other three fixed real BF16 doses with all previous accepted "
                          "physical updates active. The same 96 directions remain removed in every comparison.",
                 "decision":"Screen out candidates if any FIT document increases KL relative to straight by >.00025, "
                            "any FIT domain NLL rises >.001 relative to straight, or the current worst-document "
                            "C4 KL / global worst-document KL grows by >.000001. Eligible scored actions are ranked "
                            "by worst-document C4 KL, overall worst-document KL and mean document KL, lexicographically "
                            "with 0.000001 quantization; identical scores keep the current dose. Evaluate a single "
                            "resulting composition on fresh multi-domain text and older diagnostics.",
                 "old_diagnostics":["previous 28-document all-language probe","original separate PROBE, not the FIT used for decisions"],
                 "gates":"Primary independent C4 24 documents and six other languages qualify only under the existing "
                         "each-domain dNLL <=.005, macro <=.002 and domain KL <=.003; the original PROBE must also "
                         "reproduce those gates. Preceding probe is historical diagnosis. Zero accepted updates "
                         "cannot promote a repeating artifact."})
    lock = REPORT / "plan.json"
    if lock.exists():
        if read(lock)!=rule:
            raise ValueError("The tail-guarded same-budget protocol changed")
    else:
        save(lock,rule)
    return rule,train[1],first_axis_plan,allocation_plan,predecessor


def decision_batches(inputs):
    b = defaultdict(list)
    for d,docs in inputs.items():
        for j,doc in enumerate(docs):
            ids = doc["input_ids"]
            b[len(ids)].append(((d,j+1),ids))
    return [(tuple(k for k,_ in rows),torch.tensor([ids for _,ids in rows],device=DEVICE)) for rows in b.values()]


@torch.inference_mode()
def read_chunks(net, data):
    h = net.model(input_ids=data,use_cache=False).last_hidden_state
    if h.dtype != torch.bfloat16:
        raise ValueError("Native protected readout must stay BF16")
    for rows in h[:, :-1].reshape(-1,h.shape[-1]).split(BASE.CHUNK):
        logits = net.lm_head(rows)
        if logits.dtype != torch.bfloat16 or logits.shape != (len(rows),151936):
            raise ValueError("Native protected scoring changed the original vocabulary or precision")
        yield logits.float().log_softmax(-1)


@torch.inference_mode()
def decision_reference(model,batches):
    refs = []
    for names,data in batches:
        target = data[:,1:].reshape(-1,1)
        batch = []
        for lp,labs in zip(read_chunks(model,data),target.split(BASE.CHUNK),strict=True):
            batch.append((lp,lp.exp(),labs,(-lp.gather(-1,labs)).flatten()))
        refs.append((names,data,batch))
    return refs


@torch.inference_mode()
def measure_decision(model, refs):
    per_document = []
    for names,data,cache in refs:
        divergences,nlls = [],[]
        for candidate,(logp,p,labels,nll) in zip(read_chunks(model,data),cache,strict=True):
            divergences.append((p*(logp-candidate)).sum(-1,dtype=torch.float64))
            nlls.append((-candidate.gather(-1,labels)).flatten()-nll)
        k = torch.cat(divergences).view(len(names),-1)
        n = torch.cat(nlls).view_as(k)
        if not k.isfinite().all() or not n.isfinite().all() or k.min() < -5e-6:
            raise ValueError("Invalid native full-vocabulary decision loss")
        per_document.extend({"domain":d,"document":j,"KL":a,"dNLL":b}
                            for (d,j),a,b in zip(names,k.mean(-1).tolist(),n.mean(-1).tolist(),strict=True))
    return per_document


def score(rows):
    web = max(x["KL"] for x in rows if x["domain"]=="web")
    all_tail = max(x["KL"] for x in rows)
    average = sum(x["KL"] for x in rows)/len(rows)
    return web,all_tail,average


def decision_guard(baseline, current, trial):
    changes = defaultdict(list)
    for base,current_doc,trial_doc in zip(baseline,current,trial,strict=True):
        index = (base["domain"],base["document"])
        if index != (trial_doc["domain"],trial_doc["document"]) or index != (current_doc["domain"],current_doc["document"]):
            raise ValueError("Decision fit document pairing changed")
        if trial_doc["KL"]-base["KL"]>DOC_KL_ALLOWANCE:
            return False
        changes[base["domain"]].append(trial_doc["dNLL"]-base["dNLL"])
    if any(sum(series)/len(series)>DOMAIN_NLL_ALLOWANCE for series in changes.values()):
        return False
    return all(a<=b+1e-6 for a,b in zip(score(trial)[:2],score(current)[:2],strict=True))


def decision_key(rows):
    return tuple(round(x/1e-6) for x in score(rows))


def set_block(net,source,deltas,b,dose):
    first,last = BLOCKS[b]
    for layer in range(first,last+1):
        block = source[layer-2]
        weight = (block.float()+dose*deltas[layer-2]).bfloat16() if dose != 0. else block
        net.model.layers[layer-1].self_attn.o_proj.weight = nn.Parameter(weight,requires_grad=False)


def select(model,factors,schedule,folded,refs):
    BASE.set_all(model,factors,schedule)
    source = [x.self_attn.o_proj.weight.detach() for x in model.model.layers[1:]]
    delta = [f.float()-s.float() for f,s in zip(folded,source,strict=True)]
    if any(not torch.equal((b.float()+d).bfloat16(), f) for b,d,f in zip(source,delta,folded,strict=True)):
        raise ValueError("Full dose does not reproduce the original BF16 compensation")
    plain = measure_decision(model,refs)
    best = plain
    amplitudes = [0.] * len(BLOCKS)
    history = []
    for direction in (tuple(range(len(BLOCKS))), tuple(reversed(range(len(BLOCKS))))):
        for b in direction:
            previous = amplitudes[b]
            winner, choice = best, previous
            trials = []
            for dose in LEVELS:
                if dose == previous:
                    continue
                set_block(model,source,delta,b,dose)
                result = measure_decision(model,refs)
                valid = decision_guard(plain,best,result)
                if valid and decision_key(result) < decision_key(winner):
                    winner,choice = result,dose
                trials.append({"dose":dose,"eligible":valid,"score":score(result),"documents":result})
            best,amplitudes[b] = winner,choice
            set_block(model,source,delta,b,choice)
            history.append({"physical_layers":BLOCKS[b],"previous_dose":previous,"accepted_dose":choice,"all_trials":trials})
            print("Full-vocab paired minimax FIT",BLOCKS[b],"accepted BF16 dose",choice,"tail KL",score(best)[:2],flush=True)
    chosen = [x.self_attn.o_proj.weight.detach() for x in model.model.layers[1:]]
    selected = measure_decision(model,refs)
    if selected != best:
        raise ValueError("Final real joint weight composition failed exact decision replay")
    for b in range(len(BLOCKS)):
        set_block(model,source,delta,b,1.)
    full = measure_decision(model,refs)
    record = {"plan_sha256":sha256(REPORT / "plan.json"),"fixed_block_doses":amplitudes,"paired_trials":history,
              "plain":plain,"unconditional_full_O_fold":full,"final_guarded_fold":selected,
              "nonzero_physical_O_tensors":sum(not torch.equal(x,y) for x,y in zip(chosen,source,strict=True))}
    save(REPORT / "frozen_writeback.json",record)
    return chosen,record


def run(rule,original,basis,allocation,previous):
    model = SOURCE.ENDPOINT.qualified.native(DEVICE)
    geom = VALUES.sequence_inputs(basis["samples"]["fit"])
    alloc = VALUES.sequence_inputs(allocation["data"]["fit"])
    prompts = tuple(torch.tensor(list(rows.values()),device=DEVICE) for rows in (geom,alloc))
    ranks = [[DIM-r for r in row] for row in allocation["original_value_ranks"][1:]]
    with patch.object(BASE,"REPORT",REPORT):
        factors,_,_ = BASE.make_factors(model,geom,ranks)
    old_axes = load_file(BASE.REPORT / "omitted_axes_fp64.safetensors")
    current_axes = load_file(REPORT / "omitted_axes_fp64.safetensors")
    if set(old_axes) != set(current_axes) or not all(torch.equal(t,current_axes[k]) for k,t in old_axes.items()):
        raise ValueError("Locked O/V mask basis did not match exactly")
    schedule = rule["fixed_removed_per_group"]
    folded,details = fold.fit(model,factors,schedule,prompts,True)
    expected = read(fold.REPORT / "fit_schedule.json")["per_layer_sequential"]
    if details != expected:
        raise ValueError("The original sequential BF16 fitting diagnostics did not reproduce exactly")
    ref_model = SOURCE.ENDPOINT.qualified.native(DEVICE)
    refs = decision_reference(ref_model,decision_batches(rule["data"]["decision_training"]))
    updates,choice = select(model,factors,schedule,folded,refs)
    del refs
    panels = (("new_blind_probe",VALUES.sequence_inputs(rule["data"]["blind_probe"])),
              ("prior_28_document_diagnostic",VALUES.sequence_inputs(previous["data"]["blind_probe"])),
              ("original_probe",{(d,j+1):v for d,s in original.items() for j,v in enumerate(s["probe"])}))
    controls = {"same_mask_no_fold":None,"prior_unconditional_O_fold":folded,"tail_guarded_O_fold":updates}
    output = {}
    for panel,rows in panels:
        teacher = READOUT.run_reference(ref_model,rows,DEVICE)
        raw = {}
        for name,weights in controls.items():
            if weights is None:
                BASE.set_all(model,factors,schedule)
            else:
                fold.set_outputs(model,factors,schedule,weights)
            n = sum(p.numel() for p in model.parameters())
            if n != rule["parameters"]:
                raise ValueError("The true physical writeback changed total parameters")
            raw[name] = READOUT.measure(model,name,DEVICE,rows,teacher)
        del teacher
        path = REPORT / f"{panel}_per_position.csv"
        SOURCE.DEPTH.prior.csv_save(path,[row for arm in raw.values() for row in arm])
        stats = VALUES.by_domain(rows,raw)
        gates = {name:VALUES.verdict({d:{"constrained":result[name]} for d,result in stats.items()}) for name in controls}
        output[panel] = {"native_probe_each_domain":stats,"admission_each_arm":gates,"raw_sha256":sha256(path)}
        print("End-to-end tail guarded verdict",panel,gates,flush=True)
    admitted = bool(choice["nonzero_physical_O_tensors"]) and all(
        output[k]["admission_each_arm"]["tail_guarded_O_fold"]["passed"] for k in ("new_blind_probe","original_probe"))
    save(REPORT / "static_rank_transfer.json",{"fit_schedule_sha256":sha256(REPORT / "frozen_writeback.json"),
         "same_vm_loaded_parameter_count":n,"native_probes":output,"admitted_for_export":admitted})
    if admitted:
        pairs = [[0,0], *schedule]
        layers = [[DIM-k for k in pair] for pair in pairs]
        weights = [BASE.two_groups(f,p) for f,p in zip(factors,pairs,strict=True)]
        weights = [weights[0], *((v,b,w) for (v,b,_),w in zip(weights[1:],updates,strict=True))]
        with patch.multiple(SOURCE, REPORT=REPORT, WORK=WORK, ARM=ARM):
            SOURCE.export(layers,weights,rule)
            restored = SOURCE.native(DEVICE)
            data = torch.tensor(next(iter(panels[0][1].values()))[:64],device=DEVICE)[None]
            with torch.inference_mode():
                logits = restored(input_ids=data,use_cache=True).logits
                greedy = restored.generate(input_ids=data,attention_mask=torch.ones_like(data),do_sample=False,max_new_tokens=8)
            if logits.shape!=(1,64,151936) or greedy.shape!=(1,72) or not logits.isfinite().all():
                raise ValueError("True BF16 written model did not reload/generate correctly")
            save(REPORT / "generation_probe.json",{"logits_shape":list(logits.shape),"greedy_tail_ids":greedy[0,-8:].tolist(),
                 "construction_sha256":sha256(REPORT / "construction.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","export","fresh","run","utility"))
    action = p.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    if action in ("freeze","export"):
        args = freeze()
        if action=="export" and not (REPORT / "static_rank_transfer.json").exists():
            run(*args)
    else:
        with patch.multiple(SOURCE,REPORT=REPORT,OUT=OUT,STRICT=STRICT,WORK=WORK,ARM=ARM):
            SOURCE.continue_gate(action)
