"""Prospective natural confirmation of the previously fixed unguarded QP control."""

import argparse
import csv
from hashlib import sha256 as raw_sha
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import confirm_qwen15b_vocab_low_columns as formal
import score_qwen15b_vocab_low_columns as fresh
import score_qwen15b_ffn224_readout_qp as prior
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = prior.REPORT / "unconstrained_follow_up"
OUT, STRICT = REPORT / "fresh_capacity_screen", REPORT / "strict_prior_natural"
WORK = prior.WORK / "unconstrained_follow_up"
ARM = "rank128_weight_parent_ffn584_unconstrained_qp"
ENDPOINT, DEPTH, READOUT = prior.endpoint, prior.DEPTH, prior.READOUT
ANCHOR, DEVICE, BASE = ENDPOINT.anchor, ENDPOINT.DEVICE, ENDPOINT.REFERENCE
read = prior.read


def plan():
    old = read(prior.REPORT / "plan.json")
    previous = read(prior.REPORT / "static_rank_transfer.json")
    found = read(prior.REPORT / "fit_schedule.json")
    if (previous["admitted_for_export"] or previous["fit_schedule_sha256"]!=sha256(prior.REPORT/"fit_schedule.json")
            or found["protocol_sha256"]!=sha256(prior.REPORT / "plan.json")):
        raise ValueError("The original deliberately frozen guarded-QP outcome is different")
    observed = {}
    for tag, bundle in previous["native_probes"].items():
        candidate = {d:r["unconstrained_output_fold"] for d,r in bundle["native_probe_each_domain"].items()}
        gate = prior.cohorts.verdict({d:{"constrained":r} for d,r in candidate.items()})
        if not gate["passed"]:
            raise ValueError("The originally fixed unconstrained control did not pass the previous documented check")
        observed[tag] = {"unconstrained_prior":gate,"guarded_primary_prior":bundle["admission"]}
    refs = (Path(__file__),Path(prior.__file__),Path(READOUT.__file__),Path(fresh.__file__),Path(formal.__file__),
            prior.REPORT/"plan.json",prior.REPORT/"fit_schedule.json",prior.REPORT/"fit_direction_system.npz",
            prior.REPORT/"static_rank_transfer.json",prior.REPORT/"original_probe_per_position.csv",
            prior.REPORT/"new_blind_probe_per_position.csv",ANCHOR.REPORT/"qualification_receipt.json")
    return {**{k:old[k] for k in ("anchor","teacher","teacher_parameters","start","parameters","additional_parameters_removed",
                                  "incremental_parameters_removed")},
            "source_sha256":{str(f):sha256(f) for f in refs},"prior_probe_observations_disclosed":observed,
            "frozen_candidate":"The pre-existing evaluated unconstrained output least squares control. Direct replay of its "
                               "already recorded per-column FP32 coefficient, original BF16 parent rows and original BF16 rounding. "
                               "Do not refit coefficients, select masks, adjust dose or rerun alternative candidate discovery. "
                               "Reproduce every original probe target exactly to verify equivalence, not as a new qualification. "
                               "The earlier guarded main arm retains its failed designation.",
            "sample_and_training":"Same 7168 existing FIT inputs, 7140 labels as original learned physical coefficients, "
                                   "zero new training, unchanged tokenizer and original FFN mask. Frozen independent previously "
                                   "unseen natural cohort via existing capacity test, exclude prior train/validation text. "
                                   "Pre-existing 3.109334% and complete teacher primary reference, same 3.176198% straight and "
                                   "guarded QP diagnostic comparison on every new document.",
            "advance":"Fresh exposure-rich RU/ZH relative PPL upper at most +0.5%, Arabic/C4 +0.25% vs qualified 3.109334%. "
                       "Only after all four pass, run the original 10-group 800-document strict against full teacher and "
                       "the full original benchmark. Never replace the original probe nor change a threshold."}


@torch.inference_mode()
def restore_variants():
    old_plan = read(prior.REPORT/"plan.json")
    old_fit = read(prior.REPORT/"fit_schedule.json")
    model = ENDPOINT.qualified.native(DEVICE)
    original = {i:{name:getattr(model.model.layers[i].mlp,name).weight.detach() for name in ("gate_proj","up_proj","down_proj")}
                for i in prior.LAYERS}
    mask = {i:old_plan["parent_physical_mask"][str(i+1)] for i in prior.LAYERS}
    keep,straight = prior.traces.physical_rows(original,mask)
    supports = {i:old_plan["frozen_paired_retained_columns"][str(i+1)] for i in prior.LAYERS}
    entries = {}
    for i in prior.LAYERS:
        removed = torch.tensor(mask[i],device=DEVICE)
        retained = torch.tensor(supports[i],device=DEVICE)
        slots = torch.searchsorted(keep[i],retained)
        if not torch.equal(keep[i][slots],retained):
            raise ValueError("The exact frozen keep indices no longer survive the same mask")
        deleted = original[i]["down_proj"][:,removed].float()
        base = straight[i][:,slots]
        limit = prior.MAX_STEP*base.float().norm(dim=0)/deleted.norm(dim=0).clamp_min(1e-20)
        entries[i] = {"indices":slots,"direction":deleted*limit,"original":base}
    variants = {"same_mask_slice":straight}
    for role in ("unconstrained_output_fold","readout_guarded_fold"):
        arch = old_fit["variants"][role]["writeback"]
        coef = [a for i in prior.LAYERS for a in arch[str(i+1)]["coefficients"]]
        weights, dose = prior.rounded(straight,entries,coef)
        if dose!=arch:
            raise ValueError("The fixed QP source numbers do not reconstruct native writeback")
        variants[role] = weights
    return model,original,keep,variants


def register_and_export():
    frozen = plan()
    lock = REPORT/"plan.json"
    if lock.exists() and read(lock)!=frozen:
        raise ValueError("The independent prospective pre-registered plan changed")
    if not lock.exists():
        save(lock,frozen)
    if (REPORT/"construction.json").exists():
        raise ValueError("The already fixed control artifact was materialized")
    model, original,keep,variants = restore_variants()
    _, scopes,_,_ = DEPTH.prior.calibration.inputs()
    original_probe = {(d,j+1):t for d,g in scopes.items() for j,t in enumerate(g["probe"])}
    fields = ("domain","probe_document_one_indexed","input_position_zero_indexed","input_id","target_id")
    stable = ("nll","reference_nll","kl_reference_to_candidate_nats","final_hidden_sq_error","final_reference_hidden_sq_norm")
    archived_file = prior.REPORT/"original_probe_per_position.csv"
    with archived_file.open() as fp:
        expected = {(r["model"],*[r[k] for k in fields]):r for r in csv.DictReader(fp)}
    checked = {}
    with torch.inference_mode():
        cache = READOUT.run_reference(model,original_probe,DEVICE)
        for role,weights in variants.items():
            DEPTH.prior.install(model,original,keep,weights)
            new = READOUT.measure(model,role,DEVICE,original_probe,cache)
            for row in new:
                key = (role,*[str(row[k]) if row[k] is not None else "" for k in fields])
                older = expected[key]
                for name in stable:
                    if ("" if row[name] is None else str(row[name]))!=older[name]:
                        raise ValueError(f"Reconstructed fixed BF16 {role} does not reproduce its immutable score: {name}")
            checked[role] = {"verified_all_positions":len(new),"verified_target_labels":sum(r["nll"] is not None for r in new)}
        del cache
    chosen = variants["unconstrained_output_fold"]
    DEPTH.prior.install(model,original,keep,chosen)
    evidence = {"protocol_sha256":sha256(lock),"original_raw_sha256":sha256(archived_file),"replay_per_variant":checked,
                "bf16_folded_tensor_sha256":{r:{str(i+1):raw_sha(w.cpu().view(torch.int16).numpy().tobytes()).hexdigest()
                                                 for i,w in v.items()} for r,v in variants.items()}}
    save(REPORT/"exact_replay_receipt.json",evidence)
    shapes = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    count = sum(p.numel() for p in model.parameters())
    if count!=frozen["parameters"]:
        raise ValueError("The replayed physical QP control budget changed")
    save(REPORT/"static_rank_transfer.json",{"intermediate_sizes_after":shapes,"same_vm_loaded_parameter_count":count,
         "prior_exact_replay_sha256":sha256(REPORT/"exact_replay_receipt.json"),"admitted_for_export":True})
    with patch.multiple(DEPTH,REPORT=REPORT,WORK=WORK,ARM=ARM,DELTA=ENDPOINT.DELTA):
        DEPTH.persist(model,frozen,shapes)


def native(device):
    with patch.object(DEPTH.prior.capacity,"REPORT",REPORT):
        model = DEPTH.prior.capacity.load_native(device)
    return ENDPOINT.qualified.attach_input_complement(model)


def register_fresh():
    exact = read(REPORT/"exact_replay_receipt.json")
    if exact["replay_per_variant"]["unconstrained_output_fold"]["verified_target_labels"]!=3574:
        raise ValueError("Natural testing requires full exact reconstruction before new scoring")
    refs = (Path(__file__),REPORT/"plan.json",REPORT/"construction.json",REPORT/"exact_replay_receipt.json",
            ANCHOR.REPORT/"qualification_receipt.json")
    checked = {"source_sha256":{str(f):sha256(f) for f in refs},"prospective_primary":"Same fixed known unconstrained checkpoint",
               "diagnostic_roles":["same_mask_slice","readout_guarded_fold"],"no_refitting":True}
    OUT.mkdir(exist_ok=True)
    path = OUT/"preregistered_scope.json"
    if path.exists() and read(path)!=checked:
        raise ValueError("One pre-existing frozen diagnostic may be tested")
    if not path.exists():
        save(path,checked)


def fit_exclusions():
    train = read(prior.REPORT/"plan.json")["samples"]
    samples = [r for data in train.values() for rows in data.values() for r in rows]
    known = {r["id"] for r in samples}
    blocks = set().union(*(prior.cohorts.shingles(r["input_ids"]) for r in samples))
    texts = set()
    for path in {r["path"] for r in samples}:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if row["id"] in known:
                texts.add(row["text"].strip())
    return blocks,texts


@torch.inference_mode()
def paired_natural_controls(cases,mapping):
    directory = OUT/"diagnostic_controls"
    directory.mkdir(exist_ok=True)
    model,original,keep,variants = restore_variants()
    with (OUT/"per_document.csv").open() as fp:
        recorded = {(r["cohort"],r["id"]):r for r in csv.DictReader(fp)}
    observations,rollup = [],[]
    for role in ("same_mask_slice","readout_guarded_fold"):
        DEPTH.prior.install(model,original,keep,variants[role])
        for group,docs in cases.items():
            score = fresh.S.scorer.score(model,docs,mapping,DEVICE)
            peers = [recorded[group,r["id"]] for r in score]
            if [(r["tokens"],r["rare_tokens"]) for r in score]!=[(int(p["tokens"]),int(p["rare_tokens"])) for p in peers]:
                raise ValueError("Diagnostic role did not use the same complete evaluation documents")
            rows = [{"cohort":group,"role":role,**r,"follow_up_nll":float(p["nll"])} for r,p in zip(score,peers,strict=True)]
            observations.extend(rows)
            cases_current = [{"id":r["id"],"tokens":r["tokens"],"nll":r["follow_up_nll"]} for r in rows]
            _,point,lo,hi = fresh.relative(cases_current,score)
            rollup.append({"cohort":group,"reference":role,"rows":len(rows),"point_pct":point,"lower_pct":lo,"upper_pct":hi})
        print("Scored fixed natural diagnostic",role,sum(len(x) for x in cases.values()),flush=True)
    fresh.save_csv(directory/"per_document.csv",observations)
    fresh.save_csv(directory/"summary.csv",rollup)
    save(directory/"receipt.json",{"protocol_sha256":sha256(OUT/"protocol.json"),"raw_sha256":sha256(directory/"per_document.csv"),
         "same_arm_sha256":sha256(REPORT/"exact_replay_receipt.json"),"scope":"Frozen same-budget controls for interpretation; primary gate unchanged."})
    del model
    gc.collect()


def follow(action):
    scope = SimpleNamespace(REPORT=REPORT,WORK=WORK,OUT=OUT,ARM=ARM,DEVICE=DEVICE,anchor=ANCHOR,native=native,read=read,__file__=__file__)
    if action=="fresh":
        blocks,texts = fit_exclusions()
        opus,c4 = fresh.S.scorer.historical_opus,fresh.S.utility.old_c4_hosts_and_texts
        def exclude_opus(tok):
            old,rows,cert = opus(tok)
            return old | {fresh.normalize(t) for t in texts},rows,cert
        def exclude_c4():
            host,hashes,cert = c4()
            return host,hashes | {raw_sha(t.encode()).hexdigest() for t in texts},cert
        with (patch.multiple(fresh,experiment=scope,REPORT=REPORT,OUT=OUT,DEVICE=DEVICE,BASE=BASE,
                             SALT="qwen15b-ffn224-fixed-unconstrained-qp-independent-v1",collect_rule=register_fresh),
              patch.object(fresh.S.scorer,"historical_opus",exclude_opus),patch.object(fresh.S.utility,"old_c4_hosts_and_texts",exclude_c4)):
            fresh.screen("freeze")
            with patch.object(fresh.S.scorer,"OUT",OUT):
                _,cases,mapping = fresh.S.replay.prepare_replay()
            if any(blocks & prior.cohorts.shingles(ids) for values in cases.values() for _,ids in values):
                raise ValueError("Before scoring, found a repeated 32-token fit or earlier blind window in the proposed natural scope")
            save(OUT/"no_fit_window_overlap.json",{"protocol_sha256":sha256(OUT/"protocol.json"),"roles":["fit","blind_probe"],
                 "catalogued_texts":len(texts),"excluded_32_token_windows":len(blocks),"test_documents":sum(len(v) for v in cases.values()),
                 "shared_windows":0})
            fresh.screen("run")
            paired_natural_controls(cases,mapping)
        return
    with patch.object(formal.screen,"OUT",OUT),patch.multiple(formal,trial=scope,REPORT=REPORT,OUT=STRICT):
        with patch.multiple(formal.gates.evaluator,ARM=ARM,FOUR=ANCHOR.REPORT,REPORT=REPORT,OUT=STRICT,BASE=BASE,
                            prepare=formal.prepare,native=formal.model):
            formal.gates.evaluator.run(SimpleNamespace(action=action,work=WORK,report=REPORT,device=DEVICE))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("export","fresh","freeze","run","utility"))
    action = p.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    WORK.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    register_and_export() if action=="export" else follow(action)
