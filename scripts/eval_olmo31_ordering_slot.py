"""Evaluate paired ordering decisions in a fixed, real Python return prefix."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo3_ordering_slot_cases as fixture
from scripts import olmo3_reciprocal_teacher_panel as original
from scripts import olmo3_trajectory_consolidation as leases
from scripts.ifeval_run import sha, verify, write_json


FORMAL = Path("reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar")
PARENT = FORMAL/"fixed_masked.json"
REPORT = FORMAL/"ordering_slot_transport"
WORK = original.WORK.parent/"olmo31_ordering_slot_transport"
LOCK = REPORT/"protocol.json"
SCORER = original.prior.CORE.panel.program_score
READ = original.prior.READ
FENCE = chr(96)*3 + "python\n"
ROLES = ("fixed_masked", "code31", "math31")
PARAMS = 7_298_011_136


def freeze():
    if LOCK.exists():
        plan = original.prior.CORE.panel.read(LOCK)
        for name,digest in plan["pins"].items():
            verify(Path(name),digest)
        return plan
    historical = original.freeze()
    source = original.prior.READ(PARENT)
    models = {"fixed_masked":source, **{k:historical["models"][k] for k in ROLES[1:]}}
    paths = {role:Path(spec["path"])/"tokenizer.json" for role,spec in models.items()}
    tokens = {role:Tokenizer.from_file(str(path)) for role,path in paths.items()}
    split_proofs = {}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    seen = set()
    for split in ("source","holdout"):
        rows = fixture.cohort(split)
        classes = {row["family"] for row in rows}
        if len(classes) != 8 or classes & seen:
            raise ValueError("Source and holdout function families must be independent")
        seen |= classes
        for case in rows:
            raw = FENCE + case["prefix"]
            case["prompt"] = original.prior.code_prompt(case) + "\n" + raw
            case["input_ids"] = tokens["fixed_masked"].encode(case["prompt"],add_special_tokens=False).ids
            for tok in tokens.values():
                if tok.encode(case["prompt"],add_special_tokens=False).ids != case["input_ids"]:
                    raise ValueError("Model token IDs differ at the causal program slot")
            for key,want in (("right",True),("foil",False)):
                result,_ = SCORER(case,raw+case[key]+"\n"+chr(96)*3)
                if result != want:
                    raise ValueError(f"Independent Python fixture check failed for {case['id']}")
        filepath = WORK/f"{split}.json"
        write_json(filepath,rows)
        split_proofs[split] = {"sha256":sha(filepath),"cases":len(rows),"assertions":sum(len(q["tests"]) for q in rows)}
    files = (Path(__file__),Path(fixture.__file__),PARENT,original.LOCK,*paths.values())
    plan = {"pins":{str(f):sha(f) for f in files},"suites":split_proofs,"models":models,
            "stops":historical["stops"],"shapes":[4,1],"cap":48,"parameters":PARAMS,
            "gate":{"independent_source_families":2,"max_margin":3.5,"max_rank":8},
            "scope":"Same-parameter fixed fusion and complete teachers. All results are free suffix completion "
                    "from the supplied code prefix. Source donors and paired literal controls determine "
                    "whether to fit; the eight held-out functions remain unread by the solver."}
    failed = REPORT/"protocol.input_layout_preflight.json"
    if failed.exists():
        if READ(failed)["suites"] != split_proofs:
            raise ValueError("Fixing the A/A head layout changed frozen cases")
        plan["pins"][str(failed)] = sha(failed)
    write_json(LOCK,plan)
    return plan


def cases(plan,split):
    path = WORK/f"{split}.json"
    verify(path,plan["suites"][split]["sha256"])
    return READ(path)


def open_role(plan,role,device):
    if role in ROLES[1:]:
        return original.open_role(plan,role,device)
    spec = plan["models"][role]
    path = Path(spec["path"])
    verify(path/"model.safetensors",spec["weights_sha256"])
    verify(path/"config.json",spec["config_sha256"])
    verify(path/"tokenizer.json",spec["tokenizer_sha256"])
    model = original.teachers.common.load_model(path,device).requires_grad_(False)
    if model.dtype != torch.bfloat16 or sum(x.numel() for x in model.parameters()) != PARAMS:
        raise ValueError("The original BF16 physical parameter budget changed")
    return model,Tokenizer.from_file(str(path/"tokenizer.json"))


def score(tok,case,output,stops):
    stop = next((i for i,t in enumerate(output) if t in stops),None)
    suffix = output[:stop]
    text = tok.decode(suffix,skip_special_tokens=False)
    correct,status = SCORER(case,FENCE + case["prefix"] + text)
    return {"id":case["id"],"family":case["family"],"mode":case["mode"],"tokens":suffix,
            "terminal":output[stop] if stop is not None else None,
            "correct":correct,"strict":correct and stop is not None,"status":status}


@torch.inference_mode()
def generate(model,tok,records,plan,shape,force=None):
    settings = GenerationConfig(max_new_tokens=plan["cap"],do_sample=False,
                                pad_token_id=model.config.pad_token_id,eos_token_id=plan["stops"],
                                use_cache=True,output_logits=True,return_dict_in_generate=True)
    rows, states = [], []
    head = model.lm_head
    with olmo_layer_rope(model):
        for offset in range(0,len(records),shape):
            cohort = records[offset:offset+shape]
            width = max(len(q["input_ids"]) for q in cohort)
            ids = [[settings.pad_token_id]*(width-len(q["input_ids"]))+q["input_ids"] for q in cohort]
            mask = [[0]*(width-len(q["input_ids"]))+[1]*len(q["input_ids"]) for q in cohort]
            inputs = torch.tensor(ids,device=model.device)
            memory = []

            def keep(module,args,logits):
                if not memory:
                    if not torch.equal(module.forward(args[0]),logits):
                        raise ValueError("Native first-head A/A with unchanged input layout failed")
                    memory.append((args[0][:,-1,:].detach().clone(),logits[:,-1,:].detach().clone()))

            tap = head.register_forward_hook(keep)
            try:
                result = model.generate(input_ids=inputs,attention_mask=torch.tensor(mask,device=model.device),
                                        generation_config=settings,logits_processor=[] if force is None else [force])
            finally:
                tap.remove()
            raw = result.logits[0]
            if not torch.equal(memory[0][1].float(),raw.float()):
                raise ValueError("The stored first-step state did not reproduce all native logits")
            for q,seq,scores,state in zip(cohort,result.sequences.tolist(),raw,memory[0][0],strict=True):
                ranked = scores.argsort(descending=True,stable=True)[:16].tolist()
                if force is None and seq[width] != ranked[0]:
                    raise ValueError("Recorded first token differs from full native argmax")
                values = {str(t):float(scores[t]) for t in ranked}
                answer = score(tok,q,seq[width:],plan["stops"])
                rows.append(answer | {"top":ranked,"scores":values})
                states.append(state.float().cpu().numpy())
    return rows,np.stack(states)


def assess(plan,role,gpu):
    records = cases(plan,"source")
    with leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        started = monotonic()
        model,tok = open_role(plan,role,device)
        print(role,"loaded",round(monotonic()-started,2),flush=True)
        for shape in plan["shapes"]:
            stem = f"{role}_source_b{shape}"
            predictions,vectors = WORK/f"{stem}.json",WORK/f"{stem}.npy"
            if (REPORT/f"{stem}.json").exists():
                continue
            rows, states = generate(model,tok,records,plan,shape)
            write_json(predictions,{"rows":rows})
            np.save(vectors,states,allow_pickle=False)
            counts = {mode:sum(r["strict"] for r in rows if r["mode"]==mode) for mode in fixture.DESCRIPTIONS}
            write_json(REPORT/f"{stem}.json",{"pins":{str(LOCK):sha(LOCK),str(predictions):sha(predictions),
                                                    str(vectors):sha(vectors)},
                                             "role":role,"shape":shape,"gpu":gpu,"counts":counts})
            print(role,shape,counts,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("freeze",*ROLES))
    parser.add_argument("--gpu",type=int,default=7)
    args = parser.parse_args()
    locked = freeze()
    if args.role == "freeze":
        print(locked["suites"],flush=True)
    else:
        assess(locked,args.role,args.gpu)
