"""Recover the verified-repeat assay using isolated, cloned native KV states."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from scripts import audit_olmo31_unit_action_support as native
from scripts import audit_olmo31_verified_repeat_completion as original
from scripts.ifeval_run import sha, verify, write_json

REPORT = original.REPORT / "isolated_recovery"
LOCK = REPORT / "protocol.json"


def freeze():
    if LOCK.exists():
        plan = original.data.read(LOCK)
        for path,digest in plan["pins"].items():
            verify(Path(path),digest)
        return plan
    inherited = original.freeze()
    refs = (Path(__file__),original.LOCK,Path(original.__file__),Path(native.NATIVE.__file__))
    plan = inherited | {"pins":{str(path):sha(path) for path in refs},"batch":1,
                        "source":sorted(inherited["source"],key=lambda q: (
                            q["archive_gate"]!="repeat", q["archive_status"]!="nonstrict",
                            original.choose(q,"isolated-recovery-source-v1"))),
                        "recovery":"The batched predecessor exited after a no-trigger row diverged. Re-run the "
                                   "same fixed author source and untouched holdout inputs with row-isolated native "
                                   "incremental decoding. Capture the first fully emitted qualifying prefix once. "
                                   "The common newline and both different labels share clones of the same live KV "
                                   "cache. Preserve stopping, likelihood gate, and admission thresholds. Write "
                                   "one raw receipt per case to retain complete causal evidence across interruptions."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    print("isolated recovery fixed",len(plan["source"]),len(plan["holdout"]),sha(LOCK),flush=True)
    return plan


def scan(step,tok,case,plan):
    state = step(case["input_ids"])
    generated = []
    trigger, snapshot = None, None
    while len(generated) < plan["cap"]:
        chosen = int(state.logits[0,-1].argmax())
        generated.append(chosen)
        if chosen in plan["stops"] or len(generated) == plan["cap"]:
            break
        state = step([chosen],state.past_key_values)
        if trigger is None and original.MIN_TOKENS <= len(generated) <= original.MAX_TOKENS and (
            "\n" in tok.decode([chosen],skip_special_tokens=False)
        ):
            hit = original.repetition(tok,generated)
            if hit is not None:
                if hit["offset"] != len(generated):
                    raise ValueError("An earlier eligible completion boundary escaped the online replay")
                trigger = hit
                snapshot = deepcopy(state.past_key_values)
    return original.TRIAL.score(tok,case,generated),trigger,snapshot


def branches(step,tok,case,plan,baseline,trigger,snapshot):
    if trigger is None:
        return {role:baseline for role in plan["actions"]},{},False
    prefix = baseline["tokens"][:trigger["offset"]]
    common = next(iter(plan["actions"].values()))[0]
    state = step([common],snapshot)
    scores = state.logits[0,-1].float()
    labels = {name:path[1] for name,path in plan["actions"].items()}
    audit = {"shared_label_actions":{
        name:{"rank":int((scores>scores[token]).sum())+1,"gap":float(scores.max()-scores[token])}
        for name,token in labels.items()
    },"label_logit_mismatch":abs(float(scores[labels["completion"]]-scores[labels["verification"]])),
             "cloned_prefix":len(prefix)}
    arms = {}
    for role,path in plan["actions"].items():
        arms[role],_,_ = native.PILOT.PROOF.branch_rollout(step,tok,case,plan,state,prefix+[common],path[1:])
        if arms[role]["tokens"][:len(prefix)+len(path)] != prefix+path:
            raise ValueError("A matched arm changed the shared history or inserted cue")
    return arms,audit,audit["label_logit_mismatch"] <= plan["maximum_label_logit_mismatch"]


@torch.inference_mode()
def run(plan,split,gpu):
    path = REPORT/f"{split}_paired.json"
    if path.exists():
        result = original.data.read(path)
        verify(LOCK,result["protocol_sha256"])
        for file,digest in result["raw_receipts"].items():
            verify(Path(file),digest)
        return result
    if split == "holdout":
        parent = original.data.read(REPORT/"source_paired.json")
        verify(LOCK,parent["protocol_sha256"])
        if not parent["admitted"]:
            raise ValueError("Row-isolated source did not reach the locked admission threshold")
    save = REPORT / f"{split}_cases"
    save.mkdir(parents=True,exist_ok=True)
    rows, provenance = [], {}
    with original.BASE.models.leases.gpu_lease(gpu) as device:
        model,tok = original.BASE.models.open_role(plan,"fixed_masked",device)
        with native.NATIVE.steppable(model) as step:
            for case in plan[split]:
                key = save/f"{case['id']}.json"
                if key.exists():
                    record = original.data.read(key)
                    verify(LOCK,record["protocol_sha256"])
                else:
                    base,trigger,snapshot = scan(step,tok,case,plan)
                    arm,audit,match = branches(step,tok,case,plan,base,trigger,snapshot)
                    record = {"id":case["id"],"baseline":base,"trigger":trigger,"arm":arm,
                              "audit":audit,"matched":match,"protocol_sha256":sha(LOCK),"gpu":gpu}
                    write_json(key,record)
                provenance[str(key)] = sha(key)
                rows.append(record)
                print("isolated repeat",split,len(rows),record["id"],record["audit"],
                      {arm:{"strict":r["strict"],"value":r["answer"],"eos":r["terminal"]}
                       for arm,r in record["arm"].items()},original.paired(rows,split),flush=True)
                if split=="source" and sum(q["baseline"]["strict"] and not q["arm"]["completion"]["strict"]
                                           for q in rows)>plan["admission"]["maximum_source_baseline_losses"]:
                    # Even perfect results on all remaining traces cannot undo a baseline loss.
                    break
    result = original.paired(rows,split)
    result["planned_n"] = len(plan[split])
    result["futility_stop"] = len(rows) != len(plan[split])
    result["admitted"] = (
        len(result["true_only_gains"]) >= plan["admission"]["minimum_source_true_only_rescues"]
        and len(result["against_baseline_losses"]) <= plan["admission"]["maximum_source_baseline_losses"]
        and not result["futility_stop"]
    )
    write_json(path,result | {"protocol_sha256":sha(LOCK),"raw_receipts":provenance})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","source","holdout"))
    parser.add_argument("--gpu",type=int,default=2)
    args = parser.parse_args()
    config = freeze()
    if args.stage!="freeze":
        run(config,args.stage,args.gpu)
