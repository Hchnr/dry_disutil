"""Compare the fixed global and local bases on the same 40 previously frozen real targets."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import audit_olmo32b_witness_copy_targets as initial
import olmo32b_rare_output_global_control as trial
from tokenizers import Tokenizer
import torch

REPORT=trial.REPORT/"same_real_targets"
base,shared,first=trial.base,trial.shared,trial.first
ROLE="global_rank1732"
LOCAL="spectral_partition"


def key(x):
    return x["id"],x["token_id"],x["causal_prefix_tokens"],x["prior_distance"]


def freeze(devices):
    texts={task:initial.REPORT/f"{task}.jsonl" for task in shared.TASKS}
    from drydistill.eval_data import read_jsonl

    known={task:list(read_jsonl(path)) for task,path in texts.items()}
    if [len(known[name]) for name in shared.TASKS]!=[4,36] or sum(
            row["prior_distance"] is not None for rows in known.values() for row in rows)!=23:
        raise ValueError("The real-target list must remain exactly the previous 40 occurrences")
    files=(Path(__file__),Path(trial.__file__),Path(initial.__file__),trial.REPORT/"construction.json",
           trial.REPORT/trial.ROLE/"holdout.json",initial.REPORT/"target_pairing_audit.json",
           trial.witnesses.PARENT/first.accepted.MANIFEST,
           trial.grouped.OUT/trial.SPECTRAL/first.accepted.MANIFEST,
           trial.OUT/trial.ROLE/first.accepted.MANIFEST,*texts.values())
    protocol={"source_sha256":{str(p):shared.sha256(p) for p in files},
              "exact_target_keys":{task:[list(key(r)) for r in rows] for task,rows in known.items()},
              "devices":list(map(str,devices)),
              "scope":"Replay exactly the 40 preexisting keys. Compare full original output, old rank253 anchored, "
                      "local spectral and near-parameter-identical rank1732 global output on the same natural "
                      "causal BF16 hidden state. No coefficients or masks changed."}
    path=REPORT/"protocol.json"
    if path.exists() and base.read(path)!=protocol:
        raise ValueError("Frozen 40-key experiment changed")
    if not path.exists():
        shared.save(path,protocol)
    return protocol,known


@torch.inference_mode()
def run(devices):
    plan,known=freeze(devices)
    path=REPORT/"protocol.json"
    device=devices[0]
    settings=shared.PROTOCOL
    with patch.object(first.multi,"ROLE","static_refit"):
        model=first.multi.load_multi(first.PARENT,devices)
    heads={"complete_output":model.lm_head,
           "prior":trial.witnesses.stored_head(trial.witnesses.PARENT,device),
           LOCAL:trial.grouped.read_head(trial.SPECTRAL,device),
           ROLE:trial.witnesses.stored_head(trial.OUT/trial.ROLE,device)}
    tok=Tokenizer.from_file(str(first.PARENT/"tokenizer.json"))
    mask=set(base.read(trial.REPORT/"protocol.json")["tail"])
    out={}
    with shared.olmo_layer_rope(model):
        for task,folder in shared.TASKS.items():
            rows=[]
            for batch in shared.task_inputs(folder,task,tok,settings,settings,None):
                affected=initial.hits(batch,mask)
                if not affected:
                    continue
                states=model.model(input_ids=batch.ids.to(device),use_cache=False).last_hidden_state
                if states.dtype!=torch.bfloat16:
                    raise ValueError("The shared real hidden states must be native BF16")
                hidden=states.flatten(0,1).index_select(0,batch.select.to(device))
                chunk=settings["logits_chunk"]
                for begin in range(0,len(hidden),chunk):
                    entries=[row for row in affected if begin<=row[0]<begin+chunk]
                    if not entries:
                        continue
                    relative=torch.tensor([e[0]-begin for e in entries],device=device)
                    labels=torch.tensor([e[2] for e in entries],device=device)
                    both={}
                    for name,head in heads.items():
                        scores=head(hidden[begin:begin+chunk])
                        if scores.dtype!=torch.bfloat16 or scores.shape[-1]!=100278:
                            raise ValueError("The controlled original softmax shape or dtype changed")
                        logits=scores.index_select(0,relative).float()
                        target=logits.gather(-1,labels[:,None]).flatten()
                        both[name]=torch.stack((target,logits.logsumexp(-1)-target),1).tolist()
                    for j,(_,ident,label,end,distance) in enumerate(entries):
                        rows.append({"id":ident,"token_id":label,"causal_prefix_tokens":end,"prior_distance":distance,
                                     "heads":{name:dict(zip(("target_logit","target_nll"),value[j],strict=True))
                                              for name,value in both.items()}})
            if Counter(map(key,rows))!=Counter(tuple(x) for x in plan["exact_target_keys"][task]):
                raise ValueError("The exact previously frozen target/distance inventory was not replayed")
            earlier={key(r):r["heads"] for r in known[task]}
            for each in rows:
                controls=earlier[key(each)]
                if any(controls[name]!=each["heads"][name] for name in ("prior","complete_output")):
                    raise ValueError("Previous complete or prior readout differs at a real frozen position")
            contrasts={}
            for label,ordered in (("previously_in_window",True),("first_in_window",False)):
                aa=[r for r in rows if (r["prior_distance"] is not None)==ordered]
                delta=[r["heads"][ROLE]["target_nll"]-r["heads"][LOCAL]["target_nll"] for r in aa]
                counts=Counter(x["id"] for x in aa)
                contrasts[label]={"global_minus_spectral_mean_NLL":fmean(delta),
                                  "positions_global_lower_NLL":sum(x<0 for x in delta),
                                  "positions_spectral_lower_NLL":sum(x>0 for x in delta),
                                  "positions_equal":sum(x==0 for x in delta),
                                  "group_positions":len(aa),"documents":len(counts),
                                  "largest_document_position_count":max(counts.values()),
                                  "document_position_counts":dict(counts)}
            file=REPORT/f"{task}.jsonl"
            shared.save(file,rows,lines=True)
            out[task]={"raw_file_sha256":shared.sha256(file),"head_means":initial.summarize(rows),"paired":contrasts}
            print(task,out[task],flush=True)
    shared.save(REPORT/"summary.json",{"protocol_sha256":shared.sha256(path),
                "exact_40_inventory_and_previous_two_arms":True,"tasks":out})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices",type=int,nargs=2,default=(1,3))
    args=parser.parse_args()
    if len(set(args.devices))!=2:
        parser.error("Use two distinct CUDA cards")
    REPORT.mkdir(exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(args.devices):
            lease=locks.enter_context((base.ROOT.parent/f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        run(tuple(torch.device(f"cuda:{i}") for i in args.devices))


if __name__=="__main__":
    main()
