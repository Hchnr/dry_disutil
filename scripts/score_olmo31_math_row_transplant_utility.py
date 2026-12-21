"""Apply the original common-base utility gate to the frozen Math3.1 forward row."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

from drydistill.eval_report import paired_accuracy
from scripts import report_query_quality_gate as gate
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_rebalanced_public_base import interval, matching_inputs
from scripts.score_olmo31_donor_utility import PUBLIC, reference

ROLE="math_forward"
CONSTRUCTION=next(Path("reports").glob("**/answer_boundary/math_row_transplant/construction.json"))
REPORT=CONSTRUCTION.parent/"utility_math_forward"
LOCK=REPORT/"protocol.json"
TASKS=("piqa","arc_easy","hellaswag")


def identity(path):
    s=path.stat()
    return {"device":s.st_dev,"inode":s.st_ino,"bytes":s.st_size,"mtime_ns":s.st_mtime_ns}


def freeze():
    proof=read_json(CONSTRUCTION)
    experiment=CONSTRUCTION.with_name("protocol.json")
    verify(experiment,proof["protocol_sha256"])
    original=read_json(experiment)
    artifact=proof["artifacts"][ROLE]
    if (artifact["parameters"]!=original["parameter_count"]
            or artifact["changed_keys"]!=[original["row_key"]]
            or artifact["changed_row"]!=original["row_id"]):
        raise ValueError("Expected only the frozen forward Math3.1 row artifact")
    model=Path(artifact["path"])
    settings=read_json(reference.LOCK)
    public=read_json(reference.canonical.REFERENCE)
    if list(TASKS)!=public["gate"]["macro_tasks"]:
        raise ValueError("The common-base macro changed")
    if any(settings["datasets"][task]!=public["datasets"][task] for task in TASKS):
        raise ValueError("The existing topology scorer changed a common-base task")
    metadata=original["math_sidecars"]|artifact["shards"]
    if set(read_json(model/"model.safetensors.index.json")["weight_map"].values())!=set(artifact["shards"]):
        raise ValueError("Model index does not refer to exactly the frozen shards")
    cached={}
    for task in TASKS:
        corpus=settings["datasets"][task]["file"]
        verify(Path(corpus["path"]),corpus["sha256"])
        gate.checked_runs(public,PUBLIC,"teacher",task)
        for name in ("collected.json",f"{task}.jsonl"):
            f=PUBLIC/task/"teacher"/name
            cached[str(f)]=sha(f)
    # The two native worker processes share the initial full shard verification.
    # Every resume still checks the identities of the exact files that were hashed.
    for fname in sorted(set(metadata)-set(artifact["shards"])):
        verify(model/fname,metadata[fname])
    if metadata["tokenizer.json"]!=public["frozen_files"]["teacher"]["tokenizer.json"]["sha256"]:
        raise ValueError("Math3.1 does not match the original public-base tokenizer")
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/"protocol.lease").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        marks={n:identity(model/n) for n in artifact["shards"]}
        if not LOCK.exists():
            for fname,expected in artifact["shards"].items():
                verify(model/fname,expected)
            if any(identity(model/n)!=mark for n,mark in marks.items()):
                raise ValueError("Candidate weights changed during verification")
        pins={str(p):sha(p) for p in (Path(__file__),CONSTRUCTION,experiment,reference.LOCK,
                                     reference.canonical.REFERENCE,Path("scripts/score_olmo31_donor_utility.py"))}
        for fname,fingerprint in settings["scorer"].items():
            verify(Path(fname),fingerprint)
        result={"role":ROLE,"model_paths":{ROLE:str(model)},
                "frozen_files":{ROLE:{n:{"path":str(model/n),"sha256":h} for n,h in metadata.items()}},
                "datasets":{t:settings["datasets"][t] for t in TASKS},"scorer":settings["scorer"],
                "settings":settings["settings"],"gate":public["gate"],"count":artifact["parameters"],
                "reference_outputs":cached,"shard_file_identity_at_sha_verification":marks,"sources":pins,
                "purpose":"Positive one-row Math3.1 artifact only. Reuse the original cached common-base "
                          "PIQA, ARC-Easy, HellaSwag outcomes and the paired limits. No baseline forward."}
        if LOCK.exists():
            if read_json(LOCK)!=result:
                raise ValueError("Frozen utility protocol, baseline or physical files changed")
        else:
            write_json(LOCK,result)
        return result


def result_path(plan):
    return Path(plan["model_paths"][ROLE]).parent/"utility_math_forward"


def run(plan,tasks,device):
    config=plan["settings"]
    folder=Path("/tmp/dry_disutil_20261218")
    with (folder/f"cuda{device[-1]}.lease").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for task in tasks:
            print(f"Scoring {ROLE}/{task} on {device}",flush=True)
            subprocess.run([sys.executable,"scripts/compression_nll.py","--task",task,
                            "--data",str(reference.canonical.DATA),"--device",device,
                            "--context",str(config["context_length"]),
                            "--tokens-per-batch",str(config["tokens_per_batch"]),
                            "--logits-chunk",str(config["logits_chunk"]),
                            "--output",str(result_path(plan)/task),"--olmo-layer-rope","--fused",
                            "--models",f"{ROLE}={plan['model_paths'][ROLE]}"],check=True)


def report(plan):
    public=read_json(reference.canonical.REFERENCE)
    archive=result_path(plan)
    tok=Tokenizer.from_file(plan["frozen_files"][ROLE]["tokenizer.json"]["path"])
    original=Tokenizer.from_file(public["frozen_files"]["teacher"]["tokenizer.json"]["path"])
    rng=np.random.default_rng(plan["settings"]["seed"])
    results,draws={},[]
    for task in TASKS:
        before,b=gate.checked_runs(public,PUBLIC,"teacher",task)
        after,a=gate.checked_runs(plan,archive,ROLE,task)
        if (before["protocol"]!=after["protocol"] or after["parameters"]!=plan["count"]
                or [(r["id"],r["label"]) for r in a]!=[(r["id"],r["label"]) for r in b]):
            raise ValueError(f"Different prompts, labels, native scorer or parameter count: {task}")
        matches=matching_inputs(Path(plan["datasets"][task]["file"]["path"]),(original,tok))
        x,y=(np.array([v["correct"] for v in rows],dtype=np.int8) for rows in (a,b))
        sampled=paired_accuracy(x,y,plan["settings"]["paired_bootstrap"],rng)
        draws.append(sampled)
        results[task]=interval(sampled,plan["gate"]["each_core_task_lower_pp"],100*(x-y).mean()) | {
           "items":len(x),"common_base_accuracy_pct":float(100*y.mean()),"math_forward_accuracy_pct":float(100*x.mean()),
           "wrong_to_correct":int((x>y).sum()),"correct_to_wrong":int((x<y).sum()),
           "changed_predictions":sum(u["pred"]!=v["pred"] for u,v in zip(a,b,strict=True)),
           "matched_prompt_choice_encodings":matches,"raw_sha256":sha(archive/task/ROLE/f"{task}.jsonl")}
    average=interval(np.stack(draws).mean(0),plan["gate"]["macro_accuracy_lower_pp"],
                    np.mean([x["delta_pp"] for x in results.values()]))
    for measure in ("common_base_accuracy_pct","math_forward_accuracy_pct"):
        average[measure]=float(np.mean([x[measure] for x in results.values()]))
    passed=average["gate"] and all(x["gate"] for x in results.values())
    answer={"protocol_sha256":sha(LOCK),"candidate_model":plan["model_paths"][ROLE],
            "questions":sum(x["items"] for x in results.values()),"physical_parameters":plan["count"],
            "results":results,"macro":average,"all_common_base_gates_pass":passed}
    write_json(REPORT/"scores.json",answer)
    print(answer,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run","report"))
    cli.add_argument("--tasks",nargs="+",choices=TASKS,default=TASKS)
    cli.add_argument("--device",choices=("cuda:6","cuda:7"),default="cuda:6")
    args=cli.parse_args()
    plan=freeze()
    if args.action=="run":
        run(plan,args.tasks,args.device)
    elif args.action=="report":
        report(plan)
    else:
        print(sha(LOCK),flush=True)
