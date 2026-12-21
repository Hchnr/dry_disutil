"""Compare accepted 32B FFN reinvestment and rank-1280 weights on one device pair."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer
import torch

import bench_olmo32b_rank1280_b1_split_graph as previous
import olmo32b_rank1024_ffn_reinvestment as trial


audit, resident = previous.audit, previous.resident
REPORT = trial.REPORT / "paired_runtime"
C4 = Path("data/query_c4_host_holdout/wiki_c4_confirmation.jsonl")
PREVIOUS_ROLE = trial.accepted.ROLES[1]
NEW_ROLE = trial.ROLES[1]
PACKAGES = {"rank1280": trial.accepted.OUT / PREVIOUS_ROLE, "rank1024_ffn": trial.OUT / NEW_ROLE}
ARMS = {"rank1280_a":"rank1280", "rank1280_b":"rank1280", "rank1024_ffn":"rank1024_ffn"}
ORDERS = tuple(permutations(ARMS))
MODES = ("stock", "split_cuda_graph")
BOOTSTRAP, SEED = 20000, 48290


def freeze(output, devices):
    verdicts = (trial.accepted.REPORT / "outcome.json", trial.REPORT / "outcome.json")
    for proof,role in zip(verdicts,(PREVIOUS_ROLE,NEW_ROLE),strict=True):
        result = trial.base.read(proof)
        if (result["selected"],result["independent_pass"],result["original_utility"]) != (role,True,"pass"):
            raise ValueError("Only the two already qualified physical packages are eligible")
    manifests = {role:path / trial.first.accepted.MANIFEST for role,path in PACKAGES.items()}
    counts = {role:trial.base.read(source)["physical_parameters"] for role,source in manifests.items()}
    if list(counts.values()) != [trial.accepted.TARGET,trial.TARGET]:
        raise ValueError("Physical model count differs from the original results")
    old,new = PACKAGES.values()
    if (old/"tokenizer.json").read_bytes() != (new/"tokenizer.json").read_bytes():
        raise ValueError("Tokenizer bytes differ")
    overlays = [trial.base.read(p/"overlay.json") for p in PACKAGES.values()]
    if overlays[0]["projections"] != overlays[1]["projections"]:
        raise ValueError("Compact attention layouts differ")
    before,after = (descriptor["ffn_widths"] for descriptor in overlays)
    changes = {str(i):[x,y] for i,(x,y) in enumerate(zip(before,after,strict=True)) if x != y}
    if len(changes)!=8 or any(y-x!=16 for x,y in changes.values()):
        raise ValueError("Expected the frozen eight 16-coordinate FFN expansions")
    pg = json.loads(json.dumps(previous.b1.prefix_record(previous.BOOK)))
    plan_path = previous.REPORT / "protocol.json"
    if trial.base.read(plan_path)["b1"] != pg:
        raise ValueError("Frozen real PG-19 prefix differs from its prior native benchmark")
    tokenizer = Tokenizer.from_file(str(old/"tokenizer.json"))
    c4 = next(row for row in resident.read_jsonl(C4)
              if len(tokenizer.encode(row["text"],add_special_tokens=False).ids)>=1280)
    c4_ids = tokenizer.encode(c4["text"],add_special_tokens=False).ids[:1280]
    sources = (Path(__file__),Path(previous.b1.__file__),Path(resident.__file__),
               Path("scripts/olmo32b_single_split_decoder.py"),Path("scripts/olmo32b_split_decoder_graph.py"),
               plan_path,previous.BOOK,C4,*verdicts,*manifests.values(),
               *(p/name for p in PACKAGES.values() for name in ("overlay.json","tokenizer.json",trial.first.INDEX)))
    plan = {"devices":list(map(str,devices)),"split_after_layer":32,"precision":"BF16 native SDPA",
            "paths":{role:str(p) for role,p in PACKAGES.items()},"parameters":counts,"ffn_widths_changed":changes,
            "prompts":{"pg19_b1_3584":pg,"c4_b1_1280":{"document":c4["id"],"source":str(C4),"ids":c4_ids}},
            "outputs":resident.STEPS,"orders":ORDERS,"warmup_requests_per_arm":1,"draws":BOOTSTRAP,"seed":SEED,
            "timing_scope":"Both models resident on the same device pair. Fresh cache per request. Each greedy "
                           "token is delivered to the host before the next call. Exactly 24 deliveries, recording "
                           "EOS occurrences. Benchmark setup, model loading, and tokenization are outside timing. "
                           "Only time the CUDA graph if both packages pass full same-weight BF16 logits, cache, "
                           "actual IDs, and call-count parity on both fixed prompts.",
            "source_sha256":{str(p):trial.shared.sha256(p) for p in sources}}
    if (output/"protocol.json").exists():
        raise ValueError("Choose a fresh timing directory")
    audit.dump(output/"protocol.json",plan)
    return plan,tokenizer


def summary(rows):
    rng=np.random.default_rng(SEED)
    result={}
    for key in resident.MEASURES:
        previous_a, previous_b, current = ([round_[arm][key] for round_ in rows] for arm in ARMS)
        aa=[100*(a/b-1) for a,b in zip(previous_a,previous_b,strict=True)]
        delta=[100*(c/((a+b)/2)-1) for a,b,c in zip(previous_a,previous_b,current,strict=True)]
        result[key]={"rank1280_median_ms":median((a+b)/2 for a,b in zip(previous_a,previous_b,strict=True)),
                     "rank1024_ffn_median_ms":median(current),
                     "rank1280_a_vs_b":resident.bootstrap_percent(aa,rng,BOOTSTRAP),
                     "new_vs_mean_of_old":resident.bootstrap_percent(delta,rng,BOOTSTRAP)}
    return result


@torch.inference_mode()
def run(output,devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan,tokenizer=freeze(output,devices)
    started=perf_counter()
    models={}
    for role,path in PACKAGES.items():
        models[role]=trial.anchors.load(path,devices)
        print("Resident accepted package",role,flush=True)
    receipt=audit.spectral.previous.control.physical_receipt(models,devices)
    receipt["strict_load_seconds"]=perf_counter()-started
    if any(count!=receipt["models"][role]["parameters"] for role,count in plan["parameters"].items()):
        raise ValueError("Strict native loader produced a different parameter count")
    audit.dump(output/"residency.json",receipt)
    prompts={name:torch.tensor([item["ids"]],device=devices[0]) for name,item in plan["prompts"].items()}
    with ExitStack() as rope:
        for net in models.values():
            rope.enter_context(trial.shared.olmo_layer_rope(net))
        graphs={}

        def request(name,role,mode,exact=False):
            active=graphs[role] if mode==MODES[1] else None
            count=active.counts if active else None
            with active.active(1,use_split=True) if active else nullcontext():
                row,state=resident.stream(models[role],prompts[name],devices,audit=exact)
            if active:
                calls=tuple(b-a for a,b in zip(count,active.counts,strict=True))
                expected=(64,0,0,64*(resident.STEPS-1),64*(resident.STEPS-1),0,0)
                if calls!=expected:
                    raise ValueError(f"Unexpected B1 CUDA graph coverage for {name}/{role}: {calls} != {expected}")
                row["graph_calls"]=calls
            return row,state

        expected_ids={}
        parity={}
        for name in prompts:
            for role in models:
                a=request(name,role,MODES[0],True)
                b=request(name,role,MODES[0],True)
                expected_ids[name,role]=a[0]["delivered"]
                parity[name,role]=compatibility_exact(a,b)
                del a,b
        eligible=list(MODES)
        graph_proof={}
        try:
            for role,net in models.items():
                graphs[role]=previous.b1.ActiveBatch(net)
            resident.synchronize(devices)
            for name in prompts:
                for role in models:
                    a=request(name,role,MODES[0],True)
                    b=request(name,role,MODES[1],True)
                    graph_proof[f"{name}/{role}"]=compatibility_exact(a,b)
                    del a,b
        except (RuntimeError,ValueError) as error:
            graph_proof["unqualified_reason"]=str(error)
            eligible.remove(MODES[1])
            graphs.clear()
        continuations={name:{role:{"ids":[row[0] for row in expected_ids[name,role]],
                                    "text":tokenizer.decode([row[0] for row in expected_ids[name,role]],
                                                            skip_special_tokens=False)} for role in models}
                       for name in prompts}
        audit.dump(output/"parity.json",{"stock_aa":{f"{p}/{r}":row for (p,r),row in parity.items()},
                                        "graph_vs_stock":graph_proof,"continuations":continuations,
                                        "validated_modes":eligible})
        print("Exact same-weight audit complete",eligible,flush=True)

        def timed(name,arm,mode):
            role=ARMS[arm]
            row,state=request(name,role,mode)
            if row["delivered"]!=expected_ids[name,role]:
                raise ValueError(f"Timed {name}/{mode}/{arm} changed delivered IDs")
            return row

        rounds={}
        warmup={}
        for name in prompts:
            warmup[name]={mode:{arm:timed(name,arm,mode) for arm in ARMS} for mode in eligible}
            rounds[name]={mode:[] for mode in eligible}
            for i,order in enumerate(ORDERS):
                modes=eligible if i%2==0 else eligible[::-1]
                for mode in modes:
                    rows={arm:timed(name,arm,mode) for arm in order}
                    rounds[name][mode].append(rows)
                    print(name,mode,i+1,{arm:round(row["request_ms"],1) for arm,row in rows.items()},flush=True)
                audit.dump(output/"rounds.json",rounds)
        audit.dump(output/"warmup.json",warmup)
        result={name:{mode:summary(rows) for mode,rows in by_mode.items()} for name,by_mode in rounds.items()}
        audit.dump(output/"result.json",{"rounds_per_prompt_and_mode":len(ORDERS),"modes":eligible,"summary":result})


def compatibility_exact(a,b):
    proof=resident.check_exact(a,b)
    result={k:v for k,v in proof.items() if k not in ("native","cached")}
    if "graph_calls" in b[0]:
        result["graph_calls"]=b[0]["graph_calls"]
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=REPORT)
    args=parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        for i in (5,6):
            lock=locks.enter_context((trial.base.ROOT.parent/f"cuda{i}.lease").open("r+"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.output,[torch.device("cuda:5"),torch.device("cuda:6")])
