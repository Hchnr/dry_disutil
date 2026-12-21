"""Matched single-card runtime for the fixed fused 4.996% KL student."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from drydistill.olmo_rope import olmo_layer_rope
from scripts import bench_olmo_paired_parent_real_attention as bench
from scripts import olmo3_qk_readout_budget as qk
from scripts.ifeval_run import sha, verify, write_json


REPORT = qk.REPORT / "runtime_kl"
LOCK = REPORT / "protocol.json"
STUDENT = "fusion_kl"
ROLES = ("teacher", STUDENT)
SOURCE = bench.LOCK


def freeze():
    if LOCK.exists():
        p = qk.transfer.panel.read(LOCK)
        for f,h in p["pins"].items():
            verify(Path(f),h)
        return p
    origin = qk.freeze()
    artifact = qk.REPORT/"kl_budget.json"
    candidate = qk.transfer.panel.read(artifact)
    verify(qk.LOCK,candidate["protocol_sha256"])
    parent = origin["dense"]
    folder = Path(parent["path"])
    previous = qk.transfer.panel.read(SOURCE)
    case = previous["cases"]["pg19"]
    alias_rows = qk.transfer.panel.read(qk.transfer.FUSED_LOCK)["rows"]
    if any(set(row["ids"]) & set(alias_rows) for row in case["requests"]):
        raise ValueError("The prior text workload uses an alias that differs in the fused tokenizer")
    paths = (Path(__file__),Path(bench.__file__),Path(bench.prior.__file__),SOURCE,qk.LOCK,artifact,
             folder/"config.json",folder/"tokenizer.json",Path("src/drydistill/compact_olmo3_short_rank.py"),
             Path("src/drydistill/olmo_paired_parent_runtime.py"),
             Path("src/drydistill/olmo3_fused_dynamic_rollout.py"),
             Path("src/drydistill/olmo3_embedded_prefill_graph.py"))
    p = {"pins":{str(f):sha(f) for f in paths},
         "models":{"teacher":{"path":str(folder),"params":origin["dense_parameters"],
                              "sha256":parent["shards"] | {n:sha(folder/n) for n in ("config.json","tokenizer.json")}},
                   STUDENT:{"path":candidate["path"],"params":candidate["parameters"],"sha256":candidate["files"]}},
         "case":case,"rounds":12,"warmup_rounds":2,"bootstrap":{"replicates":10000,"seed":612209},
         "full_request_teacher_ci95_upper_limit":5.0,"batches":[1,2],"steps":bench.STEPS,
         "scope":"Both real models concurrently resident on one H100. Use the old fixed 640-token PG-19 "
                 "batch, positions and forced continuation inputs. Verify same-weight full logits, IDs, "
                 "prefix and final cache under native versus runtime for forced and free output, then "
                 "time matching forced-length requests. B1 uses graph if both pass exact checks; B2 "
                 "uses eager. Timings are specific to this fixed workload and compare different physical weights."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,p)
    return p


@torch.inference_mode()
def run(plan, gpu):
    pairs = (("teacher",STUDENT),)
    for model in plan["models"].values():
        for name,digest in model["sha256"].items():
            verify(Path(model["path"])/name,digest)
    with (qk.transfer.panel.WORK.parent/f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        if torch.cuda.mem_get_info(device)[0] < 45*2**30:
            raise ValueError("Need simultaneous resident weights and runtime working memory")
        weights = {r:bench.Weight(r,plan["models"][r],device) for r in ROLES}
        result = {"protocol_sha256":sha(LOCK),
                  "storage_bytes":{r:bench.prior.row_storage(w.model) for r,w in weights.items()},"cases":{}}
        with ExitStack() as ctx, patch.multiple(bench,CANDIDATE=STUDENT,CONTRASTS=pairs):
            for item in weights.values():
                ctx.enter_context(olmo_layer_rope(item.model))
            for b in plan["batches"]:
                name=f"pg19_b{b}"
                def update(value):
                    result["cases"][name]=value
                    write_json(REPORT/"result.json",result)
                entry=bench.run_case(weights,plan["case"],b,device,plan,update)
                update(entry)
                print(name,entry["qualified"],entry["mode"],
                      entry.get("timing",{}).get("paired",{}).get(f"{STUDENT}_vs_teacher",{}).get("wall_ms"),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu",type=int,default=2)
    args=ap.parse_args()
    plan=freeze()
    print("Fixed request benchmark",sha(LOCK),flush=True)
    run(plan,args.gpu)
