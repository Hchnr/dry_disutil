"""Extend the exact serial split-K kernel to profiled members of the same dispatch family."""

import argparse
import fcntl
import json
import re
from hashlib import file_digest
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_odd_k_segment_replay as bench
import torch
import torch.nn.functional as F
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = bench.ROOT / "matched_dispatch_family"
DISCOVERY = ROOT / "dispatch.json"
DISCOVERY_LOCK = ROOT / "dispatch_protocol.json"
LOCK = ROOT / "protocol.json"
MATCH = re.compile(r"cutlass_75_tensorop_bf16_s1688gemm_bf16_(128|256)x128_tn_align1")


def discovery_protocol(binary):
    earlier = bench.freeze(binary)
    name = bench.long.old.ROLES[1]
    model = earlier["models"][name]
    source = Path(model["path"]) / "model.safetensors"
    p = {"sources": {str(p): sha256(p) for p in (Path(__file__), bench.LOCK, binary,
                                                  Path(bench.boundary.__file__), bench.boundary.LOCK)},
         "exact_checkpoint": {"path": str(source), "sha256": model["sha256"]["model.safetensors"]},
         "shape": list(bench.SHAPE), "device": bench.GPU, "dispatch_name": MATCH.pattern,
         "policy": "Run each odd K with its actual frozen executable weight on contiguous BF16 input "
                   "and record the only native kernel's tile and split grid. The selection depends "
                   "only on its dispatch family. Even widths and outside kernels remain native. "
                   "The second lock reuses the compiled kernel and original fit-free cases."}
    ROOT.mkdir(parents=True, exist_ok=True)
    if DISCOVERY_LOCK.exists():
        if json.loads(DISCOVERY_LOCK.read_text()) != p:
            raise ValueError("The dispatch-only discovery protocol changed")
    else:
        save(DISCOVERY_LOCK, p)
    return p


@torch.inference_mode()
def discover(binary, scratch):
    plan = discovery_protocol(binary)
    if DISCOVERY.exists():
        raise FileExistsError(DISCOVERY)
    gpu = bench.GPU
    with Path(f"/tmp/dry_disutil_20261218/cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.use_deterministic_algorithms(True)
        device = f"cuda:{gpu}"
        with Path(plan["exact_checkpoint"]["path"]).open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        if digest != plan["exact_checkpoint"]["sha256"]:
            raise ValueError("The fixed physical student changed")
        scratch.mkdir(parents=True, exist_ok=True)
        hidden = torch.ones(bench.SHAPE,device=device,dtype=torch.bfloat16)
        records = {}
        with safe_open(plan["exact_checkpoint"]["path"],framework="pt") as model:
            all_names = model.keys()
            names = sorted((key for key in all_names if key.endswith(".k_proj.weight")),
                           key=lambda key: int(key.split(".")[2]))
            for i,key in enumerate(names):
                width = model.get_slice(key).get_shape()[0] - 1
                record = {"executed_width": width}
                if width % 2:
                    weight = model.get_tensor(key)[:-1].to(device)
                    F.linear(hidden,weight)
                    trace = bench.boundary.profile(hidden,weight,scratch)
                    candidates = [(node,MATCH.search(node["name"])) for node in trace]
                    candidates = [(node,m) for node,m in candidates if m is not None]
                    record["native"] = trace
                    if len(candidates) == 1:
                        node, m = candidates[0]
                        record["eligible_spec"] = [width, node["args"]["grid"][2], int(m.group(1))]
                    del weight
                records[i] = record
        save(DISCOVERY, {"discovery_protocol_sha256":sha256(DISCOVERY_LOCK), "profiles":records})
        print("eligible", {i:a["eligible_spec"] for i,a in records.items() if "eligible_spec" in a}, flush=True)


def freeze(binary):
    discovery_protocol(binary)
    found = json.loads(DISCOVERY.read_text())
    if found["discovery_protocol_sha256"] != sha256(DISCOVERY_LOCK):
        raise ValueError("The CUDA dispatch receipt differs from the locked protocol")
    profiles = found["profiles"]
    table = {i:r["eligible_spec"] for i,r in profiles.items() if "eligible_spec" in r}
    if any(table[str(k)] != list(v) for k,v in bench.LAYER_PLAN.items()) or len(profiles) != 32:
        raise ValueError("The family receipt does not reproduce the three original shapes")
    old = bench.freeze(binary)
    p = old | {"layer_plan":table, "source_sha256":old["source_sha256"] | {
        str(s):sha256(s) for s in (Path(__file__),DISCOVERY_LOCK,DISCOVERY,bench.LOCK)
    }, "family": "Every physically matched odd K running the exact tested CUDA kernel family. "
                 "Strictly require all real projection and repair bits before timing or building "
                 "an independently checked full request. Unregistered layers keep the default."}
    if LOCK.is_file():
        if json.loads(LOCK.read_text()) != p:
            raise ValueError("The all-layer dispatch family lock changed")
    else:
        save(LOCK,p)
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("discover","freeze","run"))
    parser.add_argument("--binary",type=Path,
                        default=Path("/tmp/dry_disutil_20261218/olmo_odd_k_segments/segment_replay.so"))
    parser.add_argument("--scratch",type=Path,
                        default=Path("/tmp/dry_disutil_20261218/olmo_odd_k_segments/family"))
    args = parser.parse_args()
    if args.action == "discover":
        discover(args.binary,args.scratch)
    else:
        plan = freeze(args.binary)
        print("all-layer protocol",sha256(LOCK),flush=True)
        if args.action == "run":
            table = {int(i):tuple(v) for i,v in plan["layer_plan"].items()}
            with patch.multiple(bench,ROOT=ROOT,LOCK=LOCK,LAYER_PLAN=table):
                bench.run(plan,args.binary)
