"""Restore contiguous OLMo Q/K depth bands at similar actual parameter costs."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import audit_olmo3_fused_compression_components as components
from scripts import olmo3_compress_fused_teacher as transfer
from scripts.ifeval_run import sha, verify, write_json


REPORT = transfer.REPORT.with_name("physical_compression_transfer_qk_depth")
WORK = transfer.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
ROLES = ("early", "middle", "late")


def partition(costs):
    cumulative = [0]
    for cost in costs:
        cumulative.append(cumulative[-1] + cost)
    total = cumulative[-1]
    def objective(p, q):
        deviation = [3*cumulative[p]-total, 3*(cumulative[q]-cumulative[p])-total, 2*total-3*cumulative[q]]
        return max(map(abs, deviation)), sum(x*x for x in deviation), p, q
    _,_,p,q = min(objective(p,q) for p in range(1,len(costs)-1) for q in range(p+1,len(costs)))
    return bounds_to_groups((0,p,q,len(costs)))


def bounds_to_groups(points):
    return {role:list(range(lo,hi)) for role,(lo,hi) in zip(ROLES,zip(points[:-1],points[1:],strict=True),strict=True)}


def freeze():
    if LOCK.exists():
        plan = transfer.panel.read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan
    prior = components.freeze()
    spec = prior["replacement_coordinates"]["restore_qk"]
    costs = [0] * 32
    for key, shapes in spec.items():
        layer = int(key.split(".")[2])
        costs[layer] += components.shape_number(shapes["dense"])-components.shape_number(shapes["before"])
    groups = partition(costs)
    paths = (Path(__file__),Path(transfer.__file__),Path(components.__file__),components.LOCK,transfer.LOCK)
    plan = {"pins":{str(p):sha(p) for p in paths},"groups":groups,"cost_by_layer":costs,"shape_table":spec,
            "added":{role:sum(costs[i] for i in indices) for role,indices in groups.items()},
            "fused":prior["physical_parent"],"compact":prior["strictly_reloaded_compact"],
            "scope":"Three contiguous depth bands are partitioned solely by original physical restoration costs. "
                    "Restore exact complete Q and K rows and gains in one band. Existing vocabulary, FFNs and all other "
                    "tensors are unchanged. One in-memory intervention per arm; report all old exposed 16+16 outcomes. "
                    "No training, new data, deployed checkpoint, or reading heldout prompts or outputs."}
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    return plan


def restore(model, plan, role, device):
    from drydistill.query_compact import CompactProjection, PROJECTION_CONFIGS
    original = dict(model.named_parameters())
    source = plan["fused"]
    selected = set(plan["groups"][role])
    updated = set()
    with ExitStack() as stack:
        raw = transfer.readers(stack, Path(source["path"]),source["shards"])
        for i in selected:
            attn = model.model.layers[i].self_attn
            for s in ("q","k"):
                w,n = (f"model.layers.{i}.self_attn.{s}_{x}.weight" for x in ("proj","norm"))
                source_w, source_n = raw[w].get_tensor(w),raw[n].get_tensor(n)
                if not isinstance(getattr(attn,f"{s}_proj"),CompactProjection):
                    raise ValueError("The registered loaded coordinate was not compressed")
                setattr(attn,f"{s}_proj",components.dense_linear(source_w,device))
                getattr(attn,f"{s}_norm").weight = components.dense_parameter(source_n,device)
                getattr(model.config, PROJECTION_CONFIGS[s])[i] = None
                updated.update((w,n))
    params = dict(model.named_parameters())
    if len(updated) != 4*len(selected) or any(params[name] is not value for name,value in original.items() if name not in updated):
        raise ValueError("In-memory restoration affected an unrelated tensor")
    expected = plan["compact"]["parameters"] + plan["added"][role]
    if sum(x.numel() for x in params.values()) != expected:
        raise ValueError("Incorrect physically restored parameter count")
    return model


def evaluate(plan, role, device):
    package = plan["compact"]
    write_json(REPORT/f"{role}.json",package | {"parameters":package["parameters"]+plan["added"][role],
               "diagnostic_protocol_sha256":sha(LOCK)})
    native = transfer.load_paired_parent_vocab
    def load(folder, gpu):
        return restore(native(folder,gpu),plan,role,gpu)
    with patch.multiple(transfer, REPORT=REPORT, WORK=WORK, load_paired_parent_vocab=load):
        transfer.evaluate(transfer.freeze(),role,device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=(*ROLES,"freeze"))
    parser.add_argument("--gpu",type=int,default=0)
    args = parser.parse_args()
    trial = freeze()
    print("Locked Q/K depth partition",sha(LOCK),trial["groups"],trial["added"],flush=True)
    if args.role != "freeze":
        with (transfer.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gpu = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            evaluate(trial,args.role,gpu)
