"""Verify saved 32B FFN restorations against compact and fully dense weights."""

from contextlib import ExitStack
from math import prod

from safetensors import safe_open
import torch

import olmo32b_rank1024_ffn_reinvestment as trial


class Checkpoint:
    def __init__(self, path, stack):
        self.index = trial.base.read(path / trial.first.INDEX)["weight_map"]
        self.shards = {s: stack.enter_context(safe_open(path / s, framework="pt", device="cpu"))
                       for s in sorted(set(self.index.values()))}

    def tensor(self, name):
        return self.shards[self.index[name]].get_tensor(name)

    def parameter_count(self):
        return sum(prod(self.shards[s].get_slice(k).get_shape()) for k,s in self.index.items())


def exact(a, b):
    return a.dtype == b.dtype == torch.bfloat16 and a.view(torch.int16).equal(b.view(torch.int16))


def audit_layer(parent, output, teacher, restoration):
    keys = [f"model.layers.{restoration['layer']}.mlp.{name}_proj.weight" for name in trial.body.PROJECTIONS]
    old = [parent.tensor(k) for k in keys]
    observed = [output.tensor(k) for k in keys]
    dense = [teacher.tensor(k) for k in keys]
    ids = torch.tensor(restoration["ids"])
    sample = [5, 155, 867, 1901, 3027, 5114]
    marker = torch.cat((observed[0][:,sample],observed[1][:,sample]),dim=-1).view(torch.int16)
    inserted = torch.cat((dense[0][ids][:,sample],dense[1][ids][:,sample]),dim=-1).view(torch.int16)
    found = (marker[:,None,:] == inserted[None,:,:]).all(dim=-1)
    if not found.sum(0).eq(1).all() or len(observed[0])!=len(old[0])+len(ids):
        raise ValueError("A new channel did not match its unique teacher coordinate")
    locations = found.long().argmax(0)
    if not locations.diff().gt(0).all():
        raise ValueError("Restored teacher coordinates lost their original order")
    retained = torch.ones(len(marker),dtype=torch.bool)
    retained[locations] = False
    teacher_matches = all(exact(c[locations], b[ids]) for c,b in zip(observed[:2],dense[:2],strict=True)) and exact(
        observed[2][:,locations],dense[2][:,ids])
    preserved = all(exact(c[retained], b) for c,b in zip(observed[:2],old[:2],strict=True)) and exact(
        observed[2][:,retained],old[2])
    if not teacher_matches or not preserved:
        raise ValueError("Actual weight bytes changed outside of exact teacher insertions")
    return {"layer":restoration["layer"],"original_width":len(old[0]),"candidate_width":len(observed[0]),
            "restored_teacher_ids":ids.tolist(),"candidate_locations":locations.tolist()}


def run():
    root = trial.REPORT
    build = trial.base.read(root / "construction.json")
    if build["protocol_sha256"] != trial.shared.sha256(root / "protocol.json"):
        raise ValueError("Wrong active protocol")
    manifest_name = trial.first.accepted.MANIFEST
    prior = trial.base.read(trial.PARENT / manifest_name)
    report = {}
    with ExitStack() as inputs:
        parent = Checkpoint(trial.PARENT,inputs)
        teacher = Checkpoint(trial.body.SOURCE,inputs)
        for role,row in build["roles"].items():
            path = trial.OUT / role
            source = path / manifest_name
            if trial.shared.sha256(source) != row["manifest_sha256"]:
                raise ValueError("Wrong physical candidate")
            current = trial.base.read(source)
            untouched = set(prior["files"]) - set(row["rewritten_shards"]) - {trial.first.INDEX,"overlay.json"}
            if any(prior["files"][s] != current["files"][s] or not (path/s).samefile(trial.PARENT/s) for s in untouched):
                raise ValueError("An unaffected physical file changed")
            with ExitStack() as files:
                output = Checkpoint(path,files)
                count = output.parameter_count()
                if count != trial.TARGET or output.index!=parent.index:
                    raise ValueError("Incorrect raw safetensors count or index mapping")
                layers = [audit_layer(parent,output,teacher,r) for r in row["restoration"]]
            report[role] = {"parameters":count,"identical_hardlinked_files":len(untouched),"layers":layers,
                            "teacher_restored":sum(len(layer["restored_teacher_ids"]) for layer in layers)}
            print(role, count, report[role]["teacher_restored"],flush=True)
    trial.shared.save(root / "physical_axis_audit.json",{"construction_sha256":trial.shared.sha256(root/"construction.json"),
                                                        "roles":report})


if __name__ == "__main__":
    torch.set_num_threads(5)
    run()
