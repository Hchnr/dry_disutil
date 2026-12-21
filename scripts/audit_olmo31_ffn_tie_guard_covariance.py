"""Separate input diagonal and cross-term response energy for signed BF16 moves."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from scripts import olmo31_ffn_tie_code_guard as guard
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint


def split_energy(x, delta):
    joint = (x @ delta.T).double().square().sum((-1, -2))
    diagonal = x.double().square().sum(1) @ delta.double().square().sum(0)
    return {"joint": joint.tolist(), "diagonal": diagonal.tolist(),
            "off_diagonal": (joint - diagonal).tolist()}


@torch.inference_mode()
def audit(device):
    plan = guard.freeze()
    built = guard.READ(guard.BUILD)
    verify(guard.LOCK, built["protocol_sha256"])
    if built["model"] is None:
        return
    held = plan["held"]
    groups = {"reference_code": plan["code_hold"], "code_prompt": held["code"],
              "math_prompt": held["math"], "wiki": held["wiki"]}
    specs = {"half": plan["models"]["half"], "prior": plan["original_candidate"], "protected": built["model"]}
    result = {}
    with ExitStack() as stack:
        ckpts = {r: Checkpoint(stack, spec) for r, spec in specs.items()}
        net = guard.linear.controls.panel.BASE.common.load_model(Path(specs["half"]["path"]), device)
        for domain, docs in groups.items():
            layers = result[domain] = {}
            states = guard.linear.activations(net, docs)
            for layer in guard.linear.LAYERS:
                name = guard.linear.weight_key(layer, "down")
                a, b, c = (ckpts[r].tensor(name).to(device, torch.float32) for r in specs)
                x = states[layer][1].float()
                u = F.normalize(x, dim=-1)
                layers[layer] = {r: {"actual_scale": split_energy(x, t), "unit_input": split_energy(u, t)}
                                 for r, t in (("prior", b - a), ("protected", c - a))}
            print(domain, "decomposed", flush=True)
    write_json(guard.REPORT / "held_covariance.json", {"protocol_sha256": sha(guard.LOCK),
               "construction_sha256": sha(guard.BUILD), "script_sha256": sha(Path(__file__)),
               "by_group": result, "scope": "Native shared BF16 inputs and physical BF16 matrix differences. "
                                          "Continuous linear output before cast and post FFN RMSNorm."})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=2)
    opts = p.parse_args()
    with (guard.linear.WORK.parent / f"cuda{opts.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.cuda.set_device(opts.gpu)
        torch.backends.cuda.matmul.allow_tf32 = False
        audit(torch.device(f"cuda:{opts.gpu}"))
