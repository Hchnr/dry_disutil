"""Measure full-vocabulary output drift after code-aware BF16 tie reassignment."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_decode import olmo_layer_rope
from scripts import audit_olmo31_ffn_rounding_interactions as source
from scripts import olmo31_ffn_tie_code_guard as guard
from scripts.ifeval_run import sha, verify, write_json


def capture(spec, pools, device):
    model = source.load(spec, device)
    result = {}
    with olmo_layer_rope(model, enabled=True):
        for key, documents in pools.items():
            x = torch.tensor([doc["ids"] for doc in documents], device=device)
            result[key] = model(x, use_cache=False).logits.cpu()
    return result


@torch.inference_mode()
def audit(device):
    plan = guard.freeze()
    build = guard.READ(guard.BUILD)
    verify(guard.LOCK, build["protocol_sha256"])
    if build["model"] is None:
        return
    old = plan["held"]
    pools = {"new_reference_code": plan["code_hold"], "code_prompt": old["code"],
             "math_prompt": old["math"], "wiki": old["wiki"]}
    identities = {"half": plan["models"]["half"], "prior": plan["original_candidate"], guard.ROLE: build["model"]}
    values = {}
    for label, spec in identities.items():
        values[label] = capture(spec, pools, device)
        print(label, "cold logits captured", flush=True)
    result = {}
    rng = np.random.default_rng(plan["seed"])
    for d, docs in pools.items():
        rows = []
        for i, doc in enumerate(docs):
            logits = {role: v[d][i, :-1].to(device, dtype=torch.float64) for role, v in values.items()}
            gold = torch.tensor(doc["ids"][1:], device=device)
            logp = {role: x.log_softmax(-1) for role, x in logits.items()}
            midpoint = logp["half"]
            rows.append({"id": doc["id"], "positions": len(gold), "roles": {
                role: {"kl": float((midpoint.exp() * (midpoint - lp)).sum(-1).mean()),
                       "mean_nll": float(-lp.gather(-1, gold[:, None]).mean()),
                       "changed_argmax": int((lp.argmax(-1) != midpoint.argmax(-1)).sum())}
                for role, lp in logp.items()}})
        means = {r: float(np.mean([x["roles"][r]["kl"] for x in rows])) for r in identities}
        y, z = (np.array([row["roles"][r]["kl"] for row in rows]) for r in (guard.ROLE, "prior"))
        draw = rng.integers(0, len(rows), (20000, len(rows)))
        difference = 100 * (y[draw].sum(1) / z[draw].sum(1) - 1)
        result[d] = {"rows": rows, "mean_kl_to_midpoint": means,
                     "relative_kl_change_percent": float(100 * (y.sum() / z.sum() - 1)),
                     "relative_95_percent_interval": np.quantile(difference, [.025, .975]).tolist()}
    write_json(guard.REPORT / "held_logits.json",
               {"protocol_sha256": sha(guard.LOCK), "construction_sha256": sha(guard.BUILD),
                "script_sha256": sha(Path(__file__)), "bf16_positions_by_domain": result,
                "scope": "Original midpoint defines the reference posterior. Inputs were not used by the "
                         "guard construction. This does not grade full answers."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    with (guard.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        torch.cuda.set_device(args.gpu)
        torch.backends.cuda.matmul.allow_tf32 = False
        audit(torch.device(f"cuda:{args.gpu}"))
