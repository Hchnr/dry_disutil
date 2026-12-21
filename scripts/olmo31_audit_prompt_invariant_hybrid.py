"""Pair gate and readout weights to isolate variant gains."""

import argparse
import fcntl
from pathlib import Path

from safetensors import safe_open
import torch

from scripts import olmo31_prompt_invariant_channel_map as exp

io, trial, reach, fold = exp.io, exp.trial, exp.reach, exp.fold
REPORT, WORK = exp.REPORT, exp.WORK
LOCK = REPORT / "hybrid_protocol.json"


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    paths = [WORK / f"{n}_raw.json" for n in ("relocated", "prompt_invariant")]
    a, b = [trial.read(p)["rows"] for p in paths]
    cases = []
    for key, first in a.items():
        second = b[key]
        if first["primary"] or not second["primary"]:
            continue
        offset = next(i for i, (x, y) in enumerate(zip(first["tokens"], second["tokens"])) if x != y)
        cases.append({"id": key, "index": offset, "domain": second["domain"], "old": first["tokens"][offset],
                      "new": second["tokens"][offset]})
    pins = (Path(__file__), exp.LOCK, REPORT / "prompt_invariant.json", *paths)
    plan = {"pins": {str(p): io.sha(p) for p in pins}, "cases": cases,
            "criterion": "On all strict improvements over original relocation, cross the two native gate and "
            "down projection states. Preserve the same up and other weights. Require the exact natural endpoint "
            "paths and observe native first divergence, with no forced action in any hybrid."}
    io.write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan, device):
    p = exp.freeze()
    old = p["retained_checkpoints"]["relocated"]
    new = trial.read(REPORT / "prompt_invariant.json")["model"]
    model, tok = exp.native.load_model(old, device)
    slots = torch.tensor(p["slots"], device=device)
    gate, up, down = [model.get_parameter(k) for k in fold.MATRICES]
    old_gate, old_down = gate.index_select(0, slots), down.index_select(1, slots)
    shard = Path(new["path"]) / "model.safetensors"
    io.verify(shard, new["shards"][shard.name])
    with safe_open(shard, framework="pt", device="cpu") as f:
        k, u, v = fold.MATRICES
        new_gate = f.get_tensor(k).index_select(0, slots.cpu()).to(device)
        new_down = f.get_tensor(v).index_select(1, slots.cpu()).to(device)
        if not torch.equal(up.cpu(), f.get_tensor(u)):
            raise ValueError("The two supposed controls differ on their up matrix")
    outputs = {}
    arms = (("relocated", old_gate, old_down), ("gate_only", new_gate, old_down),
            ("down_only", old_gate, new_down), ("prompt_invariant", new_gate, new_down))
    for arm, g, d in arms:
        gate.index_copy_(0, slots, g)
        down.index_copy_(1, slots, d)
        result = {}
        for domain, rows in p["evaluation_variants"].items():
            cases = {r["id"]: r for r in plan["cases"] if r["domain"] == domain}
            if not cases:
                continue
            by_key = {r["id"]: r for r in rows}
            watch = {k: {r["index"]: r["new"]} for k, r in cases.items()}
            observed, profiles = reach.trace(model, tok, p, domain, rows, watches=watch)
            if arm in ("relocated", "prompt_invariant"):
                before = trial.read(WORK / f"{arm}_raw.json")["rows"]
                if any(not reach.equal_path(row, before[key]) for key, row in observed.items()):
                    raise ValueError(f"Full native endpoint not replicated for {arm}")
            for key, case in cases.items():
                raw = observed[key]
                grade = exp.family.evaluate_text(domain, by_key[key], raw["text"], raw["finish"])
                actual = profiles[key][case["index"]]
                scores = dict(zip(actual["ids"], actual["scores"], strict=True))
                result[key] = {"winner": actual["ids"][0], "new_score": actual["proposal_score"],
                               "old_score": scores.get(case["old"]), "finish": raw["finish"],
                               "tokens": len(raw["tokens"]), **grade}
        outputs[arm] = result
        io.write_json(REPORT / "hybrid_fork.json", {"protocol_sha256": io.sha(LOCK), "arms": outputs})
        print(arm, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        run(plan, device)
