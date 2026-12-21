"""Replay complete development programs with weight-dose-matched controls."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.rms_pair_rows import shared_rows
from scripts import eval_olmo31_closed_loop_held as held
from scripts import olmo31_fit_code_prefix_closed_loop as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "source_execution"
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "result.json"
READ = fit.old.READ


def freeze():
    plan = fit.freeze()
    build = READ(fit.BUILD)
    verify(fit.LOCK, build["protocol_sha256"])
    if not build["checkpoints"]:
        raise ValueError("No checkpoint passed the frozen construction gates")
    paths = (Path(__file__), Path(held.__file__), fit.LOCK, fit.BUILD)
    p = {"pins": {str(path): sha(path) for path in paths},
         "target_squared_dose": build["checkpoints"]["writeback"]["dose_square"],
         "scope": "Recompute the pre-feedback direction. Match the final writeback's realized BF16 "
                  "displacement, then evaluate unforced development programs with original decoding "
                  "budgets and execution judge. No choice uses held generation or reference outcomes."}
    if LOCK.exists() and READ(LOCK) != p:
        raise ValueError("Source execution control changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json(LOCK, p)
    return plan, build, p


def generate(net, tok, cases, stops):
    scores = {}
    for (width, context, _), rows in fit.by_shape(cases):
        cap, = set(q["cap"] for q in rows)
        layout = {"prompt_width": width, "cap": cap, "context": context}
        plan = {"shape": {"code_completion": layout}, "batch": 8, "stops": stops}
        native = held.packet(net, tok, [q["case"] for q in rows], plan, "code_completion")
        source = {q["case"]["id"]: q for q in rows}
        for row in native:
            q = source[row["id"]]
            window = len(q["prefix"])
            scores[row["id"]] = {
                "prefix": row["tokens"][:window] == q["prefix"], "correct": row["correct"],
                "finish": row["finish"], "output_tokens": len(row["tokens"]),
            }
    return scores


@torch.inference_mode()
def run(plan, build, protocol, device):
    if RESULT.exists():
        verify(LOCK, READ(RESULT)["protocol_sha256"])
        return
    source = plan["source"]
    root = Path(source["path"])
    for name, digest in source["shards"].items():
        verify(root / name, digest)
    model = held.official.BASE.common.load_model(root, device)
    if sum(t.numel() for t in model.parameters()) != plan["parameters"]:
        raise ValueError("Source control changed the physical parameter budget")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    cases = READ(fit.CASES)
    block = model.model.layers[-1]
    base = block.mlp.down_proj.weight.detach().clone()
    broad = fit.prior.old_guard.linear.activations(model, plan["broad_guards"])[31][1].flatten(0, 1)
    protected_plan = fit.full.freeze()
    guarded = fit.full.capture(model, protected_plan, fit.full.panels(protected_plan))["fit"]
    states = fit.collect(model, cases)
    rows, active = fit.constraints(states, guarded, fit.early_challengers(model, guarded), plan["action_margin"])
    actions = [q for q in states if q["in_window"]]
    readout = model.lm_head.weight
    axes = shared_rows(torch.stack([q["raw"] for q in actions]), block.post_feedforward_layernorm.weight,
                       model.model.norm.weight, torch.stack(
                           [readout[q["token"]].float() - readout[q["rival"]].float() for q in actions]),
                       plan["axes"])
    edit, _ = fit.solve(model, base, base, axes, broad, rows, active)
    wanted = protocol["target_squared_dose"]
    initial = base.clone()
    initial[axes], scale = fit.prior.reverse_match(base[axes], -edit, wanted, 1.)
    if abs(fit.prior.dose(base, initial) / wanted - 1.) > .0025:
        raise ValueError("Pre-feedback arm missed the physical matching tolerance")
    original = F.linear(broad, base).float()
    measurements = {}
    with ExitStack() as stack:
        bank = {r: fit.Checkpoint(stack, rec["model"]) for r, rec in build["checkpoints"].items()}
        weights = {"anchor": base, "matched_pre_feedback": initial} | {
            r: cp.tensor(fit.prior.KEY).to(device) for r, cp in bank.items()
        }
        for role, weight in weights.items():
            rec = fit.score_weight(model, block.mlp.down_proj, base, weight, broad, original,
                                   guarded, cases, base.double().norm().item())
            scores = generate(model, tok, cases, plan["stops"])
            if sum(q["prefix"] for q in scores.values()) != rec["full_prefixes"]:
                raise ValueError("Complete unforced generation disagrees with the prefix replay")
            measurements[role] = rec | {"programs": scores, "correct": sum(q["correct"] for q in scores.values()),
                                       "squared_dose": fit.prior.dose(base, weight)}
            print(role, rec["full_prefixes"], measurements[role]["correct"], flush=True)
    write_json(RESULT, {"protocol_sha256": sha(LOCK), "scale": scale, "roles": measurements})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    p, artifact, locked = freeze()
    with (fit.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(p, artifact, locked, device)
