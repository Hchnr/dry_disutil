"""Fold the verified formatting decision into one BF16 LM-head row."""

import argparse
import fcntl
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.ffn_margin_floor import margin_floor_update
from drydistill.ffn_pair_guard import projected_grams
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import audit_olmo31_format_opening_dose as dose
from scripts import olmo31_fit_code_prefix_closed_loop as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = dose.REPORT / "readout_writeback"
WORK = dose.WORK / "readout_writeback"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
KEY = "lm_head.weight"
READ = fit.old.READ


def freeze():
    p, opening, _ = dose.freeze()
    native = dose.REPORT / "style_1.json"
    evidence = READ(native)
    verify(dose.LOCK, evidence["protocol_sha256"])
    verify(Path(evidence["raw"]), evidence["raw_sha256"])
    if sum(q["correct"] for q in evidence["scores"].values()) < opening["admission"]:
        raise ValueError("One formatting token did not meet source admission")
    previous = fit.full.freeze()
    parent = fit.full.OLD
    archived = READ(parent.CASES)
    guards = previous["guard_sets"]["fit"]["math"]
    math = [q | {"id": f"{group}/{q['id']}"} for group, rows in archived.items() if group.startswith("math")
            for q in rows if q["id"] in guards]
    if len(math) != 2 * len(guards):
        raise ValueError("Early math protection must carry both original variants")
    plan = {"pins": {str(q): sha(q) for q in (Path(__file__), dose.LOCK, fit.LOCK, fit.full.LOCK, native, parent.CASES)},
            "target": opening["opening"][0], "model": p["roles"]["code31"], "math": math,
            "broad_guards": fit.freeze()["broad_guards"], "parameters": p["parameters"],
            "stops": p["stops"], "limits": p["limits"], "margin": .125, "scales": [.875, 1., 1.125],
            "admission_full_first": 7, "admission_programs": 3, "maximum_signature_breaks": 0,
            "maximum_math_breaks": 1, "scope": "Update exactly one output row from Code3.1. "
                     "Fit the complete-program first delimiter jointly with upper/lower logit margins "
                     "on original signature and math early histories; use existing unlabeled text as "
                     "a projection guard. Require unchanged opening of all fitted signatures and "
                     "verify actual unforced source programs before exporting a candidate."}
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("Writeback inputs changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return plan


def metrics(net, prompts, slots, steps, stops):
    by_length = defaultdict(list)
    for row in prompts:
        by_length[(len(row["input_ids"])+63)//64].append(row)
    wide = max(512, max(by_length) * 64)
    cache = (wide+max(steps, 8)+127)//128*128
    stored, live = [], {}
    with decoder_layer_rope(), net.lm_head.register_forward_pre_hook(fit.ray.capture_arguments(live, "hidden")):
        decoder = FixedShapeDecoder(net, batch=8, physical_batch=8, context=cache, max_prompt=wide)
        recurrent = live["hidden"]
        for pack in by_length.values():
            for begin in range(0, len(pack), 8):
                rows = pack[begin:begin+8]
                inputs = [r["input_ids"] for r in rows]
                pad = [0]*(8-len(rows))
                logits = decoder.prefill(inputs, list(range(len(rows))))
                state = live["hidden"]
                running = [True] * len(rows)
                for step in range(steps):
                    winners = logits.argmax(-1).tolist()
                    for j, row in enumerate(rows):
                        if not running[j]:
                            continue
                        logits_j = logits[j].float()
                        winner = winners[j]
                        rivals = logits_j.topk(2).indices.tolist()
                        other = rivals[0] if rivals[0] != slots else rivals[1]
                        stored.append({"id": row["id"], "step": step, "winner": winner,
                                       "hidden": state[j].clone(),
                                       "margin": float(logits_j[slots]-logits_j[other])})
                        running[j] = winner not in stops
                    if step+1 < steps and any(running):
                        moves = [winners[j] if yes else 0 for j, yes in enumerate(running)]
                        positions = [len(ids)+step if yes else 0 for ids, yes in zip(inputs, running, strict=True)]
                        decoder.step(moves + pad, positions + pad)
                        state, logits = recurrent, decoder.decode_logits
    return stored


def guard_text(net, documents):
    live = {}
    sequences = torch.tensor([q["ids"] for q in documents], device=next(net.parameters()).device)
    with net.model.norm.register_forward_hook(fit.ray.capture_output(live)):
        net.model(input_ids=sequences, use_cache=False)
    return live["raw"].flatten(0, 1)


def replay_source(net, tok, rows, p):
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row["source"]].append(row)
    cap = p["limits"]["code_closed"]
    width = max(512, ((max(len(q["case"]["input_ids"]) for q in rows)+63)//64)*64)
    shape = p | {"batch": 8, "shape": {"code_closed": {
        "cap": cap, "context": (width+cap+127)//128*128, "prompt_width": width}}}
    packet = dose.base.held.packet
    return [r for group in cohorts.values()
            for r in packet(net, tok, [q["case"] for q in group], shape, "code_closed")]


def constraints(targets, checks, broad, token, margin):
    x = torch.stack([r["hidden"] for r in targets + checks])
    sign, bounds = [1.] * len(targets), [margin-r["margin"] for r in targets]
    for r in checks:
        direction = 1. if r["winner"] == token else -1.
        gap = direction * r["margin"]
        sign.append(direction)
        bounds.append(min(margin, gap)-gap)
    x, projected, norms = projected_grams(x, broad, 1e-5)
    sign = torch.tensor(sign, device=x.device)[:, None]
    lower = torch.tensor(bounds, device=x.device)
    return margin_floor_update(x, projected, norms, sign, lower, 1e-4)


def changes(a, b):
    left = {(r["id"], r["step"]): r["winner"] for r in a}
    right = {(r["id"], r["step"]): r["winner"] for r in b}
    return sum(left.get(k) != right.get(k) for k in left.keys() | right.keys())


@torch.inference_mode()
def construct(p, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    spec = p["model"]
    root = Path(spec["path"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    targets = READ(dose.base.ROWS)
    prompts = [q["case"] for q in targets]
    signatures = [q["signature"] for q in targets]
    math = p["math"]
    token = p["target"]
    stops = set(p["stops"])
    writer = fit.prior.replay.old.linear.controls.writer
    with ExitStack() as stack:
        bank = fit.Checkpoint(stack, spec)
        net = dose.base.held.official.BASE.common.load_model(root, device)
        head = net.lm_head.weight
        base = bank.tensor(KEY)[token].to(device)
        broad = guard_text(net, p["broad_guards"])
        source = metrics(net, prompts, token, 1, stops)
        signature_before = metrics(net, signatures, token, 4, stops)
        math_before = metrics(net, math, token, 4, stops)
        delta, binding = constraints(source, signature_before+math_before, broad, token, p["margin"])
        tries, selected = [], None
        for scale in p["scales"]:
            value = (base.float()+scale*delta.flatten()).to(base.dtype)
            head[token].copy_(value)
            first = sum(r["winner"] == token for r in metrics(net, prompts, token, 1, stops))
            signature_breaks = changes(signature_before, metrics(net, signatures, token, 4, stops))
            math_breaks = changes(math_before, metrics(net, math, token, 4, stops))
            rec = {"scale": scale, "first": first, "signature_breaks": signature_breaks,
                   "math_breaks": math_breaks, "squared_dose": fit.prior.dose(base, value)}
            if (first >= p["admission_full_first"] and signature_breaks <= p["maximum_signature_breaks"]
                    and math_breaks <= p["maximum_math_breaks"]):
                scores = replay_source(net, tok, targets, p)
                rec["programs"] = {q["id"]: q["correct"] for q in scores}
                rec["strict"] = sum(q["strict"] for q in scores)
            tries.append(rec)
            print(rec, flush=True)
            if sum(rec.get("programs", {}).values()) >= p["admission_programs"]:
                selected = (rec, value)
                break
        output = None
        if selected is not None:
            rec, value = selected
            reverse, _ = fit.prior.reverse_match(base, value.float()-base.float(), rec["squared_dose"], 1.)
            if abs(fit.prior.dose(base, reverse)/rec["squared_dose"]-1) > .0025:
                raise ValueError("BF16 reverse row missed the dose match")
            output = {}
            with patch.object(writer, "WORK", WORK):
                for role, row in (("writeback", value), ("reverse", reverse)):
                    head[token].copy_(row)
                    output[role] = writer.write_model(
                        bank, {KEY: head.cpu().contiguous()}, root, role, p["parameters"]
                    )
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "tries": tries, "binding": binding,
                       "target_cases": len(source), "signature_guards": len(signature_before),
                       "math_guards": len(math_before), "models": output})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "construct"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.action == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (fit.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cuda = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(cuda)
            torch.backends.cuda.matmul.allow_tf32 = False
            construct(plan, cuda)
