"""Fit static opener rows while guarding against premature closing fences."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import audit_olmo31_opening_row_reuse as temporal
from scripts import fit_olmo31_output_contract as first
from scripts.ifeval_run import sha, verify, write_json

study = first.study
core = first.CORE
READ, SAVE = study.READ, study.SAVE
REPORT = temporal.REPORT / "phase_guarded_writeback"
WORK = temporal.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
ROLES = ("phase_forward", "phase_reverse")


def freeze():
    base, limits = first.freeze()
    _, time = temporal.freeze()
    paths = (Path(__file__), first.LOCK, temporal.LOCK, study.LOCK, study.ROWS, *(
        temporal.REPORT/f"math_row_after_opening_{view}.json" for view in time["views"]
    ))
    p = {k: limits[k] for k in ("source", "rows", "broad_guards", "math_guards", "squared_dose_limit",
                               "margin", "rounds", "max_guard_changes", "max_broad_relative_rms",
                               "negative_tolerance")}
    p |= {
        "pins": {str(f): sha(f) for f in paths}, "max_source_length": 384, "near_margin": .25,
        "math_guard_steps": 4, "minimum_rescues": 3,
        "scope": "After the temporal diagnostic, use original-row continuations which pass development "
                 "after the same opening. Fit opening and early closure conflicts in one static update. "
                 "Guard later true closing decisions and retain earlier development successes. Require "
                 "actual assertion outcomes before admission. Frozen fresh outputs are not used to build.",
    }
    if LOCK.exists() and READ(LOCK) != p:
        raise ValueError("The completion-phase guard changed after freezing")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, p)
    return base, p


def sources(rows, p):
    developed, baselines, evidence = {}, {}, {}
    for view, cases in rows.items():
        native, path = first.receipt(view, False, p["source"])
        if view.startswith("fenced"):
            other = temporal.REPORT/f"math_row_after_opening_{view}.json"
            rec = READ(other)
            verify(temporal.LOCK, rec["protocol_sha256"])
            verify(rec["raw"], rec["raw_sha256"])
            alternative = {q["id"]: q for q in READ(rec["raw"])}
        else:
            alternative, other = first.receipt(view, True, p["source"])
        evidence |= {str(f): sha(f) for f in (path, other)}
        baselines[view] = native
        kept = []
        for q in cases:
            old, candidate = native[q["id"]], alternative[q["id"]]
            if old["all_three"]:
                selected, rescue = old, False
            elif candidate["all_three"]:
                selected, rescue = candidate, True
            elif old["strict"]:
                selected, rescue = old, False
            else:
                continue
            if len(selected["tokens"]) <= p["max_source_length"]:
                kept.append((q, selected["tokens"], rescue))
        developed[view] = kept
    return developed, baselines, evidence


def capture_code(net, shape, cases, batch, p):
    readout, records = [], []
    mutable = set(p["rows"])
    other_rows = torch.tensor(p["rows"], device=net.device)
    with decoder_layer_rope(), net.lm_head.register_forward_pre_hook(lambda _, args: readout.append(args[0])):
        decoder = FixedShapeDecoder(net, batch=batch, physical_batch=batch, context=shape["context"],
                                    max_prompt=shape["prompt_width"])
        recurrent = readout[-1]
        for first_i in range(0, len(cases), batch):
            pack = cases[first_i:first_i+batch]
            inputs = [q[0]["input_ids"] for q in pack]
            active_steps = max(len(tokens) for _, tokens, _ in pack)
            readout.clear()
            scores = decoder.prefill(inputs, list(range(len(pack))))
            h = first.by_prefill_position(readout, inputs, recurrent.dtype, recurrent.device)
            for step in range(active_steps):
                old = scores[:len(pack)].argmax(-1).tolist()
                possible = scores[:len(pack)].index_select(1, other_rows).amax(1).float().tolist()
                moves, positions = [0]*batch, [0]*batch
                for j, (q, values, rescued) in enumerate(pack):
                    if step >= len(values):
                        continue
                    desired = values[step]
                    changed = old[j] != desired
                    relevant = old[j] in mutable or desired in mutable
                    if changed and (not rescued or not relevant):
                        raise ValueError(f"Unexplained replay difference at {q['id']}:{step}: {old[j]}→{desired}")
                    gap = float(scores[j, desired])-possible[j]
                    if relevant or gap < p["near_margin"]:
                        records.append((h[j].clone(), scores[j].clone(), desired, rescued and changed))
                    moves[j], positions[j] = desired, len(inputs[j])+step
                if step+1 < active_steps:
                    decoder.step(moves, positions)
                    h, scores = recurrent, decoder.decode_logits
    return records


def verify_dev(net, tok, rows, plan, base):
    traces, changes = {}, {}
    with decoder_layer_rope():
        dec = study.native_decoder(net, plan, "development")
        for view, cases in rows.items():
            bag = []
            b = plan["batch"]
            for i in range(0, len(cases), b):
                bag.extend(study.packet(dec, tok, cases[i:i+b], plan, "development"))
            traces[view] = bag
            changes[view] = {
                "new_complete": [q["id"] for q in bag if q["all_three"] and not base[view][q["id"]]["all_three"]],
                "lost_complete": [q["id"] for q in bag if not q["all_three"] and base[view][q["id"]]["all_three"]],
                "lost_execution_eos": [q["id"] for q in bag if not q["strict"] and base[view][q["id"]]["strict"]],
            }
    return changes, traces


@torch.inference_mode()
def construct(plan, p, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    rows = READ(study.ROWS)["development"]
    trials, expected, source_receipts = sources(rows, p)
    counts = {view: sum(rescue for _, _, rescue in items) for view, items in trials.items()}
    report = {"protocol_sha256": sha(LOCK), "source_receipts": source_receipts,
              "source_rescues": counts, "rounds": [], "checkpoints": None}
    if min(sum(n for view, n in counts.items() if view.startswith(kind)) for kind in ("plain", "fenced")) < 1:
        report["decision"] = "insufficient valid causal source continuations in both output contracts"
        write_json(BUILD, report)
        return
    model, tok = study.load(plan, p["source"], device)
    head = model.lm_head.weight
    n = plan["batch"]
    records = [q for items in trials.values() if items
               for q in capture_code(model, plan["shape"]["development"], items, n, p)]
    guards = [(q, None, False) for q in p["math_guards"]]
    width = (max(len(q[0]["input_ids"]) for q in guards)+63)//64*64
    records.extend(first.capture(model, {"prompt_width": width, "context": width+128}, guards,
                                 n, p["math_guard_steps"], set(plan["stops"]), False))
    hidden, logits, tokens, targets = zip(*records, strict=True)
    h, original = torch.stack(hidden), torch.stack(logits).float()
    before = original.argmax(1)
    target_mask = torch.tensor(targets, device=device)
    goal = torch.tensor(tokens, device=device)
    broad = first.opening.guard_text(model, p["broad_guards"])
    denom = F.linear(broad, head).float().norm()
    editable = p["rows"]
    indices = torch.tensor(editable, device=device)
    base = head.index_select(0, indices).clone()
    pairs = first.constraints(original, tokens, targets, editable, p["margin"], original)
    scores, current = original, base
    report["n_positive_decisions"] = sum(targets)
    report["n_guarded_decisions"] = len(targets)-sum(targets)
    for i in range(p["rounds"]):
        change, active = first.fit_update(h, broad, tokens, editable, base, current, scores, pairs)
        current = (base.float()+change).to(base.dtype)
        head.index_copy_(0, indices, current)
        scores = first.linear_b8(h, head)
        top = scores.argmax(1)
        dose = core.prior.dose(base, current)
        drift = float(F.linear(broad.float(), current.float()-base.float()).norm()/denom)
        info = {"round": i+1, "active": active, "squared_dose": dose, "relative_guard_drift": drift,
                "missing_positives": int(((top != goal) & target_mask).sum()),
                "changed_guards": int(((top != before) & ~target_mask).sum())}
        report["rounds"].append(info)
        print(info, flush=True)
        if (info["missing_positives"] == 0 and info["changed_guards"] <= p["max_guard_changes"]
                and dose <= p["squared_dose_limit"] and drift <= p["max_broad_relative_rms"]):
            delta, raw = verify_dev(model, tok, rows, plan, expected)
            save = WORK/f"development_{i+1}.json"
            SAVE(save, raw)
            info |= {"native_source": delta, "native_raw": str(save), "native_sha256": sha(save)}
            print(delta, flush=True)
            good = sum(len(v["new_complete"]) for v in delta.values())
            if (good >= p["minimum_rescues"] and all(not v["lost_complete"] and not v["lost_execution_eos"]
                                                   for v in delta.values())
                    and all(any(v["new_complete"] for k, v in delta.items() if k.startswith(kind))
                            for kind in ("fenced", "plain"))):
                break
        pairs.update(first.constraints(scores, tokens, targets, editable, p["margin"], original))
    else:
        report["decision"] = "failed a registered response-phase or end-to-end development gate"
        write_json(BUILD, report)
        return
    opposite, scale = core.prior.reverse_match(base, current.float()-base.float(), dose, 1.)
    reverse_dose = core.prior.dose(base, opposite)
    if abs(reverse_dose/dose-1.) > p["negative_tolerance"]:
        raise ValueError("Dose mismatch after BF16 rounding")
    writer = core.prior.replay.old.linear.controls.writer
    out = {}
    with ExitStack() as stack, patch.object(writer, "WORK", WORK):
        bank = core.Checkpoint(stack, p["source"])
        for role, value in zip(ROLES, (current, opposite), strict=True):
            head.index_copy_(0, indices, value)
            out[role] = writer.write_model(bank, {first.KEY: head.cpu().contiguous()},
                                           Path(p["source"]["path"]), plan["parameters"], role)
    report |= {"checkpoints": out, "opposite_scale": scale, "opposite_dose": reverse_dose, "decision": "admitted"}
    write_json(BUILD, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", "construct", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    cfg = cli.parse_args()
    plan, rules = freeze()
    if cfg.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{cfg.gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{cfg.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            if cfg.role == "construct":
                construct(plan, rules, device)
            else:
                receipt = READ(BUILD)
                verify(LOCK, receipt["protocol_sha256"])
                study.run(plan, cfg.role, device, ["fresh"], False, extra=receipt["checkpoints"][cfg.role])
