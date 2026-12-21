"""Write two response openers with joint native margin and trajectory guards."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.ffn_margin_floor import margin_floor_update
from drydistill.ffn_pair_guard import projected_grams
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo31_output_contract as study
from scripts import fit_olmo31_opening_readout as opening
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo31_signature_body_readout import linear_b8

REPORT = study.REPORT / "coupled_writeback"
WORK = study.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
READ = study.READ
SAVE = study.SAVE
KEY = "lm_head.weight"
CORE = opening.fit
SOURCE = "math_forward"
ROLES = ("contract_forward", "contract_reverse")


def freeze():
    plan = study.freeze()
    inherited = opening.freeze()
    previous = READ(study.transplant.BUILD)
    orig_protocol = study.LOCK
    files = (Path(__file__), orig_protocol, study.ROWS, opening.LOCK, study.transplant.BUILD)
    data = {
        "pins": {str(f): sha(f) for f in files}, "source": plan["models"][SOURCE],
        "rows": sorted(plan["targets"].values()), "broad_guards": inherited["broad_guards"],
        "math_guards": inherited["math"], "squared_dose_limit": 2*previous["row_energy"]["math_forward"]["squared_energy"],
        "first_program_steps": 6, "math_guard_steps": 4, "rounds": 5, "margin": .125,
        "min_source_rescues": 3, "min_source_for_each_contract": 1, "max_guard_changes": 0,
        "max_broad_relative_rms": .001, "negative_tolerance": .0025,
        "scope": "Only use previously declared development inputs. An opening is a training positive only "
                 "if forcing that single token rescues a program with the right format and native EOS. "
                 "Fit both changed rows jointly, including their competing logits on the same state. "
                 "Protect early decisions of every previously passing source and original arithmetic guard. "
                 "Also guard the first verified continuation positions after a rescued opener. Require "
                 "free execution gains with no lost successful development outputs in either response "
                 "format before exporting; assess the presealed fresh cohort only afterward.",
    }
    if LOCK.exists() and READ(LOCK) != data:
        raise ValueError("Frozen two-row writeback protocol changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, data)
    return plan, data


def receipt(view, forced, source):
    label = SOURCE+"_forced" if forced else SOURCE
    path = study.REPORT/f"{label}_development_{view}.json"
    p = READ(path)
    verify(study.LOCK, p["protocol_sha256"])
    verify(p["raw"], p["raw_sha256"])
    if p["checkpoint"] != source["shards"]:
        raise ValueError("Causal development scores used a different checkpoint")
    return {q["id"]: q for q in READ(p["raw"])}, path


def source_registry(rows, p):
    histories, baseline, evidence = {}, {}, {}
    counts = {kind: 0 for kind in study.TEMPLATES["development"]}
    for view, pack in rows.items():
        plain, one = (receipt(view, forced, p["source"]) for forced in (False, True))
        original, completed = plain[0], one[0]
        evidence |= {str(v[1]): sha(v[1]) for v in (plain, one)}
        if set(original) != set(completed) or set(original) != {q["id"] for q in pack}:
            raise ValueError("Development outcomes and prompts do not pair")
        baseline[view] = {key for key, r in original.items() if r["all_three"]}
        registered = []
        for case in pack:
            ident = case["id"]
            old, forced = original[ident], completed[ident]
            if old["all_three"]:
                registered.append((case, old["tokens"], False))
            elif forced["all_three"] and not old["requested_opening"]:
                registered.append((case, forced["tokens"], True))
                counts[case["format"]] += 1
        histories[view] = registered
    return histories, baseline, evidence, counts


def by_prefill_position(capture, prompts, dtype, device):
    groups = {}
    for j, ids in enumerate(prompts):
        groups.setdefault((len(ids)+63)//64, []).append(j)
    if len(capture) != len(groups):
        raise ValueError("Unexpected native prefill capture inventory")
    state = torch.empty((len(prompts), capture[0].shape[-1]), device=device, dtype=dtype)
    for member_ids, actual in zip(groups.values(), capture, strict=True):
        state[member_ids] = actual[:len(member_ids)]
    return state


def capture(net, shape, cases, batch, max_steps, stops, replay):
    captured = []
    records = []
    with decoder_layer_rope(), net.lm_head.register_forward_pre_hook(lambda _, args: captured.append(args[0])):
        native = FixedShapeDecoder(net, batch=batch, physical_batch=batch, context=shape["context"],
                                   max_prompt=shape["prompt_width"])
        recurrent = captured[-1]
        for first in range(0, len(cases), batch):
            pack = cases[first:first+batch]
            prompts = [r[0]["input_ids"] for r in pack]
            n = len(prompts)
            captured.clear()
            logits = native.prefill(prompts, list(range(n)))
            hidden = by_prefill_position(captured, prompts, recurrent.dtype, recurrent.device)
            # Once an unforced guard has hit EOS, omit its subsequent decisions.
            active = [True]*n
            for step in range(max_steps):
                top = logits[:n].argmax(-1).tolist()
                moves, positions = [0]*batch, [0]*batch
                for j, (item, tokens, rescue) in enumerate(pack):
                    if not active[j] or (replay and step >= len(tokens)):
                        active[j] = False
                        continue
                    token = tokens[step] if replay else top[j]
                    target = rescue and step == 0
                    if not target and top[j] != token:
                        raise ValueError(f"Previously scored original trajectory changed at {item['id']}:{step}")
                    records.append((hidden[j].clone(), logits[j].clone(), token, target))
                    active[j] = token not in stops
                    if active[j]:
                        moves[j] = token
                        positions[j] = len(prompts[j])+step
                if step+1 == max_steps or not any(active):
                    break
                native.step(moves, positions)
                hidden, logits = recurrent, native.decode_logits
    return records


def constraints(scores, tokens, targets, editable, margin, original):
    desired = torch.tensor(tokens, device=scores.device)
    fixed = scores.clone()
    fixed[:, editable] = -float("inf")
    fixed.scatter_(1, desired[:, None], -float("inf"))
    fixed_ids = fixed.argmax(1).tolist()
    pairs = {}
    changed = set(editable)
    for i, desired_token in enumerate(tokens):
        opponents = set(editable)
        if desired_token in changed:
            opponents.add(fixed_ids[i])
        opponents.discard(desired_token)
        for other in sorted(opponents):
            floor = margin if targets[i] else min(margin, float(original[i, desired_token]-original[i, other]))
            pairs[i, other] = floor
    return pairs


def fit_update(h, broad, tokens, editable, base, current, scores, pairs):
    device = h.device
    slot = {token: index for index, token in enumerate(editable)}
    x = torch.stack([h[i] for i, _ in pairs])
    directions = torch.zeros((len(pairs), len(editable)), device=device)
    lower = []
    cumulative = current.float()-base.float()
    for j, ((i, other), floor) in enumerate(pairs.items()):
        target = tokens[i]
        if target in slot:
            directions[j, slot[target]] = 1
        if other in slot:
            directions[j, slot[other]] = -1
        correction = (directions[j] @ cumulative) @ x[j].float()
        lower.append(floor-(scores[i, target]-scores[i, other])+correction)
    xunit, projection, norms = projected_grams(x, broad, 1e-5)
    return margin_floor_update(xunit, projection, norms, directions, torch.stack(lower), 1e-4)


def physical_source(net, tok, rows, plan, baseline):
    success, detail = {}, {}
    with decoder_layer_rope():
        decoder = study.native_decoder(net, plan, "development")
        for view, cases in rows.items():
            packet = []
            b = plan["batch"]
            for start in range(0, len(cases), b):
                packet.extend(study.packet(decoder, tok, cases[start:start+b], plan, "development"))
            detail[view] = packet
            passed = {r["id"] for r in packet if r["all_three"]}
            success[view] = {"gain": sorted(passed-baseline[view]), "loss": sorted(baseline[view]-passed)}
            print(view, len(passed), success[view], flush=True)
    return success, detail


@torch.inference_mode()
def construct(plan, p, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    rows = READ(study.ROWS)["development"]
    histories, baseline, evidence, causal = source_registry(rows, p)
    report = {"protocol_sha256": sha(LOCK), "development_receipts": evidence,
              "eligible_source_rescues": causal, "checkpoints": None, "tries": []}
    if min(causal.values()) < p["min_source_for_each_contract"] or sum(causal.values()) < p["min_source_rescues"]:
        report["decision"] = "insufficient verified first-token responses on development"
        write_json(BUILD, report)
        return
    net, tok = study.load(plan, p["source"], device)
    head = net.lm_head.weight
    stops = set(plan["stops"])
    n = plan["batch"]
    records = [record for items in histories.values() if items
               for record in capture(net, plan["shape"]["development"], items, n, p["first_program_steps"], stops, True)]
    guards = [(q, None, False) for q in p["math_guards"]]
    width = (max(len(x[0]["input_ids"]) for x in guards)+63)//64*64
    records.extend(capture(net, {"prompt_width": width, "context": width+128}, guards,
                           n, p["math_guard_steps"], stops, False))
    hidden, captured, tokens, targets = zip(*records, strict=True)
    h = torch.stack(hidden)
    original = torch.stack(captured).float()
    with torch.inference_mode():
        broad = opening.guard_text(net, p["broad_guards"])
        normalizer = F.linear(broad, head).float().norm()
    editable = p["rows"]
    indices = torch.tensor(editable, device=device)
    base = head.index_select(0, indices).clone()
    orig_pred = original.argmax(1)
    target_mask = torch.tensor(targets, device=device)
    desired = torch.tensor(tokens, device=device)
    report["retained_decisions"] = len(records) - sum(targets)
    report["positive_decisions"] = sum(targets)
    pairs = constraints(original, tokens, targets, editable, p["margin"], original)
    current = base
    scores = original
    for iteration in range(p["rounds"]):
        move, binding = fit_update(h, broad, tokens, editable, base, current, scores, pairs)
        current = (base.float()+move).to(base.dtype)
        head.index_copy_(0, indices, current)
        scores = linear_b8(h, head)
        winners = scores.argmax(1)
        dose = CORE.prior.dose(base, current)
        drift = F.linear(broad.float(), current.float()-base.float()).norm()/normalizer
        both = (winners == desired) & target_mask
        missed = sum(targets)-int(both.sum())
        violations = int(((winners != orig_pred) & ~target_mask).sum())
        info = {"iteration": iteration, "squared_dose": dose, "guard_changes": violations,
                "positive_missed": missed, "broad_rel_rms": float(drift), "binding": binding}
        report["tries"].append(info)
        print(info, flush=True)
        if (violations <= p["max_guard_changes"] and float(drift) <= p["max_broad_relative_rms"]
                and dose <= p["squared_dose_limit"] and missed == 0):
            gained, raw = physical_source(net, tok, rows, plan, baseline)
            info["native"] = gained
            source_raw = WORK/f"source_native_{iteration}.json"
            SAVE(source_raw, raw)
            info["native_raw"] = {"path": str(source_raw), "sha256": sha(source_raw)}
            if not any(v["loss"] for v in gained.values()) and all(
                    any(v["gain"] for k, v in gained.items() if k.removesuffix("_break")==kind)
                    for kind in causal):
                break
        pairs.update(constraints(scores, tokens, targets, editable, p["margin"], original))
    else:
        report["decision"] = "no candidate passed the preregistered native source and guard gates"
        write_json(BUILD, report)
        return
    reverse, factor = CORE.prior.reverse_match(base, current.float()-base.float(), dose, 1.)
    if abs(CORE.prior.dose(base, reverse)/dose-1.) > p["negative_tolerance"]:
        raise ValueError("BF16 opposite control missed the squared dose")
    writer = CORE.prior.replay.old.linear.controls.writer
    output = {}
    with ExitStack() as stack, patch.object(writer, "WORK", WORK):
        bank = CORE.Checkpoint(stack, p["source"])
        for role, value in zip(ROLES, (current, reverse), strict=True):
            head.index_copy_(0, indices, value)
            output[role] = writer.write_model(bank, {KEY: head.cpu().contiguous()},
                                             Path(p["source"]["path"]), plan["parameters"], role)
    report |= {"checkpoints": output, "decision": "admitted", "opposite_scale": factor,
               "opposite_dose": CORE.prior.dose(base, reverse)}
    write_json(BUILD, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", "construct", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--cohorts", nargs="+", choices=("development", "fresh"), default=["fresh"])
    opts = cli.parse_args()
    study_plan, locked = freeze()
    if opts.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        graph_lease = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{opts.gpu}.lease"
        with graph_lease.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            d = torch.device(f"cuda:{opts.gpu}")
            torch.cuda.set_device(d)
            torch.backends.cuda.matmul.allow_tf32 = False
            if opts.role == "construct":
                construct(study_plan, locked, d)
            else:
                built = READ(BUILD)
                verify(LOCK, built["protocol_sha256"])
                study.run(study_plan, opts.role, d, opts.cohorts, False, extra=built["checkpoints"][opts.role])
