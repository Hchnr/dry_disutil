"""Compile code framing decisions into a fixed, standard OLMo output head."""

import argparse
import fcntl
import hashlib
from pathlib import Path
import re
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo3_think_code_entry as entry
from scripts import eval_olmo3_think_closed_code_prompt as closed
from scripts import eval_olmo3_think_complementarity as panel
from scripts import eval_olmo3_think_panel_students as reference
from scripts import olmo31_action_margin_writeback as margin

io, trial, native = reference.io, reference.trial, reference.native
REPORT = panel.REPORT / "compiled_code_framing" / "reproduction"
WORK = panel.WORK / "compiled_code_framing_reproduction"
LOCK = REPORT / "protocol.json"
HEAD = "lm_head.weight"
CLOSURE = re.compile(r"(?m)^```[ \t]*(?:\n|\Z)")


def rank(item):
    return hashlib.sha256(f"20261220/framing-compile/{item['id']}".encode()).hexdigest()


def first_closed_prefix(tok, tokens):
    for n in range(6, min(256, len(tokens)) + 1):
        if CLOSURE.search(tok.decode(tokens[:n], skip_special_tokens=False)):
            return n
    return None


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    primary = panel.freeze()
    secondary = closed.freeze(primary)
    actor = reference.freeze()["roles"]["anchor"]
    diag = entry.freeze()
    scores = trial.read(entry.REPORT / "scores.json")["arms"]
    framed = entry.WORK / "marker_and_fence.json"
    math_raw = reference.WORK / "anchor_math.json"
    io.verify(framed, scores["marker_and_fence"]["raw_sha256"])
    registered_math = trial.read(reference.REPORT / "anchor.json")["domains"]["math"]
    io.verify(math_raw, registered_math["raw_sha256"])
    mathematics = {r["id"]: r for r in trial.read(math_raw)["rows"]}
    code = {r["id"]: r for r in trial.read(framed)["rows"]}
    tok = Tokenizer.from_file(str(Path(actor["path"]) / "tokenizer.json"))
    program_ids = [r["id"] for r in sorted(secondary["rows"], key=rank)[:8]]
    code_items = []
    for q in secondary["rows"]:
        if q["id"] not in program_ids:
            continue
        tokens = code[q["id"]]["tokens"]
        first = first_closed_prefix(tok, tokens)
        if first is None:
            raise ValueError("A preselected code calibration example is missing its first closing fence")
        labels = diag["tokens"]["marker_and_fence"][q["id"]]
        if tokens[:len(labels)] != labels:
            raise ValueError("Archived anchor prefix and fixed framing disagree")
        code_items.append({"id": q["id"], "input_ids": q["input_ids"], "tokens": tokens[:first], "frame": labels})
    math_selected = sorted((q for q in primary["rows"]["math"] if mathematics[q["id"]]["strict"]), key=rank)[:4]
    math_items = [{"id": q["id"], "input_ids": q["input_ids"], "tokens": mathematics[q["id"]]["tokens"]} for q in math_selected]
    terms = [x for r in code_items for x in r["frame"]]
    source_files = (Path(__file__), Path(margin.__file__), panel.LOCK, closed.LOCK, entry.LOCK, framed, math_raw,
                    entry.REPORT / "scores.json", reference.REPORT / "anchor.json", reference.LOCK)
    plan = {"pins": {str(f): io.sha(f) for f in source_files}, "actor": actor, "parameters": primary["params"], "code_fit": code_items, "math_guard": math_items,
            "head_ids": sorted(set(terms) | {primary["stops"][0]}), "eos": primary["stops"][0],
            "rule": "For eight hashed exposed code requests, learn the five formatting actions from native "
            "same-prefix head states, and prefer terminal EOS after the first complete fenced block (no correctness "
            "label needed). Guard actual body choices and four previous successful math trajectories. Minimize "
            "motion of only the existing framing and EOS rows; use BF16 straight rounding with bounded correction "
            "passes. Compare on all exposed tasks and the portion not used in fitting. No reserved panel read."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def replay(model, items, edit_ids):
    cap = max(len(r["input_ids"]) + len(r["tokens"]) for r in items)
    context = ((cap + 127) // 128) * 128
    records = {}
    with decoder_layer_rope():
        decoder = margin.ReadoutRecorder(model, context, edit_ids)
        try:
            for start in range(0, len(items), native.BATCH):
                block = items[start:start + native.BATCH]
                decoder.prefill([q["input_ids"] for q in block], list(range(len(block))))
                for t in range(max(len(q["tokens"]) for q in block)):
                    words, positions = [0] * native.BATCH, [0] * native.BATCH
                    for slot, r in enumerate(block):
                        if t < len(r["tokens"]):
                            words[slot] = r["tokens"][t]
                            positions[slot] = len(r["input_ids"]) + t
                    decoder.step(words, positions)
                for slot, r in enumerate(block):
                    first = len(r["input_ids"]) - 1
                    records[r["id"]] = decoder.trail(slot, slice(first, first + len(r["tokens"]) + 1))
        finally:
            decoder.hook.remove()
    return records


def join(parts):
    return tuple(torch.cat(fields) for fields in zip(*parts, strict=True))


def frames_at(record, indices):
    return tuple(x[indices] for x in record)


def sensitive_guards(records, edit_ids):
    features, logits, winners, unchanged = records
    tokens = torch.cat([edit_ids.expand(len(features), -1), unchanged[:, None]], dim=1)
    owned = tokens.eq(winners[:, None])
    if not (owned.sum(-1) == 1).all():
        raise ValueError("Cannot identify complete guard winner")
    top = logits.gather(1, owned.long().argmax(1)[:, None])
    gap = (top - logits).float().masked_fill(owned, torch.inf)
    indices = gap.topk(min(len(gap), 64), largest=False, dim=0).indices.flatten()
    ordinary = torch.linspace(0, len(gap) - 1, min(256, len(gap)), device=features.device).long()
    edited_winners = torch.where(torch.isin(winners, edit_ids))[0]
    indices = torch.cat((indices, ordinary, edited_winners)).unique(sorted=True)
    return frames_at(records, indices)


@torch.inference_mode()
def build(plan, device):
    model, tok = native.load_model(plan["actor"], device)
    code = replay(model, plan["code_fit"], plan["head_ids"])
    math = replay(model, plan["math_guard"], plan["head_ids"])
    pos, labels, guards = [], [], []
    for q in plan["code_fit"]:
        record = code[q["id"]]
        size = len(q["tokens"])
        pref = len(q["frame"])
        idx = torch.tensor([*range(pref), size], device=device)
        pos.append(frames_at(record, idx))
        labels.extend([*q["frame"], plan["eos"]])
        guards.append(frames_at(record, slice(pref, size)))
    math_mismatch = 0
    for q in plan["math_guard"]:
        rec = math[q["id"]]
        gold = torch.tensor(q["tokens"], device=device)
        math_mismatch += int(rec[2][:-1].ne(gold).sum())
        guards.append(rec)
    head = model.get_parameter(HEAD).detach()
    edit = torch.tensor(plan["head_ids"], device=device)
    raw_guards = join(guards)
    useful_guards = sensitive_guards(raw_guards, edit)
    reference = join(pos)
    guard_matrix, guard_limits = margin.inequalities(useful_guards, len(edit), {"positive": None, "edit_ids": edit}, 0.125)
    positive_matrix, positive_limits = margin.inequalities(reference, len(edit),
                             {"positive": torch.tensor(labels, device=device), "edit_ids": edit}, 0.125)
    matrix, limits = torch.cat((guard_matrix, positive_matrix)), torch.cat((guard_limits, positive_limits))
    original = head.index_select(0, edit)
    reshaped, rounded = margin.fold(original, matrix, limits)
    final = (head.clone()).index_copy_(0, edit, reshaped).cpu()
    row_motion = (reshaped.float() - original.float()).norm(dim=-1) / original.float().norm(dim=-1)
    details = {"protocol_sha256": io.sha(LOCK), "rows": edit.tolist(), "math_examples": len(math), "code_examples": len(code),
               "inputs_seen": sum(len(q["input_ids"]) + len(q["tokens"]) for q in plan["code_fit"] + plan["math_guard"]),
               "all_candidate_guard_positions": len(raw_guards[0]), "selected_guard_positions": len(useful_guards[0]),
               "positive_frames": len(labels), "original_math_winner_mismatches": math_mismatch,
               "row_relative_motion": row_motion.tolist(), "solver": rounded}
    io.write_json(REPORT / "fit.json", details)
    print("compiled head BF16 fit", details, flush=True)
    with patch.multiple(trial, WORK=WORK, REPORT=REPORT, LOCK=LOCK):
        trial.physical_copy("compiled_framing", plan["actor"], {HEAD: final}, details)


if __name__ == "__main__":
    from scripts import olmo3_think_row_transport as evaluator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    plan = freeze()
    print("frozen compiled code framing", io.sha(LOCK), flush=True)
    if not args.freeze_only:
        with (panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            build(plan, device)
            torch.cuda.empty_cache()
            with patch.multiple(evaluator, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
                evaluator.evaluate(plan, "compiled_framing", device)
