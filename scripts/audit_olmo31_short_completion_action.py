"""Measure a single native continuation action after a verified author-training calculation."""

import argparse
import fcntl
import re
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from drydistill.generation import score as archived_score
from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_late_failure_and_fit_pool as prior
from scripts import eval_olmo31_answer_boundary as archive
from scripts import eval_olmo31_teacher_skew_independent as skew
from scripts.ifeval_run import sha, verify, write_json

OUT = prior.ROOT / "short_completion_action"
LOCK = OUT / "protocol.json"
CAP, TOP, GAP, RANK_DISTANCE, MATCHED_GAP, MIN_RESCUES = 512, 12, 2.0, 3, .75, 3
START = frozenset(("so", "thus", "therefore", "hence", "answer", "final"))
CHECK = frozenset(("but", "wait", "let", "maybe", "now", "alternatively", "because", "first", "then", "after", "we", "i", "hmm"))
READ = archive.read

# First authored calculation clauses of interest, read from the archived fitting
# arm alone. Markers include the end of the clause so a continuation token need
# not complete the number itself. No held-out trajectories pick these cases.
MARKERS = {
    3437: ("75 minus 40 is $35.", "100 − 25 − 40 = 35"),
    132: ("100 + 10 = 110.", "5 × 4 × 5.50 = 110"),
    3464: ("600 times 2 is 1200 meters.", "10 × 60 × 2 = 1,200"),
    7046: ("Half of 48 is 24.", "(65 − 14 − 3) ÷ 2 = 24"),
    3086: ("25,000 + 3,000 = 28,000.", "50 × 8 × 14 × 5 = 28,000"),
    4367: ("48 minus 11 is 37.", "48 − (8 + 2 − 5 + 6) = 37"),
    1821: ("24 minus 18 would be 6.", "24 − (24/3 + 10) = 6"),
    7041: ("60 + 5 = 65.", "10 × (5 + 8)/2 = 65"),
    3694: ("(2/3)*30 = 20.", "(60/2) × (1 − 1/3) = 20"),
    5410: ("first trail is faster by 1 hour.", "12/3 + 1 − 20/5 = 1"),
    754: ("35.00 + 7.00 equals 42.00.", "(7.50 + 10 + 8.50 + 9) × 1.2 = 42"),
    4853: ("4 * 540 = 2160.", "4 × (2 × 240 + 60) = 2,160"),
    5676: ("270 + 105 is 375.", "15 × (3 + 5 + 10 + 7) = 375"),
    7075: ("3000 + 20 = 3020 grams.", "12 × 250 + 20 = 3,020"),
    6205: ("40 + 30 = 70", "100 × 0.4 + 60 × 0.5 = 70"),
}


def seal(path, obj):
    if path.exists() and READ(path) != obj:
        raise ValueError(f"Sealed result changed: {path}")
    if not path.exists():
        write_json(path, obj)


def exclude(queued):
    gsm_author = (prior.blind.LOCK, skew.MATH_DIR / "protocol.json")
    non_train = (Path("data/diagnostics/gsm8k.jsonl"), Path("data/diagnostics/math500_prm800k_7ecc794.jsonl"),
                 Path("data/diagnostics/humaneval.jsonl"))
    words = prior.blind.rate.diag.words
    reserved = [r for p in gsm_author for r in READ(p)["cases"]]
    ids = {c["author_row_index"] for c in reserved}
    official = [r.get("question", r.get("problem")) for p in non_train for r in archive.archived.lines(p)]
    blocked = {words(x) for x in official + [c["question"] for c in reserved]}
    templates = {prior.blind.template(x) for x in blocked}
    for c in queued:
        w = words(c["question"])
        if int(c["id"].rsplit("-", 1)[1]) in ids or w in blocked or prior.blind.template(w) in templates:
            raise ValueError(f"Fitting-only source overlaps an external or blind heldout: {c['id']}")
    return (*gsm_author, *non_train)


def freeze():
    if LOCK.exists():
        p = READ(LOCK)
        for file, digest in p["sources"].items():
            verify(Path(file), digest)
        return p
    if any((OUT / n).exists() for n in ("native.json", "interventions.json", "states.safetensors")):
        raise ValueError("Unexpected result before locking thresholds and calibration points")
    p = archive.freeze()
    fixed = archive.records(p, "fusion", "fit")
    tok = prior.tokenizer(p["tokenizers"]["fusion"])
    queue = p["splits"]["fit"]
    exclusion_paths = exclude(queue)
    rows = {r["id"]: r for r in fixed}
    witnesses, excluded = [], []
    for item in queue:
        name = item["id"]
        aid = int(name.rsplit("-", 1)[1])
        if aid not in MARKERS:
            continue
        marker, math = MARKERS[aid]
        row = rows[name]
        where = prior.first_witness(tok, row["tokens"], marker)
        n = where["tokens_through_witness"]
        # Test a meaningful composition window and require the original history
        # to still have a next token at the selected breakpoint.
        if n >= len(row["tokens"]) or n > CAP - 24:
            excluded.append({"id": name, "prefix_tokens": n, "reason": "fewer than 24 available continuation tokens"})
            continue
        value = archive.rational.final_rational(row["text"])
        strict = value == archive.rational.rational(item["answer"]) and row["finish"] == "eos"
        if row["strict"] != strict or item["cap"] != CAP:
            raise ValueError(f"Archived author rational and strict physical endpoint disagree: {name}")
        group = "early_true_eos" if strict and len(row["tokens"]) <= 320 else "late_true_eos" if strict else "cap_correct_body"
        witnesses.append({"id": name, "group": group, "gold": item["answer"], "check": math,
                          "prefix_ids": row["tokens"][:n], "position": n, "marker": marker,
                          "original_next": row["tokens"][n]})
    files = (Path(__file__), archive.LOCK, archive.run_path("fusion", "fit"), Path(archive.__file__), Path(native.__file__),
             Path(prior.__file__), Path("src/drydistill/olmo_decode.py"), *exclusion_paths)
    protocol = {"sources": {str(f): sha(f) for f in files}, "old_role": p["models"]["fusion"], "fit_size": len(queue),
                "cap": CAP, "batch": p["batch"], "context": p["context"], "stops": p["stops"], "targets": witnesses,
                "excluded": excluded, "short_terminal_tokens": sorted(START), "nonterminal_tokens": sorted(CHECK),
                "max_rank": TOP, "max_gap_from_natural": GAP, "max_rank_difference": RANK_DISTANCE,
                "max_logit_difference_between_edits": MATCHED_GAP, "minimum_strict_rescues": MIN_RESCUES,
                "method": "Fitting-only archived GSM author tasks, preserving the entire original 48-job native BF16 schedule. "
                          "One prelocked point per marked case, after a complete checkable correct calculation and before EOS. "
                          "Require unmodified emitted IDs and finish to exactly reproduce the original before selecting a pair. "
                          "Within the first 12 native BF16 alternatives and 2 logits of greedy top, choose the highest ranked "
                          "alphabetic terminal starter that has a nonterminal counterpart no more than 3 ranks and .75 logits away. "
                          "Neither may be greedy top, EOS, a reserved symbol, a digit or an answer value. Prefer minimum rank "
                          "then logit gap then lower token ID for the comparator. Both counterfactual arms intervene exactly once "
                          "at the locked prefix; require the previously recorded greedy and both competing logits to be identical "
                          "before intervention and then permit native cached free continuation. Correct exact rational and original "
                          "number score plus actual EOS within the original 512 cap define success. Only archived/natural cap cases "
                          "where the terminal starter strictly passes and both untreated and nonterminal fail are true rescues. "
                          "Do not fit or write any weights with fewer than three true rescues."}
    if len(witnesses) + len(excluded) != len(MARKERS):
        raise ValueError("Some predeclared author fitting IDs disappeared")
    OUT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, protocol)
    print("short completion fit lock", Counter(q["group"] for q in witnesses), excluded, sha(LOCK), flush=True)
    return protocol


def grade(case, text, ids, finish):
    gold = archive.rational.rational(case["answer"])
    predicted = archive.rational.final_rational(text)
    native_correct = bool(archived_score(case, text)["correct"])
    return {"id": case["id"], "tokens": ids, "finish": finish, "answer": str(predicted) if predicted is not None else None,
            "strict": finish == "eos" and predicted == gold and native_correct}


def native_run(decoder, graph, plan, tok, jobs, targets, mode):
    cases = {tuple(ids): c["id"] for c, ids, _ in jobs}
    slots, capture, rows = {}, {}, []
    do_prefill, do_step = decoder.prefill, decoder.step

    def prefill(seq, locations):
        for i, ids in zip(locations, seq, strict=True):
            slots[i] = (cases[tuple(ids)], len(ids), [])
        return do_prefill(seq, locations)

    def step(tokens, lengths):
        out = do_step(tokens, lengths)
        for i, (name, initial, emitted) in slots.items():
            row = targets.get(name)
            if not row or lengths[i] == 0 or name in capture:
                continue
            emitted.append(tokens[i])
            if lengths[i] != initial + row["position"] - 1:
                continue
            logits = graph["logits"][i].float()
            if int(logits.argmax()) != out[i]:
                raise ValueError(f"Native graph action and captured BF16 head disagree: {name}")
            prefix_match = emitted == row["prefix_ids"]
            record = {"prefix_exact": prefix_match, "greedy": out[i], "match_before_edit": False}
            if mode == "natural":
                # Stable sorting retains the smallest token ID when logits tie,
                # which is also how native argmax resolves the tie.
                order = logits.argsort(descending=True, stable=True)[:TOP].cpu().tolist()
                entries = [{"id": t, "rank": j, "text": tok.decode([t], skip_special_tokens=False), "logit": float(logits[t])}
                           for j, t in enumerate(order, 1)]
                record.update({"top": entries, "state": graph["input"][i].cpu().clone()})
            elif prefix_match:
                selected = row["choices"]
                prior_scores = {x["id"]: x["logit"] for x in selected.values()}
                parity = all(float(logits[t]) == value for t, value in prior_scores.items())
                record["match_before_edit"] = out[i] == selected["greedy"]["id"] and parity
                if record["match_before_edit"]:
                    out[i] = selected[mode]["id"]
                    record["forced"] = out[i]
            capture[name] = record
        return out

    witness = archive.WitnessTokenizer(tok)
    with patch.object(decoder, "prefill", prefill), patch.object(decoder, "step", step):
        for case, text, length, finish in decoder.generate(jobs, plan["stops"], witness, lambda *_: False):
            ids = list(witness.ids)
            if len(ids) != length or (length == CAP) != (finish == "length") or set(ids).intersection(plan["stops"]):
                raise ValueError(f"Non-native finish or missing complete witness: {case['id']}")
            rows.append(grade(case, text, ids, finish))
            if len(rows) % 12 == 0:
                print(mode, len(rows), "/", len(jobs), flush=True)
    return {q["id"]: q for q in rows}, capture


def select(top):
    greedy = top[0]
    valid = [q for q in top[1:] if greedy["logit"] - q["logit"] <= GAP]
    for starter in valid:
        if starter["text"].strip().casefold() not in START:
            continue
        choices = [q for q in valid if q["text"].strip().casefold() in CHECK
                   and abs(q["rank"] - starter["rank"]) <= RANK_DISTANCE
                   and abs(q["logit"] - starter["logit"]) <= MATCHED_GAP]
        if choices:
            control = min(choices, key=lambda q: (abs(q["rank"] - starter["rank"]),
                                                   abs(q["logit"] - starter["logit"]), q["id"]))
            return {"greedy": greedy, "starter": starter, "nonterminal": control}
    return None


@torch.inference_mode()
def run(device):
    p = freeze()
    ap = archive.freeze()
    old = {q["id"]: q for q in archive.records(ap, "fusion", "fit")}
    targets = {q["id"]: q for q in p["targets"]}
    jobs = [(q, q["input"], CAP) for q in ap["splits"]["fit"]]
    with Path(f"/tmp/dry_disutil_20261218/cuda{device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(device)
        model, tok, _ = archive.model_for(ap, "fusion", "fit", f"cuda:{device}")
        with decoder_layer_rope():
            decoder, graph = native.graph_decoder(model, p)
            preflight = decoder.verify(jobs[0][1][:48])
            if not all(preflight["top1"]):
                raise ValueError("Native BF16 parity failed on the old fitting schedule")
            natural, observations = native_run(decoder, graph, p, tok, jobs, targets, "natural")
            eligible, states = {}, {}
            for name, target in targets.items():
                if name not in observations:
                    continue
                item = observations[name]
                whole_match = all(natural[name][k] == old[name][k] for k in ("tokens", "finish"))
                states[name] = item.pop("state").contiguous()
                item["full_natural_archive_match"] = whole_match
                if item["prefix_exact"] and whole_match and item["greedy"] == target["original_next"]:
                    pair = select(item["top"])
                    if pair:
                        eligible[name] = target | {"choices": pair}
            state_path = OUT / "states.safetensors"
            if not states:
                raise ValueError("Native cache did not expose any marked source trajectory")
            if not state_path.exists():
                save_file(states, state_path)
            seal(OUT / "native.json", {"protocol_sha256": sha(LOCK), "preflight": preflight,
                                       "state_sha256": sha(state_path), "rows": natural, "marked_positions": observations,
                                       "eligible": eligible})
            print("eligible positions", Counter(q["group"] for q in eligible.values()), flush=True)
            if not eligible:
                return
            starter, edit_a = native_run(decoder, graph, p, tok, jobs, eligible, "starter")
            control, edit_b = native_run(decoder, graph, p, tok, jobs, eligible, "nonterminal")
    evidence = []
    for name, case in eligible.items():
        check_a, check_b = (x.get(name, {}) for x in (edit_a, edit_b))
        restored = check_a.get("match_before_edit", False) and check_b.get("match_before_edit", False)
        index = case["position"]
        if restored:
            for mode, rows in (("starter", starter), ("nonterminal", control)):
                physical = rows[name]["tokens"]
                if physical[:index] != case["prefix_ids"] or physical[index] != case["choices"][mode]["id"]:
                    raise ValueError(f"More than one archive-prefix change was observed: {name}/{mode}")
        accepted = restored and not natural[name]["strict"] and not control[name]["strict"] and starter[name]["strict"]
        evidence.append({"id": name, "group": case["group"], "both_branches_exact_before_edit": restored,
                         "starter_check": check_a, "control_check": check_b, "counted_rescue": accepted,
                         "native": natural[name], "starter": starter[name], "nonterminal": control[name]})
    wins = sum(q["counted_rescue"] for q in evidence)
    seal(OUT / "interventions.json", {"protocol_sha256": sha(LOCK), "native_sha256": sha(OUT / "native.json"),
                                     "cases": evidence, "rescues": wins, "writeback_eligible": wins >= MIN_RESCUES})
    print("strict short completion rescues", wins, "/", MIN_RESCUES, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.gpu)
