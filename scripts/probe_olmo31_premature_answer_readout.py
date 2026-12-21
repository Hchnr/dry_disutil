"""Replay matched wrong and correct answer prefixes through the same native decoder."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from time import monotonic

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_archived_train_terminal as old
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_premature_rate_train as fresh
from scripts import eval_olmo31_fusion_independent_domains as independent
from scripts.ifeval_run import sha, verify, write_json

REPORT = fresh.REPORT / "shared_answer_readout"
WORK = fresh.WORK / "shared_answer_readout"
LOCK = REPORT / "protocol.json"
ROLES = ("code31", "math31", "fixed_masked")
BATCH = 16
OLD_TARGETS = old.TARGETS
FRESH_TARGET = "author-train-1767"
NUMBER = re.compile(r"(\$?)([0-9,]+)(\.0+)?$")
read = independent.read


def checked():
    plan = read(LOCK)
    for filename, digest in plan["sources"].items():
        verify(Path(filename), digest)
    return plan


def sha_tokens(t):
    return sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def equal_tokenization(text, tokenizer, alternatives):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if any(other.encode(text, add_special_tokens=False).ids != ids for other in alternatives):
        raise ValueError(f"Tokenization changed on a controlled prefix: {text!r}")
    return ids


def replacement(text, gold):
    span = NUMBER.search(text)
    if not span or not text.startswith("Answer: "):
        raise ValueError(f"Unrecognized archived short answer: {text!r}")
    value = f"{int(gold):,}" if "," in span[2] else str(gold)
    return text[:span.start()] + span[1] + value + (span[3] or "")


def freeze():
    if LOCK.exists():
        return checked()
    if WORK.exists():
        raise ValueError("Work directory predates the protocol")
    source, queue = old.older.seed_cases()
    prior = fresh.checked()
    archive = fresh.WORK / "code31.json"
    verify(fresh.LOCK, read(archive)["protocol_sha256"])
    rows = {r["id"]: r for r in read(archive)["rows"]}
    archived_audit = read(old.OUT)
    verify(old.LOCK, archived_audit["protocol_sha256"])
    if not archived_audit["matrix_valid"]:
        raise ValueError("Unverified old terminal logits")
    old_items = {c["row"]["id"]: c for c in queue}
    old_rows = old.older.rows_with_source(old.older.CODE_RAW, old.older.seed.CODE, list(old_items))
    models = independent.checkpoint_sources()
    token_files = [Path(models[role]["path"]) / "tokenizer.json" for role in ROLES]
    tokenizer, *others = [Tokenizer.from_file(str(path)) for path in token_files]
    fresh_early = read(fresh.OUT)["terminal_only_results"]
    if len(fresh_early) != 1 or fresh_early[0]["id"] != FRESH_TARGET:
        raise ValueError("Unexpected fresh terminal record")
    if source["settings"]["stops"] != prior["stops"]:
        raise ValueError("Different EOS IDs in the two archives")
    stops = prior["stops"]
    if any(t.id_to_token(eos) != tokenizer.id_to_token(eos) for t in others for eos in stops):
        raise ValueError("EOS semantics changed between teachers")
    fresh_cases = {c["id"]: c for c in prior["cases"]}
    examples = []
    for c in archived_audit["cases"] + [fresh_early[0] | {"control": fresh_early[0]["original"]}]:
        uid, result = c["id"], c["control"]
        if uid in OLD_TARGETS:
            item = old_items[uid]
            prompt, gold = item["input"], item["row"]["answer"]
            original = archived_audit["control_events"][uid][0]
        else:
            prompt, gold = fresh_cases[uid]["input_ids"], fresh_cases[uid]["gold"]
            event = c["suppressed_eos"][0]
            original = {"margin": event["eos_minus_alternative"], "eos": event["eos_token"],
                        "best_nonterminal": event["alternative"], "position": event["position"]}
        if not result["premature_wrong"] or original["position"] != len(result["tokens"]):
            raise ValueError("Case does not have a confirmed premature wrong answer")
        text = tokenizer.decode(result["tokens"], skip_special_tokens=False)
        if equal_tokenization(text, tokenizer, others) != result["tokens"]:
            raise ValueError("Archived wrong answer did not round trip")
        correct = replacement(text, gold.replace(",", ""))
        examples.append({"id": uid, "prompt": prompt, "gold": gold, "wrong": result["tokens"],
                         "exact_gold_substitution": equal_tokenization(correct, tokenizer, others),
                         "wrong_text": text, "correct_text": correct, "native_code_event": original})
    if {e["id"] for e in examples} != {*OLD_TARGETS, FRESH_TARGET}:
        raise ValueError("Unexpected intervention coverage")

    controls = []
    for row in old_rows:
        uid = row["id"]
        item = old_items[uid]
        if uid in OLD_TARGETS or item["row"]["task"] != "gsm_diag":
            continue
        score = fresh.score(item["row"] | {"gold": item["row"]["answer"].replace(",", "")},
                            tokenizer, row["generated"], row["finish"])
        if score["strict"]:
            controls.append({"id": uid, "prompt": item["input"], "tokens": row["generated"],
                             "archive": "old", "short": len(row["generated"]) < fresh.EARLY})
    for uid, score in rows.items():
        if score["strict"]:
            controls.append({"id": uid, "prompt": fresh_cases[uid]["input_ids"], "tokens": score["tokens"],
                             "archive": "recent", "short": len(score["tokens"]) < fresh.EARLY})
    all_short = [c for c in controls if c["short"]]
    long_controls = sorted([c for c in controls if not c["short"]],
                           key=lambda c: sha256(f"terminal-readout-guards/v1/{c['id']}".encode()).digest())[:24]
    guards = all_short + long_controls
    if len(long_controls) != 24 or len({g["id"] for g in guards}) != len(guards):
        raise ValueError("Invalid guard set")
    aliases = {i for i in range(tokenizer.get_vocab_size())
               if any(t.id_to_token(i) != tokenizer.id_to_token(i) for t in others)}
    for item in examples + guards:
        ids = item["prompt"] + (item["tokens"] if "tokens" in item else item["wrong"] + item["exact_gold_substitution"])
        if set(ids) & aliases:
            raise ValueError(f"Incompatible reserved token in {item['id']}")
    common_context = max(len(g["prompt"]) + len(g["tokens"]) for g in guards)
    files = (Path(__file__), old.LOCK, old.OUT, old.older.seed.LOCK, old.older.CODE_RAW,
             fresh.LOCK, fresh.OUT, archive, Path(native.__file__), Path("src/drydistill/olmo_decode.py"),
             *token_files, *(Path(x["receipt"]) for x in models.values()))
    plan = {
        "sources": {str(path): sha(path) for path in files},
        "batch": BATCH, "context": (common_context + 63) // 64 * 64, "stops": stops, "models": models,
        "examples": examples, "guards": guards,
        "criterion": {
            "competitive_flip_buffer": 0.125, "original_code_margin_tolerance": 0.125,
            "usable_donor_continuation_maximum_margin": -0.125, "maximum_eos_row_relative_l2": 0.15,
        },
        "scope": "Common teacher prefix replay on the four demonstrated Code failures and correct numeric substitutions. "
                 "Use the same original IDs at each position and shared FlashAttention decode settings. "
                 "Short paths reuse prompt-only KV and advance by single tokens. Correct archived terminal guards "
                 "replay the last token after prefix prefill, so their numbers are controlled reconstructions. "
                 "These are diagnostic inputs and never an independent test of a fitted model.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print("readout protocol", sha(LOCK), len(examples), Counter(x["short"] for x in guards), flush=True)
    return plan


def capture(values, hidden, stops):
    competing = values.clone()
    competing[stops] = -torch.inf
    best = int(competing.argmax())
    winner = int(values.argmax())
    stop = max(stops, key=lambda s: float(values[s]))
    return {
        "winner": winner, "eos": stop, "eos_logits": [float(values[s]) for s in stops],
        "competitor": best, "competitor_logit": float(values[best]),
        "margin": float(values[stop].float() - values[best].float()),
        "alternative_271_gap": float(values[stop].float() - values[271].float()),
        "logits_sha256": sha_tokens(values), "head_input_l2": float(hidden.float().norm()),
    }


@torch.inference_mode()
def run(role, device):
    p = checked()
    WORK.mkdir(parents=True, exist_ok=True)
    output = REPORT / f"{role}.json"
    states_path = WORK / f"{role}.pt"
    if output.exists():
        saved = read(output)
        verify(LOCK, saved["protocol_sha256"])
        verify(states_path, saved["states_sha256"])
        return
    start = monotonic()
    spec = p["models"][role]
    path = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(path / name, digest)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    model = old.older.load_model(path, device)
    if sum(w.numel() for w in model.parameters()) != independent.PARAMETERS:
        raise ValueError("Incorrect same-size checkpoint")
    sequences = [(r["id"], kind, r["prompt"], r[kind]) for r in p["examples"]
                 for kind in ("wrong", "exact_gold_substitution")]
    terminal_guards = [(g["id"], "guard", g["prompt"] + g["tokens"][:-1], g["tokens"][-1:])
                       for g in p["guards"]]
    events, states = [], []
    with decoder_layer_rope():
        decoder, tape = native.graph_decoder(model, p)
        preflight = decoder.verify(sequences[0][2][:48])
        if not all(preflight["top1"]):
            raise ValueError("Preflight did not reproduce the reference top 1")
        print("native readout ready", role, preflight, flush=True)
        for matrix in (sequences, terminal_guards):
            for offset in range(0, len(matrix), p["batch"]):
                batch = matrix[offset:offset + p["batch"]]
                slots = list(range(len(batch)))
                prefixes = [r[2] for r in batch]
                initial = decoder.prefill(prefixes, slots).cpu()
                lengths = [len(s) for s in prefixes] + [0] * (p["batch"] - len(batch))
                batch_events = [[] for _ in batch]
                batch_states = [[] for _ in batch]
                for step in range(max(len(r[3]) for r in batch)):
                    tokens = [0] * p["batch"]
                    current = []
                    for i, entry in enumerate(batch):
                        if step < len(entry[3]):
                            tokens[i] = entry[3][step]
                            current.append(i)
                        else:
                            lengths[i] = 0
                    top = decoder.step(tokens, lengths)
                    values = tape["logits"][:len(batch)].cpu()
                    hidden = tape["input"][:len(batch)].cpu()
                    for i in current:
                        event = capture(values[i], hidden[i], p["stops"])
                        if event["winner"] != top[i]:
                            raise ValueError("Inconsistent native argmax")
                        batch_events[i].append(event)
                        batch_states[i].append(hidden[i].clone())
                        lengths[i] += 1
                for (uid, kind, prefix, emitted), first, decisions, features in zip(
                        batch, initial, batch_events, batch_states, strict=True):
                    events.append({"id": uid, "kind": kind, "prefix_tokens": len(prefix),
                                   "forced_tokens": emitted, "before_first_id": int(first.argmax()),
                                   "trajectory": decisions})
                    states.append({"id": uid, "kind": kind, "rows": torch.stack(features)})
    eos_rows = model.lm_head.weight[p["stops"]].cpu().clone()
    torch.save({"states": states, "eos_rows": eos_rows}, states_path)
    write_json(output, {"protocol_sha256": sha(LOCK), "role": role, "preflight": preflight,
                        "states_sha256": sha(states_path), "events": events, "seconds": monotonic() - start})
    print("native readout complete", role, len(events), sha(output), flush=True)


def summarize():
    p = checked()
    tables = {}
    for role in ROLES:
        result = read(REPORT / f"{role}.json")
        verify(LOCK, result["protocol_sha256"])
        verify(WORK / f"{role}.pt", result["states_sha256"])
        tables[role] = {(x["id"], x["kind"]): x for x in result["events"]}
    records = []
    rule = p["criterion"]
    for case in p["examples"]:
        uid = case["id"]
        original = case["native_code_event"]
        wrong, correct = ({role: table[uid, kind]["trajectory"][-1] for role, table in tables.items()}
                          for kind in ("wrong", "exact_gold_substitution"))
        code = wrong["code31"]
        verified_margin = (code["winner"] == original["eos"] and code["competitor"] == original["best_nonterminal"]
                           and abs(code["margin"] - original["margin"]) <= rule["original_code_margin_tolerance"])
        records.append({"id": uid, "original": original, "wrong": wrong, "same_question_correct": correct,
                        "code_terminal_choice_reproduced": verified_margin,
                        "code_full_logits_hash_reproduced": (code["logits_sha256"] == original["native_logits_sha256"]
                                                            if "native_logits_sha256" in original else None),
                        "usable_math_continue_signal": verified_margin and wrong["math31"]["margin"]
                        <= rule["usable_donor_continuation_maximum_margin"],
                        "usable_fusion_continue_signal": verified_margin and wrong["fixed_masked"]["margin"]
                        <= rule["usable_donor_continuation_maximum_margin"]})
    out = {"protocol_sha256": sha(LOCK), "replays_sha256": {r: sha(REPORT / f"{r}.json") for r in ROLES},
           "contrasts": records}
    write_json(REPORT / "contrasts.json", out)
    for case in records:
        print(case["id"], "verified", case["code_terminal_choice_reproduced"],
              "wrong", {r: x["margin"] for r, x in case["wrong"].items()},
              "correct", {r: x["margin"] for r, x in case["same_question_correct"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "report"))
    parser.add_argument("role", choices=ROLES, nargs="?")
    parser.add_argument("device", nargs="?")
    args = parser.parse_args()
    if args.phase == "run":
        if args.role is None or args.device is None:
            parser.error("run needs a role and CUDA device")
        run(args.role, args.device)
    elif args.phase == "report":
        summarize()
    else:
        freeze()
