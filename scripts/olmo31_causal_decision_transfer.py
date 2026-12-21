"""Replay homologous author decisions under rewritten prompts without fixed token pairs."""

import argparse
import gc
import json
import re
from fractions import Fraction
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_action_advantage_gate as previous
from scripts import olmo31_whole_teacher_null_merge as whole

io, trial, native = previous.io, previous.trial, previous.native
REPORT = previous.REPORT.parent / "causal_decision_transfer"
WORK = previous.WORK.parent / "olmo31_causal_decision_transfer"
LOCK = REPORT / "protocol.json"
TOP, MAX_DEFICIT, MIN_TEACHER_MARGIN = 4, 4.0, 0.125
SOURCE = previous.REPORT / "discovery.json"

CODE = {
    "04461": (
        "entry", "boxes_packing", ("l", "w", "h"),
        "Decide whether the boxes can form one fully nested chain. Each box has three dimensions and may be "
        "rotated freely. All three corresponding dimensions must be strictly smaller for a box to fit. "
        "Return a Boolean.",
        "zip(dimensions[0],dimensions[1],dimensions[2])",
        [
            ([[1, 2], [2, 3], [100, 4]], False), ([[1, 1], [2, 3], [3, 4]], False),
            ([[2, 10, 1], [3, 11, 2], [4, 12, 3]], True),
        ],
        "dims=sorted(tuple(sorted(x)) for x in zip({args}))\n"
        "    return all(all(a<b for a,b in zip(left,right)) for left,right in zip(dims,dims[1:]))",
    ),
    "04100": (
        "entry", "reverse_alternate", ("s",),
        "Split the input into words using whitespace. Reverse the second, fourth, and every later even-numbered "
        "word. Treat punctuation as part of its word. Join the result with one space and no edge whitespace.",
        "",
        [(["  ab cd! xy. qrs "], "ab !dc xy. srq"), (["one  two"], "one owt"), (["   "], "")],
        "return ' '.join(w[::-1] if i%2 else w for i,w in enumerate({a}.split()))",
    ),
    "03445": (
        "post_guard", "solve", ("s", "g"),
        "Find two positive integers in ascending order with the stated sum and greatest common divisor. "
        "Return the pair if it exists, otherwise return -1.",
        "",
        [([5, 5], -1), ([12, 6], (6, 6)), ([15, 3], (3, 12)), ([12, 5], -1)],
        "return ({b},{a}-{b}) if {a}>=2*{b} and {a}%{b}==0 else -1",
    ),
    "03750": (
        "entry", "count_letters_and_digits", ("s",),
        "Return the number of characters in the given text that are either letters or decimal digits. "
        "Ignore whitespace, punctuation and underscores.",
        "",
        [(["a_3 B!" ], 3), ([""], 0), (["123-Z9"], 5), ([" ?_"], 0)],
        "return sum(x.isalpha() or x.isdigit() for x in {a})",
    ),
    "03255": (
        "entry", "only_duplicates", ("stg",),
        "Discard every character that appears just once in the input. Return all occurrences of each other "
        "character in their original order.",
        "",
        [(["cabbaA"], "abba"), (["aaaa"], "aaaa"), (["abc"], ""), ([""], "")],
        "return ''.join(x for x in {a} if {a}.count(x)>1)",
    ),
    "03939": (
        "result_string", "rps", ("p1", "p2"),
        "Each input is one of rock, paper or scissors. Rock beats scissors, scissors beats paper, "
        "and paper beats rock. For equal choices return {tie!r}. Otherwise return {first!r} "
        "or {second!r} for the winning player respectively.",
        "",
        [],
        "if {a}=={b}: return {tie!r}\n"
        "    return {first!r} if ({a},{b}) in [('rock','scissors'),('scissors','paper'),('paper','rock')] else {second!r}",
    ),
}


def changed_code(original, suffix, variant):
    phase, canonical, old_args, description, _, tests, reference = CODE[suffix]
    names = old_args if variant == "paraphrase" else {
        "04461": ("lengths", "widths", "heights"), "04100": ("sentence",), "03445": ("total", "divisor"),
        "03750": ("text",), "03255": ("characters",), "03939": ("first", "second"),
    }[suffix]
    function = canonical if variant == "paraphrase" else f"author_transfer_{suffix}"
    labels = ("Draw!", "Player 1 won!", "Player 2 won!") if variant == "paraphrase" else (
        "Equal", "First player", "Second player",
    )
    values = {"tie": labels[0], "first": labels[1], "second": labels[2]}
    if suffix == "03939":
        wins = {("rock", "scissors"), ("scissors", "paper"), ("paper", "rock")}
        tests = [
            ([a, b], labels[0] if a == b else labels[1] if (a, b) in wins else labels[2])
            for a in ("rock", "paper", "scissors") for b in ("rock", "paper", "scissors")
        ]
    aliases = [
        text.replace(canonical + "(", function + "(")
        for text in original["tests"]
    ]
    if suffix == "03939" and variant != "paraphrase":
        for a, b in zip(("Draw!", "Player 1 won!", "Player 2 won!"), labels, strict=True):
            aliases = [text.replace(a, b) for text in aliases]
    def call(args):
        return f"{function}({', '.join(repr(x) for x in args)})"

    def assertion(args, answer):
        v = call(args)
        if suffix == "03445" and isinstance(answer, tuple):
            return f"assert {v} in ({answer!r}, {list(answer)!r})"
        return f"assert {v} == {answer!r}"

    guard = [assertion(args, answer) for args, answer in tests]
    decl = f"def {function}({', '.join(names)}):\n"
    body = reference.format(a=names[0], b=names[-1], args=", ".join(names), **values)
    if check(decl + "    " + body, aliases + guard) != "pass":
        raise ValueError(f"Known author reference failed both old and extra safe assertions: {suffix}/{variant}")
    text = description.format(**values) if suffix == "03939" else description
    if variant != "paraphrase":
        text = "Write the requested function. " + text
    prompt = "# " + text + "\n\n" + decl
    return {
        "id": f"{original['id']}/{variant}", "family": original["id"], "variant": variant,
        "phase": phase, "prompt": prompt, "tests": aliases, "extra_tests": guard,
        "old_signature": canonical, "reference_check": "passed isolated original+extra assertions",
    }


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        for f, digest in p["pins"].items():
            io.verify(Path(f), digest)
        return p
    p = previous.freeze()
    known = trial.read(SOURCE)
    io.verify(previous.LOCK, known["protocol_sha256"])
    tokfile = Path(p["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokfile))
    stimuli = {"math": [], "code": []}
    events = known["events"]
    for d, originals in p["discovery"].items():
        for q in originals:
            key = q["id"]
            event = events.get(key)
            if not event or not event.get("verified"):
                continue
            for variant in ("paraphrase", "parameter_or_format"):
                if d == "math":
                    digits = 81 if variant == "paraphrase" else 72
                    request = (
                        f"Compute the exact fractional difference between the repeating decimal whose repeated "
                        f"block is {digits} and the terminating decimal 0.{digits}. Give a reduced fraction."
                    )
                    text = q["prompt"].replace(q["question"], request)
                    item = {
                        "id": f"{key}/{variant}", "family": key, "variant": variant, "phase": "plan",
                        "question": request, "prompt": text, "gold": str(Fraction(digits, 9900)),
                    }
                else:
                    item = changed_code(q, key.split("-")[-1], variant)
                item.update({
                    "input_ids": tok.encode(item["prompt"], add_special_tokens=False).ids,
                    "proposal_role": event["teacher"], "original_winner": event["winner"],
                    "original_proposal": event["alternative"], "old_index": event["index"],
                })
                stimuli[d].append(item)
    if [len(stimuli[d]) for d in ("math", "code")] != [2, 12]:
        raise ValueError("Both current stimuli are required for all seven verified author families")
    for d, cases in stimuli.items():
        for item in cases:
            spec = p["models"][item["proposal_role"]]
            donor = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
            if donor.encode(item["prompt"], add_special_tokens=False).ids != item["input_ids"]:
                raise ValueError(f"Conditional donor does not share actual token coordinates: {item['id']}")
    paths = {
        Path(__file__), SOURCE, previous.LOCK, Path(previous.__file__), tokfile,
        Path(p["physical_receiver"]), Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
    }
    description = {
        "pins": {str(f): io.sha(f) for f in sorted(paths)}, "stimuli": stimuli, "stops": p["stops"],
        "design": (
            "One paraphrase and a parameter/interface-format perturbation per old confirmed family, not "
            "anonymous external benchmarks. Count official API and extra author semantic assertions separately. "
            "Scan only the original decision's structural phase. A fresh conditional donor sees the exact "
            "new receiver native prefix with one stateless layer-RoPE BF16 prefill around that point. Select "
            "a one-step alternative among native top4 with at most four logit deficit, chosen by the largest "
            "teacher conditional margin over the anchored winner and minimum margin .125. Select one per case "
            "before any rollout outcome; old token pairs are a separate diagnostic comparator. Verify under "
            "the true same recurrent native cache by zero intervention, chosen one-token intervention, and "
            "a second available native alternative matched to its logit deficit when available."
        ),
        "phase": {
            "plan": "first eight tokens, immediately after a bare lexical intro clause",
            "entry": "first substantive statement outside leading comments, within first 32 generated tokens",
            "post_guard": "first indented statement immediately after a failure return -1, within first 64 tokens",
            "result_string": "inside first result return string following at least one earlier return, within first 96 tokens",
        },
        "decision": (
            "Do not write an intervention model on the basis of member instances of these families alone. "
            "A transferable phase claim requires primary success with a different token pair in both math and "
            "code on these prompt variants plus genuinely new authored decisions. Supplemental assertion "
            "failures, unreachable cases, prior no-op successes and missing matched controls are reported."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, description)
    return description


def in_phase(text, phase, pos):
    if phase == "plan":
        return pos <= 8 and bool(re.fullmatch(r"\s*(Okay|Alright|Well|Hmm|Sure)[,:.!]?\s*", text, re.I))
    if phase == "entry":
        return pos <= 32 and all(not line.strip() or line.lstrip().startswith("#") for line in text.splitlines()) and not text.rstrip().endswith("#")
    if phase == "post_guard":
        return pos <= 64 and bool(re.search(r"return\s+-1\s*\n {1,8}$", text))
    return pos <= 96 and text.count("return") >= 2 and bool(re.search(r"return\s+['\"][^'\"\n]{0,30}$", text))


class WindowDecoder(Decoder):
    def __init__(self, model, context, window):
        self.limit = window
        self.active = {}
        self.rows = {}
        super().__init__(model, batch=native.BATCH, context=context)

    def _step(self):
        z = self.forward(self.token, self.slots, self.position)
        return z.argmax(-1), z.topk(TOP, dim=-1)

    def prefill(self, seq, slots):
        z = super().prefill(seq, slots)
        for j, s in enumerate(slots):
            y = z[j].topk(TOP)
            self.rows[s] = {0: (int(z[j].argmax()), y.indices.tolist(), y.values.float().tolist())}
        return z

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        a, (values, ids) = self.output
        action = a.tolist()
        current = []
        for s, pos in enumerate(lengths):
            index = pos - self.active.get(s, pos + 1) + 1
            if pos and 0 < index < self.limit:
                current.append((s, index))
        if current:
            i, v = ids.tolist(), values.float().tolist()
            for s, index in current:
                self.rows[s][index] = (action[s], i[s], v[s])
        return action


def evaluate_text(d, row, text, finish):
    basic, reason = native.external.correct(d, row, text)
    strict = bool(basic and finish == "eos")
    extra = strict
    if basic and row.get("extra_tests"):
        all_tests = row | {"tests": row["tests"] + row["extra_tests"]}
        ok, _ = native.external.correct(d, all_tests, text)
        extra = bool(ok and finish == "eos")
    return {"official_pass": bool(basic), "official_eos": strict, "primary": extra, "reason": reason}


@torch.inference_mode()
def natural(model, tok, plan, d, queue):
    n = native.CAPS[d]
    ctx = ((max(len(r["input_ids"]) for r in queue) + n + 127) // 128) * 128
    all_rows, observations = {}, {}
    with decoder_layer_rope():
        decoder = WindowDecoder(model, ctx, 97 if d == "code" else 9)
        for k in range(0, len(queue), native.BATCH):
            block = queue[k:k + native.BATCH]
            slots = {r["id"]: j for j, r in enumerate(block)}
            decoder.active = {j: len(r["input_ids"]) for j, r in enumerate(block)}
            decoder.rows.clear()
            witness = native.external.WitnessTokenizer(tok)
            for item, text, length, finish in decoder.generate(
                [(r, r["input_ids"], n) for r in block], plan["stops"], witness, lambda *_: False
            ):
                tokens = list(witness.ids)
                result = evaluate_text(d, item, text, finish)
                if len(tokens) != length:
                    raise ValueError("Unexpected timestamp in full no-op path")
                all_rows[item["id"]] = {"tokens": tokens, "finish": finish, "text": text, **result}
                active = observations[item["id"]] = {}
                for pos, z in decoder.rows[slots[item["id"]]].items():
                    if pos >= len(tokens) or z[0] != tokens[pos]:
                        continue
                    prefix = tok.decode(tokens[:pos], skip_special_tokens=False)
                    if in_phase(prefix, item["phase"], pos):
                        active[pos] = {"winner": z[0], "ids": z[1], "scores": z[2]}
    return all_rows, observations


@torch.inference_mode()
def teacher_proposals(plan, old_plan, no_op, profiles, device):
    by_teacher = {}
    for d, rows in plan["stimuli"].items():
        for q in rows:
            if profiles[d][q["id"]] and not no_op[d][q["id"]]["primary"]:
                by_teacher.setdefault(q["proposal_role"], []).append((d, q))
    choices = {}
    for role, tasks in by_teacher.items():
        teacher, _ = native.load_model(old_plan["models"][role], device)
        with olmo_layer_rope(teacher):
            for d, q in tasks:
                k = q["id"]
                visit = profiles[d][k]
                past = no_op[d][k]["tokens"]
                seq = q["input_ids"] + past[:max(visit)]
                pos = torch.tensor([len(q["input_ids"]) - 1 + j for j in visit], device=device)
                hidden = teacher.model(input_ids=torch.tensor([seq], device=device), use_cache=False).last_hidden_state[0]
                z = teacher.lm_head(hidden[pos]).float()
                candidates, old_rule = [], []
                for idx, (step, row) in enumerate(visit.items()):
                    winner = row["winner"]
                    incumbent = row["scores"][row["ids"].index(winner)]
                    for alt, value in zip(row["ids"], row["scores"], strict=True):
                        deficit = incumbent - value
                        if alt == winner or alt >= min(plan["stops"]) or deficit > MAX_DEFICIT:
                            continue
                        gain = float(z[idx, alt] - z[idx, winner])
                        move = {
                            "index": step, "prefix": past[:step], "winner": winner, "alternative": alt,
                            "receiver_deficit": deficit, "teacher_margin": gain,
                        }
                        if gain >= MIN_TEACHER_MARGIN:
                            candidates.append(move)
                        if (winner, alt) == (q["original_winner"], q["original_proposal"]):
                            old_rule.append(move)
                inference = {"teacher_input_positions": len(seq), "teacher": role}
                if candidates:
                    selected = max(candidates, key=lambda u: (
                        u["teacher_margin"] + u["receiver_deficit"],
                        -abs(u["index"] - q["old_index"]), -u["receiver_deficit"],
                    ))
                    inference["teacher_action"] = selected
                    site = visit[selected["index"]]
                    w_idx = site["ids"].index(selected["winner"])
                    rivals = [
                        (abs(site["scores"][w_idx] - sc - selected["receiver_deficit"]), alt, sc)
                        for alt, sc in zip(site["ids"], site["scores"], strict=True)
                        if alt != selected["alternative"] and alt != selected["winner"]
                        and alt < min(plan["stops"]) and site["scores"][w_idx] - sc <= MAX_DEFICIT
                    ]
                    if rivals:
                        _, a, s = min(rivals)
                        inference["alternative_control"] = selected | {
                            "alternative": a, "receiver_deficit": site["scores"][w_idx] - s,
                            "teacher_margin": float(z[list(visit).index(selected["index"]), a] - z[list(visit).index(selected["index"]), selected["winner"]]),
                        }
                if old_rule:
                    inference["literal_action"] = min(old_rule, key=lambda u: abs(u["index"] - q["old_index"]))
                choices[k] = inference
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
    return choices


def run(plan, device):
    state = previous.freeze()
    receipt = trial.read(Path(state["physical_receiver"]))
    receiver, tok = previous.carrier.load_artifact(receipt, device, mode="pruned")
    native_original, native_profiles = {}, {}
    for d, queue in plan["stimuli"].items():
        native_original[d], native_profiles[d] = natural(receiver, tok, state, d, queue)
        print("physical receiver baseline", d, sum(z["primary"] for z in native_original[d].values()), len(queue), flush=True)
    choices = teacher_proposals(plan, state, native_original, native_profiles, device)
    prep = WORK / "pre_intervention.json"
    io.write_json(prep, {"protocol_sha256": io.sha(LOCK), "rows": native_original, "found_phases": native_profiles, "choices": choices})
    table = {}
    full_arms = {}
    for d, queue in plan["stimuli"].items():
        standard = native_original[d]
        action = {k: dict(z["teacher_action"]) for k, z in choices.items() if k in standard and "teacher_action" in z}
        replay, _, _ = previous.trace(receiver, tok, state, d, queue, action)
        if any((r["tokens"], r["finish"]) != (standard[k]["tokens"], standard[k]["finish"]) for k, r in replay.items()):
            raise ValueError("No-op replay diverges from the native state callback")
        full_arms[d] = {}
        for arm in ("teacher_action", "alternative_control", "literal_action"):
            # Score every registered role for the genuinely same receiving prompt and decode context.
            trials = {k: z[arm] for k, z in choices.items() if k in standard and arm in z}
            if not trials:
                continue
            judged, _, _ = previous.trace(receiver, tok, state, d, queue, trials, force=True)
            if any(
                (r["tokens"], r["finish"]) != (standard[k]["tokens"], standard[k]["finish"])
                for k, r in judged.items() if k not in trials
            ):
                raise ValueError("Forced action elsewhere changed an untouched sibling")
            for row in queue:
                k = row["id"]
                if k not in trials:
                    continue
                t, raw = trials[k], judged[k]
                prefix = t["prefix"] + [t["alternative"]]
                if raw["tokens"][:len(prefix)] != prefix:
                    raise ValueError("One teacher-induced token was not the actual forced step")
                score = evaluate_text(d, row, raw["text"], raw["finish"])
                prefix_text = tok.decode(prefix, skip_special_tokens=False)
                passes_prefix, _ = native.external.correct(d, row, prefix_text)
                result = score | {
                    "finish": raw["finish"], "tokens": len(raw["tokens"]), "prefix_alone_passes": passes_prefix,
                    "intervention": t,
                    "good_free_suffix": bool(score["primary"] and not passes_prefix and len(raw["tokens"]) > len(prefix)),
                }
                table.setdefault(k, {"domain": d, "family": row["family"], "variant": row["variant"]})[arm] = result
            full_arms[d][arm] = judged
            print("verified native family arm", d, arm, len(trials), flush=True)
    raw = WORK / "raw_arms.json"
    io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "forced": full_arms})
    summary = {}
    for d, q in plan["stimuli"].items():
        summary[d] = {
            "variants": len(q), "existing_primary_success": sum(v["primary"] for v in native_original[d].values()),
            "teacher_proposals": sum("teacher_action" in choices.get(z["id"], {}) for z in q),
            "causal_gains": [k for k, a in table.items() if a["domain"] == d and a.get("teacher_action", {}).get("good_free_suffix")],
        }
    io.write_json(REPORT / "results.json", {
        "protocol_sha256": io.sha(LOCK), "proposals_sha256": io.sha(prep), "raw_sha256": io.sha(raw),
        "summary": summary, "effects": table,
    })
    print("same-family full causal effects", summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    panel = freeze()
    print("rewritten family panel frozen", io.sha(LOCK), {k: len(v) for k, v in panel["stimuli"].items()}, flush=True)
    if args.action == "run":
        run(panel, args.device)
