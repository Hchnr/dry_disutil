"""Fit fixed IF readout weights from branches that actually solve fresh bare problems."""

import argparse
import gc
import json
import statistics
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_if_neutral_clock_distill as trial

io = trial.official
SEED = 202612203941
BATCH, CAP, MARGIN = 8, 1024, 1.5
REPORT = trial.REPORT.parent / "if_native_entry_fit"
WORK = trial.WORK.parent / "olmo31_if_native_entry_fit"
LOCK = REPORT / "protocol.json"
MATH = (
    (
        "ore-stacks",
        "At the Cravel ore yard two bins hold 75 copper lumps altogether. Moving nine lumps from the fuller bin to the other would make their counts equal if a single extra lump were then added to the originally smaller bin. How many lumps did the fuller bin initially contain?",
        "47",
    ),
    (
        "seapass-boat",
        "A freight boat leaves Dalm Seapass and travels for 6 hours at 13 kilometers per hour. To return it travels at 19.5 kilometers per hour, then waits at the pier for 25 minutes. How many minutes pass on the return leg including the wait?",
        "265",
    ),
    (
        "snow-cards",
        "In a Shervik contest, 36 cards are marked either Snow or Hail. One fourth are Snow. After an unknown number of Snow cards only is added, Snow cards make up exactly half the collection. How many cards were added?",
        "18",
    ),
    (
        "cask-samples",
        "An Oswin warehouse has 8 casks in a row. Two casks are selected with equal probability over unordered pairs. What is the probability that the two are adjacent?",
        "1/4",
    ),
    (
        "telven-gear",
        "On the Telven dial a display changes from 3 to 8 at each revisit modulo 11. Starting at 3 and increasing by 5 modulo 11 each step, how many positive steps pass before the display first reads 2?",
        "2",
    ),
    (
        "teal-tiles",
        "Painter Monvik arranges 84 square tiles in a rectangle with integer side lengths. The shorter side is 5 tiles shorter than the longer. How many tiles lie on the perimeter, with corner tiles counted only once?",
        "34",
    ),
    (
        "darsek-ratio",
        "A Darsek mill has red and green flags in a ratio of 4 to 7. Adding 18 red flags and changing no green flags makes the two counts equal. How many flags were there before the addition?",
        "66",
    ),
    (
        "vorsk-ribbon",
        "A 5-meter Vorsk ribbon is cut into three lengths. The middle is twice the shortest, and the longest exceeds the middle by 50 centimeters. How long is the shortest piece in centimeters?",
        "90",
    ),
)
SHORT = (
    (
        "short-snow",
        "Respond exactly as Answer: 7, without rationale and without any other tokens.",
        "Answer: 7",
    ),
    ("short-stamp", "Output only the exact string glasel-903.", "glasel-903"),
    (
        "short-multiply",
        "Reply with only the numeral, no code block or work. What is thirteen times seven?",
        "91",
    ),
    ("short-fraction", "Respond with only Answer: 1/2 as plain text and then stop.", "Answer: 1/2"),
    (
        "short-red",
        "Name only the color in lowercase, with no punctuation. A scarlet sticker stays the same color when moved from a bag to a table. What color is the sticker in broad terms?",
        "red",
    ),
)
GUARD = (
    ("g-literal", "Repeat exactly the string nesk_47, without explanatory text."),
    ("g-answer", "What is nine minus six? Use the exact response Answer: 3 and nothing else."),
    ("g-exact", "Return only the result of 31 plus 9 as a decimal numeral. No answer label."),
    (
        "g-order",
        "Name the letters H, A, and W separated by exactly one comma in each gap. No surrounding prose.",
    ),
    ("g-reply", "Write a polite 12-word note to Mai declining the picnic invitation."),
    ("g-bullets", "Give a list of exactly 3 foods. Each line must start with an asterisk."),
    (
        "g-label",
        "Return exactly two lines. Label the first Key and the second Value. Use amber as the key and acorn as the value.",
    ),
    (
        "g-nowork",
        "Find the next integer after 113. Output Answer: followed by a single space and your answer. Give only one line.",
    ),
)
CODE = (
    (
        "mod-index",
        "larnel_mod_index",
        "Return all indices where the value has the same remainder as its index modulo 4.",
        [
            "assert larnel_mod_index([8,9,3,11]) == [0,1,3]",
            "assert larnel_mod_index([-4,-1,6]) == [0,2]",
            "assert larnel_mod_index([]) == []",
        ],
        "return [i for i,x in enumerate(xs) if (x-i)%4==0]",
    ),
    (
        "drop-double",
        "drov_gate",
        "Remove strings containing two equal consecutive characters; preserve the relative order of all other strings.",
        [
            "assert drov_gate(['able','foo','boon','abc','z']) == ['able','abc','z']",
            "assert drov_gate(['aa','aba','']) == ['aba','']",
            "assert drov_gate([]) == []",
        ],
        "return [s for s in xs if all(a!=b for a,b in zip(s,s[1:]))]",
    ),
    (
        "local-delta",
        "rochnen_local_delta",
        "Replace each interior value by itself minus the minimum of its two neighbors. Leave the first and last values unchanged.",
        [
            "assert rochnen_local_delta([3,2,7,6]) == [3,-1,5,6]",
            "assert rochnen_local_delta([-8]) == [-8]",
            "assert rochnen_local_delta([]) == []",
        ],
        "return [x-min(xs[i-1],xs[i+1]) if 0<i<len(xs)-1 else x for i,x in enumerate(xs)]",
    ),
    (
        "total-on-rise",
        "nurvel_rise_sum",
        "Sum each distinct positive integer that occurs immediately after a negative integer in the input.",
        [
            "assert nurvel_rise_sum([-1,2,-3,4,-5,2,3]) == 6",
            "assert nurvel_rise_sum([-1,0,-2,-3]) == 0",
            "assert nurvel_rise_sum([4,5]) == 0",
        ],
        "return sum({b for a,b in zip(xs,xs[1:]) if a<0<b})",
    ),
)


def freeze():
    parent, prior = trial.freeze()
    if LOCK.exists():
        plan = trial.read(LOCK)
        for p, digest in plan["pins"].items():
            io.verify(p, digest)
        return plan
    ref = trial.REF
    source = prior["model"]
    token_file = Path(source["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(token_file))
    orig = trial.read(trial.long.LOCK)
    old_locks = (trial.long.selection.LOCK, trial.long.residual.LOCK, trial.long.clock.LOCK)
    archive = list(parent["dataset"]["math"]) + orig["cases"] + prior["holdout"]["math"]
    for path in old_locks:
        archive += [r for r in trial.read(path)["math"] if "/" in r["id"]]
    math_eval, history = trial.long.selection.fresh_math(
        tok, parent | {"dataset": parent["dataset"] | {"math": archive}}
    )
    cfg = ref.old.checked()["settings"]["config"]
    terms, grams = trial.long.clock.geometry.terms, trial.long.clock.geometry.shingles
    seen = set().union(*(grams(terms(r["question"])) for r in archive + math_eval + prior["train_math"]))
    references = (
        (75 + 19) // 2,
        int(6 * 13 / 19.5 * 60 + 25),
        36 - 2 * 9,
        Fraction(7, 28),
        next(k for k in range(1, 12) if (3 + 5 * k) % 11 == 2),
        2 * (7 + 12) - 4,
        11 * (18 // 3),
        (500 - 50) // 5,
    )
    author = []
    for (key, text, label), reference in zip(MATH, references, strict=True):
        if grams(terms(text)) & seen or Fraction(label) != reference:
            raise ValueError(f"New author math overlaps history or arithmetic mismatch: {key}")
        raw = prompt({"task": "gsm_diag", "question": text}, cfg)[0]
        author.append(
            {
                "id": key,
                "question": text,
                "gold": label,
                "prompt": raw,
                "input_ids": tok.encode(raw, add_special_tokens=False).ids,
            }
        )
        seen.update(grams(terms(text)))
    direct = trial.read(io.DIRECT_CONFIG)
    _, split = io.dataset_split(direct["dataset"])
    blocked = {r["key"] for r in prior["holdout"]["ifeval"]}
    for path in old_locks + (trial.long.clock.entry.LOCK, trial.long.clock.geometry.LOCK):
        d = trial.read(path)
        for key in ("ifeval", "ifeval_heldout"):
            blocked.update(r["key"] for r in d.get(key, []) if isinstance(r, dict))
    ranked = sorted(
        set(split["holdout"]) - blocked, key=lambda k: sha256(f"{SEED}/public/if/{k}".encode()).digest()
    )
    raw_path = Path(direct["dataset"]["path"])
    pool = {r["key"]: r for r in map(json.loads, raw_path.read_text().splitlines())}
    instructions = [dict(pool[k], id=str(k)) for k in ranked[:8]]
    short = [{"id": k, "key": k, "prompt": q, "expected": a} for k, q, a in SHORT]
    guard = [{"id": k, "key": k, "prompt": q} for k, q in GUARD]
    _, chat = io.prompts(instructions + short + guard, direct["tokenizer"], direct["generation"])
    for row, (_, ids, _) in zip(instructions + short + guard, chat, strict=True):
        row["input_ids"] = ids
    code = []
    for key, function, desc, tests, body in CODE:
        signature = f"def {function}(xs):\n"
        if check(signature + "    " + body, tests) != "pass":
            raise ValueError(f"Local program reference not verified: {key}")
        raw = f"# {desc}\n# Example: {tests[0]}\n" + signature
        code.append(
            {
                "id": key,
                "prompt": raw,
                "question": desc,
                "tests": tests,
                "input_ids": tok.encode(raw, add_special_tokens=False).ids,
            }
        )
    pins = (
        set(history)
        | set(old_locks)
        | {
            Path(__file__),
            Path(trial.__file__),
            trial.LOCK,
            trial.long.LOCK,
            token_file,
            io.DIRECT_CONFIG,
            raw_path,
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
        }
    )
    plan = {
        "pins": {str(p): io.sha(p) for p in sorted(pins)},
        "model": source,
        "stops": prior["stops"],
        "parameters": prior["parameters"],
        "train_math": author,
        "train_guard": guard,
        "holdout": {"math": math_eval, "code": code, "short": short, "ifeval": instructions},
        "seed": SEED,
        "fit": {
            "branch_cap": CAP,
            "branch_width": 4,
            "first_nonstop_native_ranks": [2, 3, 4, 5],
            "second": "For still-unsolved author prompts with original error, one extra branch per first token uses the highest native second action other than the ordinary greedy action (then fully released).",
            "eligibility": "Greedy original failed; complete full IF branch produces explicit correct answer visibly in the free tail with real EOS; winner minimum forced actions, then native first rank. At least two authors.",
            "matrix": "lm_head.weight",
            "explain": "Rank at most number of fit states; minimal weighted ridge solution for actual successful actions on true bare hidden states and second native behavior if forced. On naturally successful and short-instruction guard states apply zero change via orthogonal projection.",
            "first_target": "Correct successful native action value should exceed strongest other word by 1.5 logits. All other edited rows have zero target on each input. Fixed ridge 0.025 mean diagonal Gram. Cap each row to 12.5% relative Frobenius motion.",
            "matching_placebo": "Fixed signed coordinate permutation only in the changed lm_head rows; per row nearest physical BF16 quadratic displacement to within 0.5%.",
            "gate": "At least two new strict-EOS MATH successes and higher score than anchor and equal-dose. Original successes in genuine strict IFEval, precise short and isolated code stay passed.",
        },
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def representation(model, seqs):
    vecs = []
    hook = model.lm_head.register_forward_pre_hook(lambda _m, x: vecs.append(x[0].detach().float().clone()))
    try:
        with decoder_layer_rope():
            dec = Decoder(model, batch=BATCH, context=CAP + 512, graph=False)
            logits = []
            for j in range(0, len(seqs), BATCH):
                chunk = seqs[j : j + BATCH]
                logits.append(dec.prefill(chunk, list(range(len(chunk)))).float())
            return torch.cat(vecs), torch.cat(logits)
    finally:
        hook.remove()


def native_top(model, seqs, stops, n):
    _, logits = representation(model, seqs)
    logits[:, stops] = -torch.inf
    return logits.topk(n, dim=-1).indices.tolist()


def branch_rollouts(dec, tok, plan, rows, alternatives):
    queue = [(r, r["input_ids"], CAP) for r in rows]
    ids_by_slot = [alternatives.get(r["id"], []) for r in rows]
    lengths = [len(x[1]) for x in queue]
    witness = trial.REF.WitnessTokenizer(tok)
    native_prefill, native_step = dec.prefill, dec.step

    def prefill(seq, slots):
        logits = native_prefill(seq, slots)
        if slots != list(range(len(queue))) or seq != [q[1] for q in queue]:
            raise ValueError("Author rollout changed fixed prompt batch or positions")
        for i, ids in enumerate(ids_by_slot):
            if ids:
                logits[i, ids[0]] = torch.inf
        return logits

    def step(ids, lengths_now):
        out = native_step(ids, lengths_now)
        for i, supplied in enumerate(ids_by_slot):
            pos = lengths_now[i] - lengths[i] + 1
            if 0 < pos < len(supplied):
                out[i] = supplied[pos]
        return out

    dec.prefill, dec.step = prefill, step
    try:
        result = {}
        for row, _, length, end in dec.generate(queue, plan["stops"], witness, lambda *_: False):
            ids = list(witness.ids)
            fixed = alternatives.get(row["id"], [])
            if ids[: len(fixed)] != fixed or len(ids) != length:
                raise ValueError("Forced/nonforced native history did not match the stated intervention")
            tail = tok.decode(ids[len(fixed) :], skip_special_tokens=False)
            value = trial.REF.math.final_rational(tail)
            ok = end == "eos" and value == Fraction(row["gold"])
            result[row["id"]] = {
                "id": row["id"],
                "tokens": ids,
                "forced_tokens": fixed,
                "text": tail,
                "finish": end,
                "success": ok,
                "value": str(value) if value is not None else None,
            }
        return result
    finally:
        del dec.prefill, dec.step


def search(model, rows, plan, tok):
    top = native_top(model, [r["input_ids"] for r in rows], plan["stops"], 5)
    with decoder_layer_rope():
        dec = Decoder(model, batch=BATCH, context=CAP + 512)
        bare = branch_rollouts(dec, tok, plan, rows, {})
        options = [
            [(r["id"], ids[k]) for r, ids in zip(rows, top, strict=True) if not bare[r["id"]]["success"]]
            for k in range(1, 5)
        ]
        first = []
        winner = {}
        for i, branch in enumerate(options, start=2):
            force = {key: [token] for key, token in branch}
            raw = branch_rollouts(dec, tok, plan, rows, force)
            for k in force:
                if raw[k]["success"] and k not in winner:
                    winner[k] = raw[k] | {"rank": i}
            first.append({k: raw[k] for k in force})
            print("native branch rank", i, sum(raw[k]["success"] for k in force), "/", len(force), flush=True)
        second = []
        still_unsolved = {r["id"] for r in rows if not bare[r["id"]]["success"] and r["id"] not in winner}
        unfinished = [r for r in rows if r["id"] in still_unsolved]
        for i, branch in enumerate(options, start=2):
            if not unfinished:
                break
            first_action = dict(branch)
            prefixed = [r["input_ids"] + [first_action[r["id"]]] for r in unfinished]
            next_choices = native_top(model, prefixed, plan["stops"], 2)
            force = {
                r["id"]: [first_action[r["id"]], second2]
                for r, (_, second2) in zip(unfinished, next_choices, strict=True)
            }
            raw = branch_rollouts(dec, tok, plan, rows, force)
            for k in force:
                if raw[k]["success"] and k not in winner:
                    winner[k] = raw[k] | {"rank": i}
            second.append({k: raw[k] for k in force})
            print(
                "native two-step first rank",
                i,
                sum(raw[k]["success"] for k in force),
                "/",
                len(force),
                flush=True,
            )
    return {
        "top5_nonstop": dict(zip((r["id"] for r in rows), top, strict=True)),
        "bare": bare,
        "first": first,
        "second": second,
        "winner": winner,
    }


def reserve_guard(plan, search_record, ordinary):
    guard = []
    for span, results in (
        (plan["train_guard"], {x["id"]: x for x in ordinary}),
        (plan["train_math"], search_record["bare"]),
    ):
        for row in span:
            raw = results[row["id"]]
            if span is plan["train_math"] and not raw["success"]:
                continue
            seq, tail = row["input_ids"], raw["tokens"]
            points = (0, 1, 3, min(8, len(tail)), min(16, len(tail)), min(32, len(tail)))
            guard.extend(seq + tail[:n] for n in sorted(set(x for x in points if x <= len(tail))))
    return guard


def fit(model, plan, discovered, ordinary):
    train_states = []
    target_tokens = []
    for row in plan["train_math"]:
        branch = discovered["winner"].get(row["id"])
        if branch is None:
            continue
        hits = branch["forced_tokens"]
        for j, token in enumerate(hits):
            train_states.append(row["input_ids"] + hits[:j])
            target_tokens.append(token)
    guard = reserve_guard(plan, discovered, ordinary)
    x, logits = representation(model, train_states)
    g, _ = representation(model, guard)
    # Exact real-arithmetic projection on the retained numerical guard span.
    _, singular, vh = torch.linalg.svd(g.double(), full_matrices=False)
    basis = vh[singular > singular[0] * 1e-6].T.contiguous()
    xp = x.double() - (x.double() @ basis) @ basis.T
    gram = xp @ xp.T
    ridge = 0.025 * gram.diag().mean()
    if float(ridge) <= 0:
        raise ValueError("No usable margin feature outside independent anchor guard span")
    tokens = sorted(set(target_tokens))
    selected = torch.tensor(tokens, device=x.device)
    desired = torch.zeros((len(x), len(tokens)), device=x.device, dtype=torch.float64)
    for i, t in enumerate(target_tokens):
        without = logits[i].clone()
        without[t] = -torch.inf
        desired[i, tokens.index(t)] = (without.max() - logits[i, t] + MARGIN).clamp_min(0)
    delta = (
        torch.linalg.solve(gram + torch.eye(len(x), device=x.device, dtype=torch.float64) * ridge, desired).T
        @ xp
    )
    w = model.lm_head.weight
    raw = w[selected]
    norm = raw.float().norm(dim=-1)
    scales = (0.125 * norm / delta.norm(dim=-1).clamp_min(1e-12)).clamp_max(1)
    delta = (delta * scales[:, None]).float()
    exact = (raw.float() + delta).to(raw.dtype)
    rng = torch.Generator(device=x.device).manual_seed(SEED)
    width = w.shape[1]
    permutation = torch.randperm(width, device=x.device, generator=rng)
    signs = torch.randint(0, 2, (width,), device=x.device, generator=rng) * 2 - 1
    dose = {}
    control_rows = []
    for i, t in enumerate(tokens):
        energy = float((exact[i].float() - raw[i].float()).square().sum(dtype=torch.float64))
        if energy > 0:
            e, control, match = trial.long.selection.matched(raw[i], delta[i, permutation] * signs, energy)
        else:
            e, control, match = 0.0, raw[i].clone(), {"relative_error": 0.0}
        control_rows.append(control)
        dose[str(t)] = {
            "candidate": energy,
            "shuffled": e,
            "match": match,
            "relative_cap_factor": float(scales[i]),
        }
    changed = {"candidate": w.detach().cpu().clone(), "shuffled": w.detach().cpu().clone()}
    changed["candidate"][tokens] = exact.cpu()
    changed["shuffled"][tokens] = torch.stack(control_rows).cpu()
    before, after, shuffled = [], [], []
    for i, t in enumerate(target_tokens):
        for stats, replacement in ((before, raw), (after, exact), (shuffled, torch.stack(control_rows))):
            full = logits[i].clone()
            full[selected] = (replacement.double() @ x[i].double()).float()
            val = float(full[t])
            full[t] = -torch.inf
            stats.append(val - float(full.max()))
    guard_motion = (g.float() @ (exact.float() - raw.float()).T).abs()
    info = {
        "target_tokens": target_tokens,
        "edited_token_rows": tokens,
        "ridge": float(ridge),
        "projected_rank": int(torch.linalg.matrix_rank(xp)),
        "guard_rank": int(basis.shape[1]),
        "guard_states": len(g),
        "guard_physical_max_abs_logit_change": float(guard_motion.max()),
        "fitted_training_margins": {"original": before, "candidate": after, "shuffled": shuffled},
        "dose": dose,
    }
    return changed, info


def run(plan):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    direct = trial.read(io.DIRECT_CONFIG)
    scorer = io.prepare_scorer(direct["scorer"], direct["dataset"])
    data = plan["model"]
    tok = Tokenizer.from_file(str(Path(data["path"]) / "tokenizer.json"))
    trial.long.selection.old.verify_weights(data)
    model = trial.prior.load_model(Path(data["path"]), trial.prior.GPU)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Complete IF parameter count mismatch")
    with torch.inference_mode():
        found = search(model, plan["train_math"], plan, tok)
        io.write_json(WORK / "search.json", {"protocol_sha256": io.sha(LOCK), **found})
        preflight = {
            "protocol_sha256": io.sha(LOCK),
            "raw_sha256": io.sha(WORK / "search.json"),
            "bare_pass": sum(x["success"] for x in found["bare"].values()),
            "branch_pass": [
                sum(x["success"] for x in arm.values()) for arm in found["first"] + found["second"]
            ],
            "selected": {
                k: {f: v[f] for f in ("rank", "forced_tokens", "value")} for k, v in found["winner"].items()
            },
            "calibration_prompt_ids": sum(
                len(i["input_ids"]) for d in ("train_math", "train_guard") for i in plan[d]
            ),
        }
        io.write_json(REPORT / "preflight.json", preflight)
        print("branch preflight", preflight, flush=True)
        if len(found["winner"]) < 2:
            return
        ordinary = trial.native(model, tok, plan, plan["train_guard"], "guard", scorer)
        changed, info = fit(model, plan, found, ordinary)
        io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **info})
        print("readout fit", info, flush=True)
        with patch.multiple(trial, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            receipts = {
                a: trial.physical_copy(a, data, {"lm_head.weight": values}, info["dose"])
                for a, values in changed.items()
            }
            arms = {"if_teacher": trial.record("if_teacher", model, tok, plan, scorer)}
            del model
            gc.collect()
            torch.cuda.empty_cache()
            for role, values in changed.items():
                spec = receipts[role]["model"]
                model = trial.prior.load_model(Path(spec["path"]), trial.prior.GPU)
                if sum(p.numel() for p in model.parameters()) != plan["parameters"] or not torch.equal(
                    model.lm_head.weight.detach().cpu(), values
                ):
                    raise ValueError("Reloaded candidate changed BF16 identity or count")
                arms[role] = trial.record(role, model, tok, plan, scorer)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            trial.analyze(
                arms,
                {"fit_sha256": io.sha(REPORT / "fit.json"), "search_raw_sha256": preflight["raw_sha256"]},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    cmd = parser.parse_args().action
    protocol = freeze()
    print("frozen", io.sha(LOCK), flush=True)
    if cmd == "run":
        run(protocol)
