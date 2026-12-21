"""Test value-free native answer-entry cues on a cached completed arithmetic proof."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import re
from time import monotonic

import torch
from tokenizers import Tokenizer

from scripts import report_olmo3_graft_native_arithmetic_pivots as predecessor
from scripts.ifeval_run import sha, verify, write_json


PILOT = predecessor.pilot
REPORT = PILOT.REPORT / "late_native_answer_transition"
WORK = PILOT.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
CLAUSE = re.compile(
    r"(?i)\b(?:so[ ,]+|thus[ ,]+|therefore[ ,]+)?the (?:final )?answer (?:is|should be)"
    r"|(?im:^\s*(?:final )?answer:)"
)
AFTER = re.compile(r"\s*\$?([+-]?[\d,]+(?:\.\d+)?)")
NATURAL_END = re.compile(r"[. \t\n\r]*\Z")


def equations(tok, tokens):
    text = tok.decode(tokens, skip_special_tokens=False)
    rows = [(tuple(r[k] for k in ("a", "op", "b", "c")), r["c_span"][1])
            for r in PILOT.operations(text, require_true=True)]
    return text, rows


def boundary(tok, tokens, text, end):
    expected = text[:end]
    for count in range(1, len(tokens) + 1):
        visible = tok.decode(tokens[:count], skip_special_tokens=False)
        if visible.startswith(expected):
            return count
    raise ValueError("Valid equation has no exact native tokenizer prefix")


def donor_transition(tok, row, relations, gold):
    text, results = equations(tok, row["tokens"])
    for m in CLAUSE.finditer(text):
        follow = AFTER.match(text, m.end())
        if follow is None:
            continue
        value = PILOT.TRIAL.MATH.rational(follow[1])
        if value is None or str(value) != gold:
            continue
        matching = [end for proof, end in results if proof in relations and end <= m.start()]
        if not matching:
            continue
        start = boundary(tok, row["tokens"], text, m.start())
        proof_end = boundary(tok, row["tokens"], text, max(matching))
        tail = len(row["tokens"]) - start
        if start - proof_end > 128 or tail > 72:
            continue
        if any(end > m.end() for _, end in results):
            continue
        return {"clause": m[0].strip(), "source_proof_to_clause_tokens": start - proof_end,
                "source_clause_to_eos_excluding_terminal": tail}
    return None


def packaged_controls(tok, clause, stops):
    def encode(surface):
        return tok.encode(surface, add_special_tokens=False).ids

    def swap(word):
        return re.sub(r"(?i)\banswer\b", lambda m: word.capitalize() if m[0][0].isupper() else word, clause)

    base = "\n\n" + clause
    target = encode(base)
    if not 2 <= len(target) <= 10 or set(target) & set(stops):
        return None
    variants = {"donor": (base, target)}
    for role, words in (("equivalent", ("result", "solution", "conclusion")),
                        ("continuation", ("calculation", "computation", "expression", "check", "equation"))):
        for word in words:
            surface = "\n\n" + swap(word)
            tokens = encode(surface)
            if len(tokens) == len(target) and not set(tokens) & set(stops) and all(
                    tokens != prev[1] for prev in variants.values()):
                variants[role] = (surface, tokens)
                break
    if len(variants) != 3:
        return None
    if any(tok.decode(tokens, skip_special_tokens=False) != text or re.search(r"[\d<>\\]", text)
           for text, tokens in variants.values()):
        return None
    return {k: {"text": text, "tokens": tokens} for k, (text, tokens) in variants.items()}


def freeze():
    if LOCK.exists():
        plan = PILOT.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    previous = PILOT.freeze()
    old = PILOT.READ(predecessor.OUTPUT)
    for path, digest in old["pins"].items():
        verify(Path(path), digest)
    spec = PILOT.READ(PILOT.graft.MODEL)
    tok_path = Path(spec["path"]) / "tokenizer.json"
    verify(tok_path, spec["files"]["tokenizer.json"])
    tok = Tokenizer.from_file(str(tok_path))
    sources = {row["id"]: row for row in PILOT.READ(PILOT.SOURCE)["rows"]}
    cases = {q["id"]: q for q in previous["cases"]}
    tapes = {r["id"]: r["native"]
             for leaf in ("gpu3_12_sealed.json", "gpu2_shard/trajectories.json")
             for r in PILOT.READ(PILOT.WORK / leaf)["rows"]}
    admitted, exclusions = [], {}
    for measured in old["rows"]:
        gold_eqs = {tuple(eq) for eq in measured["shared_verified_calculations"]["1024"]["shared_verified_gold_equations"]}
        if measured["native_1024"]["strict"] or not gold_eqs:
            continue
        case = cases[measured["id"]]
        source = sources[case["id"]]
        if not source["strict"] or source["finish"] != "eos" or str(source["answer"]) != case["gold"]:
            raise ValueError("Source strict receipt has changed")
        phrase = donor_transition(tok, source, gold_eqs, case["gold"])
        if phrase is None:
            exclusions[case["id"]] = "no source transition from shared exact gold equality within the terminal evidence window"
            continue
        variants = packaged_controls(tok, phrase["clause"], previous["stops"])
        if variants is None:
            exclusions[case["id"]] = "no equal-dose controls with identical paragraph and clause syntax"
            continue
        archived = tapes[case["id"]]
        text, results = equations(tok, archived["tokens"])
        end = min(end for proof, end in results if proof in gold_eqs)
        late = boundary(tok, archived["tokens"], text, end)
        if not NATURAL_END.fullmatch(tok.decode(archived["tokens"][:late], skip_special_tokens=False)[end:]):
            exclusions[case["id"]] = "gold equation ends inside a content token without clean release"
            continue
        if previous["cap"] - late < 64:
            exclusions[case["id"]] = "less than 64 release tokens"
            continue
        intermediate = {tuple(eq) for eq in measured["shared_verified_calculations"]["1024"]["shared_verified_intermediates"]}
        early = [boundary(tok, archived["tokens"], text, pos) for proof, pos in results
                 if proof in intermediate and pos < end]
        early = max((pos for pos in early if pos <= late - 64), default=None)
        admitted.append({**case, "gpu": measured["gpu"], "gold_offset": late, "early_offset": early,
                         "source": phrase, "variants": variants, "archived": archived, "shared_gold": sorted(gold_eqs)})
    inputs = {Path(__file__), predecessor.OUTPUT, PILOT.LOCK, PILOT.SOURCE, tok_path, PILOT.graft.MODEL,
              Path(PILOT.__file__), Path(predecessor.__file__), Path(PILOT.PROOF.__file__),
              Path(PILOT.TRIAL.__file__), Path(PILOT.PROOF.action.__file__)}
    inputs.update(Path(p) for p in old["pins"])
    plan = {"pins": {str(p): sha(p) for p in sorted(inputs)}, "cases": admitted, "exclusions": exclusions,
            "cap": previous["cap"], "stops": previous["stops"], "role": previous["role"],
            "parameters": previous["parameters"], "source_match_window": 128, "source_eos_window": 72,
            "minimum_release_budget": 64, "independent_opened": False, "new_teacher_rollouts": 0,
            "minimum_distinct_teacher_only_strict": 2,
            "policy": "From frozen native receiver output, require caps with a valid gold equation matching an "
                      "already strict native Math3.1 trajectory. At the receiver's first such boundary keep its "
                      "own cache and correct arithmetic. Free completion begins after no-value/no-tag/no-EOS "
                      "teacher wording with common paragraph layout, compared to same length answer synonym "
                      "and continuation wording. Score released model tokens alone. Try teacher wording at the "
                      "latest shared nonfinal equation at least 64 tokens earlier only if the late donor obtains "
                      "a strict completion and a registered earlier boundary exists. The same recipient must "
                      "exactly replay its saved native whole path on its original device. A writeback needs "
                      "two distinct donor-only strict math wins that fail the early timing control when available."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("frozen", sha(LOCK), [(q["id"], q["gpu"], q["gold_offset"], q["early_offset"], q["source"])
                             for q in admitted], exclusions, flush=True)
    return plan


def release_score(tok, q, result, offset):
    own_tokens = result["tokens"][offset:]
    text = tok.decode(own_tokens, skip_special_tokens=False).rsplit("</think>", 1)[-1]
    scorer = PILOT.TRIAL.MATH
    value = scorer.final_rational(text)
    if value is None:
        value = scorer.rational(text)
    correct = value is not None and str(value) == q["gold"]
    return {"answer": None if value is None else str(value), "strict": correct and result["terminal"] is not None,
            "terminal": result["terminal"], "own_tokens": len(own_tokens) + (result["terminal"] is not None)}


def roll(step, tok, q, plan, state, offset, injected):
    prefix = q["archived"]["tokens"][:offset]
    cache = deepcopy(state.past_key_values)
    result = list(prefix)
    decisions = []
    for token in injected:
        logits = state.logits[0, -1].float()
        decisions.append({"token": token, "greedy": int(logits.argmax()), "gap": float(logits.max() - logits[token])})
        result.append(token)
        state = step([token], cache)
        cache = state.past_key_values
    while len(result) < plan["cap"]:
        logits = state.logits[0, -1]
        token = int(logits.argmax())
        result.append(token)
        if token in plan["stops"] or len(result) == plan["cap"]:
            break
        state = step([token], cache)
        cache = state.past_key_values
    graded = PILOT.TRIAL.score(tok, q, result)
    return {"raw": graded, "decisions": decisions, "release": release_score(tok, q, graded, offset + len(injected))}


@torch.inference_mode()
def run(plan, gpu):
    output = REPORT / f"gpu{gpu}.json"
    if output.exists():
        verify(LOCK, PILOT.READ(output)["protocol_sha256"])
        return
    cases = [case for case in plan["cases"] if case["gpu"] == gpu]
    if not cases:
        print("no eligible cases on", gpu, flush=True)
        return
    spec = PILOT.READ(PILOT.graft.MODEL)
    observed = []
    started = monotonic()
    with PILOT.graft.prior.gpu_lease(gpu) as device:
        net, tok = PILOT.graft.prior.model({"models": {plan["role"]: spec}}, plan["role"], device)
        if sum(x.numel() for x in net.parameters()) != plan["parameters"]:
            raise ValueError("Unexpected compressed graft parameters")
        with PILOT.PROOF.action.steppable(net) as step:
            for q in cases:
                offset = q["gold_offset"]
                native_prefix = q["archived"]["tokens"]
                state = step(q["input_ids"])
                early_state, replay_error = None, None
                for index, token in enumerate(native_prefix[:offset]):
                    if index == q["early_offset"]:
                        early_state = deepcopy(state)
                    greedy = int(state.logits[0, -1].argmax())
                    if greedy != token:
                        replay_error = {"offset": index, "expected": token, "actual": greedy}
                        break
                    state = step([token], state.past_key_values)
                if replay_error is not None:
                    observed.append({"id": q["id"], "prefix_replay_error": replay_error})
                    continue
                native = roll(step, tok, q, plan, state, offset, [])
                exact = PILOT.all_tokens(native["raw"]) == PILOT.all_tokens(q["archived"])
                arms = {"native": native}
                if exact:
                    for name, variant in q["variants"].items():
                        arms[name] = roll(step, tok, q, plan, state, offset, variant["tokens"])
                    if arms["donor"]["release"]["strict"] and early_state is not None:
                        arms["donor_early"] = roll(step, tok, q, plan, early_state, q["early_offset"],
                                                  q["variants"]["donor"]["tokens"])
                observed.append({"id": q["id"], "exact": exact, "arms": arms})
                print(q["id"], gpu, exact, {k: v["release"] for k, v in arms.items()},
                      round(monotonic() - started, 1), flush=True)
                write_json(WORK / f"gpu{gpu}_partial.json", {"protocol_sha256": sha(LOCK), "rows": observed})
    raw = WORK / f"gpu{gpu}_raw.json"
    write_json(raw, {"protocol_sha256": sha(LOCK), "rows": observed})
    details = []
    for row in observed:
        if "arms" not in row:
            details.append(row)
            continue
        details.append(row | {"arms": {
            name: {"original_scorer": PILOT.brief(arm["raw"]), "release_scorer": arm["release"], "decisions": arm["decisions"]}
            for name, arm in row["arms"].items()}})
    write_json(output, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw), "gpu": gpu, "rows": details})


def summary(plan):
    rows, pins = [], {}
    for gpu in sorted({case["gpu"] for case in plan["cases"]}):
        tape = REPORT / f"gpu{gpu}.json"
        source = PILOT.READ(tape)
        verify(LOCK, source["protocol_sha256"])
        verify(WORK / f"gpu{gpu}_raw.json", source["raw_sha256"])
        pins[str(tape)] = sha(tape)
        if [q["id"] for q in plan["cases"] if q["gpu"] == gpu] != [r["id"] for r in source["rows"]]:
            raise ValueError("Inconsistent shard coverage")
        rows.extend(source["rows"])
    totals, specific = Counter(), []
    for row in rows:
        totals["case_count"] += 1
        if not row.get("exact"):
            continue
        totals["exact"] += 1
        arms = row["arms"]
        for k,v in arms.items():
            totals[k + "_run"] += 1
            totals[k + "_strict"] += v["release_scorer"]["strict"]
        if (arms["donor"]["release_scorer"]["strict"] and not any(
                arms[k]["release_scorer"]["strict"] for k in ("native", "equivalent", "continuation"))
                and not arms.get("donor_early", {}).get("release_scorer", {}).get("strict", False)):
            specific.append(row["id"])
    path = REPORT / "paired.json"
    if path.exists():
        verify(LOCK, PILOT.READ(path)["protocol_sha256"])
        return
    write_json(path, {"protocol_sha256": sha(LOCK), "pins": pins, "totals": totals, "teacher_only": specific,
                      "gated_for_physical": len(specific) >= plan["minimum_distinct_teacher_only_strict"], "rows": rows,
                      "archive_exclusions": plan["exclusions"], "independent_opened": False})
    print(dict(totals), specific, sha(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "summary"))
    parser.add_argument("--gpu", type=int, choices=(2, 3), default=3)
    args = parser.parse_args()
    config = freeze()
    if args.stage == "run":
        run(config, args.gpu)
    elif args.stage == "summary":
        summary(config)
