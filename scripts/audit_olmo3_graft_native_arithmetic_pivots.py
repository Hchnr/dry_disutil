"""Audit early teacher-specific arithmetic pivots on an exposed development archive."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from time import monotonic

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo3_native_quotient_transport as quotient
from scripts import olmo3_archive_branch_graft as graft
from scripts import olmo3_verified_math_plan_branch as earlier
from scripts.ifeval_run import sha, verify, write_json


TRIAL, BENCH, PROOF = quotient.TRIAL, quotient.BENCH, quotient.PROOF
REPORT = TRIAL.REPORT / "graft_native_arithmetic_pivots"
WORK = TRIAL.WORK / REPORT.name
LOCK, OUT = REPORT / "protocol.json", REPORT / "result.json"
QUOTA, EARLY_CAP, SCREEN_LIMIT, DOSE_MAX = 20, 384, 256, 3
SOURCE, ARCHIVE = quotient.memo.SOURCE, quotient.memo.ARCHIVE
READ = BENCH.read
ANSWER = re.compile(r"(?im)(?:^\s*(?:final\s+)?answer\s*:|\\boxed\s*\{|</think>)")


def operations(text, require_true):
    normalized = text
    for alias, symbol in PROOF.ALIASES.items():
        normalized = normalized.replace(alias, symbol.ljust(len(alias)))
    cursor = 0
    for line in normalized.splitlines(keepends=True):
        seek = 0
        while match := PROOF.EQUATION.search(line, seek):
            seek = match.start("b")
            if re.match(r"(?:\d|[.,/]\d)", line[match.end("c"):]):
                continue
            try:
                values = [PROOF.number(match[k]) for k in ("a", "b", "c")]
                operator = match["op"]
                exact = PROOF.OPS[operator](*values[:2]) == values[2]
            except (ValueError, ZeroDivisionError):
                continue
            if require_true and not exact:
                continue
            result = {"a": str(values[0]), "b": str(values[1]), "c": str(values[2]), "op": operator, "exact": exact}
            for key in ("op", "c"):
                left, right = (cursor + i for i in match.span(key))
                while left < right and text[left].isspace():
                    left += 1
                if key == "op":
                    alias = next((s for s in PROOF.ALIASES if text.startswith(s, left)), None)
                    if alias is not None:
                        right = left + len(alias)
                result[key + "_span"] = [left, right]
            yield result
        cursor += len(line)


def source_rows(tok, doses, gold):
    text = tok.decode(doses, skip_special_tokens=False)
    equations = list(operations(text, require_true=True))
    return [row for i, row in enumerate(equations) if row["c"] != gold and
            any(row["c"] in (later["a"], later["b"]) and later["c"] != row["c"] for later in equations[i + 1:])]


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    archive = READ(ARCHIVE)
    source = READ(SOURCE)
    verify(ARCHIVE, source["protocol_sha256"])
    if source["role"] != "math31" or archive["cap"] != 1024:
        raise ValueError("Expected the original Math3.1 author-train archive and 1024-token cap")
    spec = READ(graft.MODEL)
    tok_path = Path(spec["path"]) / "tokenizer.json"
    teacher_tok_path = Path(source["model"]["path"]) / "tokenizer.json"
    verify(tok_path, spec["files"]["tokenizer.json"])
    verify(teacher_tok_path, source["model"]["tokenizer_sha256"])
    tok = Tokenizer.from_file(str(tok_path))
    teacher_tok = Tokenizer.from_file(str(teacher_tok_path))
    prior_path = SOURCE.with_name("fixed_masked.json")
    previous = READ(prior_path)
    verify(ARCHIVE, previous["protocol_sha256"])
    previous_by_id = {r["id"]: r for r in previous["rows"]}
    source_by_id = {r["id"]: r for r in source["rows"]}
    old_ids = {q["id"] for q in READ(quotient.LOCK)["cases"]}
    old_ids.update(r["case"]["id"] for r in READ(quotient.memo.LOCK)["supports"])
    old_ids.update(q["id"] for q in READ(TRIAL.LOCK)["support"])
    old_ids.update(q["id"] for q in READ(earlier.LOCK)["math_eval"])
    selected, counts = [], Counter()
    for q in archive["cases"]:
        z = source_by_id[q["id"]]
        p = previous_by_id[q["id"]]
        counts["all"] += 1
        if q["id"] in old_ids:
            counts["earlier_direct_math_trials"] += 1
            continue
        if not z["strict"] or z["finish"] != "eos" or str(z["answer"]) != q["gold"]:
            continue
        counts["math31_strict"] += 1
        if any(t.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for t in (tok, teacher_tok)):
            raise ValueError(f"Prompt identity changed for {q['id']}")
        if any(t.decode(z["tokens"], skip_special_tokens=False) != z["text"] for t in (tok, teacher_tok)):
            raise ValueError(f"Archived native teacher bytes changed for {q['id']}")
        answer_text = z["text"].rsplit("</think>", 1)[-1]
        reparsed = TRIAL.MATH.final_rational(answer_text)
        if reparsed is None:
            reparsed = TRIAL.MATH.rational(answer_text)
        if reparsed is None or str(reparsed) != q["gold"]:
            counts["scorer_disagreement"] += 1
            continue
        marks = source_rows(tok, z["tokens"], q["gold"])
        if not marks:
            continue
        counts["verified_intermediate"] += 1
        risk = 0 if p["finish"] == "eos" and not p["exact"] else 1 if not p["strict"] else 2
        counts[f"risk_{risk}"] += 1
        case = {k: q[k] for k in ("id", "gold", "input_ids")}
        selected.append((risk, -len(marks), sha256(f"graft-arithmetic-pivots-v1/{q['id']}".encode()).digest(),
                         case | {"risk_tier": risk, "teacher_tokens": len(z["tokens"]), "teacher_relations": len(marks)}))
    cases = [r[-1] for r in sorted(selected, key=lambda r: r[:3])[:QUOTA]]
    if len(cases) < 12:
        raise ValueError(f"Only {len(cases)} exact author-train cases: {dict(counts)}")
    dependencies = (Path(__file__), ARCHIVE, SOURCE, prior_path, graft.MODEL, tok_path, teacher_tok_path, quotient.LOCK,
                    quotient.memo.LOCK, TRIAL.LOCK, earlier.LOCK, Path(PROOF.__file__), Path(PROOF.action.__file__),
                    Path(TRIAL.__file__), Path(TRIAL.MATH.__file__))
    plan = {"pins": {str(p): sha(p) for p in dependencies}, "cohort": counts, "cases": cases, "gpu": 3,
            "role": graft.ROLE, "teacher_role": source["role"], "teacher_original_batch": archive["batch"],
            "parameters": spec["parameters"], "cap": archive["cap"], "stops": archive["stops"], "early_cap": EARLY_CAP,
            "max_offset": SCREEN_LIMIT, "max_forced_tokens": DOSE_MAX, "max_forks_per_case": 1,
            "selection": {"max_rank": 8}, "required_distinct_teacher_only_strict": 2,
            "fixed_56_opened": False, "fixed_48_32_opened": False,
            "scope": "Only the older Math3.1 verified author-train archive. Enrich for EOS-wrong or capped outcomes "
                     "from the earlier fixed-masked predecessor, not from the compressed-graft recipient. Use its exact "
                     "original train prompts and 1024-token cap. Audit the same receiver prefix at 384. Choose the "
                     "earliest exact token-window arithmetic contrast before step 256 only when the receiver failed "
                     "at 1024 and the donor computed a verified non-final value reused in another verified equation. "
                     "Match identical literal operands. Change incorrect arithmetic result or alternate operator only. "
                     "Run exact native branch, equal-token nearest corrupt foil and teacher branch from the same cache. "
                     "No forced answer, reasoning tag, or EOS. Two strict teacher-only rescues are required before "
                     "contemplating physical writeback."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("frozen", len(cases), dict(counts), sha(LOCK), flush=True)
    return plan


def text_offsets(tok, tokens):
    return {len(tok.decode(tokens[:i], skip_special_tokens=False)): i for i in range(len(tokens) + 1)}


def literal_window(tok, offsets, tokens, span):
    if any(pos not in offsets for pos in span):
        return None
    start, end = (offsets[pos] for pos in span)
    block = tokens[start:end]
    if not 1 <= len(block) <= DOSE_MAX:
        return None
    return start, block


def foil_block(tok, source_text, teacher, native, kind):
    if kind == "c":
        if re.fullmatch(r"[0-9]+", source_text) is None:
            return None
        variants = [source_text[:-1] + str((int(source_text[-1]) + j) % 10) for j in range(1, 10)]
    else:
        variants = ["+", "-", "*", "/"]
    for variant in variants:
        candidate = tok.encode(variant, add_special_tokens=False).ids
        if candidate not in (teacher, native) and len(candidate) == len(teacher):
            return candidate
    return None


def proposals(tok, q, teacher_tokens, native_tokens, plan):
    teacher = source_rows(tok, teacher_tokens, q["gold"])
    native_text = tok.decode(native_tokens, skip_special_tokens=False)
    source_text = tok.decode(teacher_tokens, skip_special_tokens=False)
    native = list(operations(native_text, require_true=False))
    choices, counts = [], Counter()
    offsets = None
    for base in native:
        for exact in teacher:
            if (base["a"], base["b"]) != (exact["a"], exact["b"]) or base["c"] == exact["c"]:
                continue
            if base["op"] == exact["op"] and not base["exact"]:
                kind = "c"
            elif base["op"] != exact["op"] and base["exact"]:
                kind = "op"
            else:
                continue
            counts["same_operand_" + kind] += 1
            left, _ = base[kind + "_span"]
            if ANSWER.search(native_text[:left]):
                counts["rendered_answer_or_think_before_window"] += 1
                continue
            if offsets is None:
                offsets = text_offsets(tok, native_tokens), text_offsets(tok, teacher_tokens)
            base_window = literal_window(tok, offsets[0], native_tokens, base[kind + "_span"])
            target_window = literal_window(tok, offsets[1], teacher_tokens, exact[kind + "_span"])
            if base_window is None or target_window is None:
                counts["nonaligned_token_window"] += 1
                continue
            start, orig = base_window
            _, target = target_window
            if not 0 < start < plan["max_offset"] or len(orig) != len(target) or orig == target:
                counts["position_or_equal_dose_rejected"] += 1
                continue
            ta, tb = exact[kind + "_span"]
            control = foil_block(tok, source_text[ta:tb], target, orig, kind)
            if control is None or set(orig + target + control) & set(plan["stops"]):
                counts["no_clean_foil"] += 1
                continue
            # Exact re-rendering prevents a BPE boundary from silently modifying surrounding formatting.
            a, b = base[kind + "_span"]
            if any(tok.decode(native_tokens[:start] + seq + native_tokens[start + len(orig):],
                              skip_special_tokens=False) != native_text[:a] +
                   tok.decode(seq, skip_special_tokens=False) + native_text[b:] for seq in (orig, target, control)):
                counts["rerender_mismatch"] += 1
                continue
            choices.append({"offset": start, "kind": kind, "native": orig, "teacher": target, "foil": control,
                            "student_relation": base, "teacher_relation": exact})
    order = sorted(choices, key=lambda e: (e["offset"], e["kind"], e["teacher"]))
    return order[:plan["max_forks_per_case"]], counts


def all_tokens(result):
    return result["tokens"] + ([] if result["terminal"] is None else [result["terminal"]])


def status(result):
    stop = "eos" if result["terminal"] is not None else "cap"
    value = "correct" if result["correct"] else "wrong" if result["answer"] is not None else "unparsed"
    return stop + "_" + value


def brief(result):
    return {"strict": result["strict"], "correct": result["correct"], "answer": result["answer"],
            "terminal": result["terminal"], "tokens": len(all_tokens(result)), "status": status(result)}


def exact_step(step, q, prefix, limit):
    state = step(q["input_ids"])
    for token in prefix:
        if int(state.logits[0, -1].argmax()) != token or token in limit:
            raise ValueError(f"Native recipient prefix did not replay on {q['id']}")
        state = step([token], state.past_key_values)
    return state


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK, READ(OUT)["protocol_sha256"])
        return
    spec = READ(graft.MODEL)
    source = {r["id"]: r for r in READ(SOURCE)["rows"]}
    recorded = []
    started = monotonic()
    with graft.prior.gpu_lease(plan["gpu"]) as device:
        net, tok = graft.prior.model({"models": {plan["role"]: spec}}, plan["role"], device)
        if sum(p.numel() for p in net.parameters()) != plan["parameters"]:
            raise ValueError("Recipient parameters differ from the frozen physical model")
        with PROOF.action.steppable(net) as step:
            for q in plan["cases"]:
                base, _, _ = PROOF.action.greedy_trace(step, tok, q, plan)
                short = TRIAL.score(tok, q, all_tokens(base)[:plan["early_cap"]])
                teacher = source[q["id"]]
                options, match = proposals(tok, q, teacher["tokens"], base["tokens"], plan) if not base["strict"] else ([], {})
                row = {"id": q["id"], "risk_tier": q["risk_tier"], "native": base, "native_384": short,
                       "match_counts": match, "forks": []}
                for option in options:
                    prefix = base["tokens"][:option["offset"]]
                    state = exact_step(step, q, prefix, plan["stops"])
                    results = {}
                    for arm in ("native", "teacher", "foil"):
                        answer, actions, _ = PROOF.branch_rollout(step, tok, q, plan, state, prefix, option[arm])
                        results[arm] = {"result": answer, "actions": actions}
                    replay = all_tokens(results["native"]["result"]) == all_tokens(base)
                    strict = replay and results["teacher"]["result"]["strict"] and not results["foil"]["result"]["strict"]
                    row["forks"].append({"option": option, "arms": results, "native_exact": replay,
                                         "teacher_only_strict": strict})
                recorded.append(row)
                write_json(WORK / "partial.json", {"protocol_sha256": sha(LOCK), "rows": recorded})
                print(q["id"], status(base), len(all_tokens(base)), len(options), round(monotonic() - started, 1), flush=True)
    raw = WORK / "trajectories.json"
    write_json(raw, {"protocol_sha256": sha(LOCK), "rows": recorded})
    wins = [r["id"] for r in recorded if any(f["teacher_only_strict"] for f in r["forks"])]
    counters = Counter()
    for row in recorded:
        counters.update(row["match_counts"])
    report = {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw), "cases": len(recorded),
              "native_1024": Counter(status(r["native"]) for r in recorded),
              "native_384": Counter(status(r["native_384"]) for r in recorded),
              "true_late_strict": [r["id"] for r in recorded if r["native"]["strict"] and not r["native_384"]["strict"]],
              "teacher_only_strict": wins, "physical_gate": len(wins) >= plan["required_distinct_teacher_only_strict"],
              "total_native_generated_tokens_including_eos": sum(len(all_tokens(r["native"])) for r in recorded),
              "matches": counters, "fixed_56_opened": False, "fixed_48_32_opened": False,
              "rows": [{"id": r["id"], "risk_tier": r["risk_tier"], "native_384": brief(r["native_384"]),
                        "native_1024": brief(r["native"]), "matches": r["match_counts"],
                        "forks": [{"option": f["option"], "native_exact": f["native_exact"],
                                   "teacher_only_strict": f["teacher_only_strict"],
                                   "arms": {k: {"score": brief(v["result"]), "actions": v["actions"]}
                                            for k,v in f["arms"].items()}} for f in r["forks"]]}
                       for r in recorded]}
    write_json(OUT, report)
    print("final", report["native_1024"], report["native_384"], dict(counters), wins, sha(OUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "run":
        run(plan)
