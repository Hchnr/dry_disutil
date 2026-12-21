"""Probe teacher-selected decisions on the dense receiver's actual history."""

import argparse
import gc
import hashlib
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_fusion_hard_math as math_scoring
from scripts import olmo31_action_advantage_gate as baseline
from scripts import olmo31_expert_branch_writeback as experts
from scripts import olmo31_reachable_fork_merge as source

io, trial = baseline.io, baseline.trial
REPORT = baseline.REPORT.parent / "semantic_family_forks"
WORK = baseline.WORK.parent / "olmo31_semantic_family_forks"
LOCK = REPORT / "protocol.json"
ROOT = REPORT.parents[3]
MATH = ROOT / "rational_branch_scout/protocol.json"
CODE = ROOT / "branch_transport_extension/protocol.json"
CODE_POOL = ROOT.parent / "boundary_rounding/protected_qk/output_swap/branch_supervision_expansion/cohorts.json"
ARITHMETIC = re.compile(r"[0-9+*/=<>−×÷]|\\(?:frac|cdot|times|sqrt|pm)|(?<!\w)-(?!\w)")
CONTROL = re.compile(r"\b(?:if|elif|else|for|while|return|break|continue)\b|[<>=!%+*/-]")
CONTENT = re.compile(r"[A-Za-z0-9+/*=<>%−×÷_-]")
UNSAFE = re.compile(r"\b(?:password|encrypt|decrypt|cipher|hack(?:ing)?|exploit|malware|injection|weapon|virus)\b", re.I)
MAX_GAP = 4.0
MATCH = 0.75
TEACHER = 0.25


def salt(key):
    return hashlib.sha256(f"semantic-family-forks/v1/{key}".encode()).digest()


def strict(domain, row):
    outcome = row.get("verdict") == "pass" if "verdict" in row else row.get("pass", row.get("strict"))
    return bool(outcome and row["finish"] == "eos")


def archived_index(path, lock):
    raw = trial.read(path)
    io.verify(lock, raw["protocol_sha256"])
    return {item["id"]: item for item in raw["rows"]}


def build_math():
    s = baseline.WORK.parent / "olmo31_rational_branch_scout"
    paths = [s / f"{r}.json" for r in ("fixed_masked", "math31")]
    anchor, donor = (archived_index(f, MATH) for f in paths)
    queue = []
    for row in trial.read(MATH)["cases"]:
        key = row["id"]
        if key == "math-train-algebra-0275" or strict("math", anchor[key]):
            continue
        role = "math31" if strict("math", donor[key]) else None
        queue.append(row | {"donor": role, "need_code_teacher_screen": role is None})
    queue.sort(key=lambda q: (q["donor"] is None, q["level"], len(q["input_ids"]), salt(q["id"])))
    return queue[:16], paths


def build_code(tok):
    ext = trial.read(CODE)
    store = baseline.WORK.parent / "olmo31_fusion_branch_transport_extension"
    extra = CODE.parent / "math_teacher_rescue/protocol.json"
    paths = [store / "fusion.json", store / "code.json", store / "math_teacher_rescue/math.json"]
    receiver, code, math = (archived_index(f, p) for f, p in zip(paths, (CODE, CODE, extra), strict=True))
    cohort = trial.read(CODE_POOL)
    source_ids = set(ext["ids"])
    valid = {r["id"]: r for r in cohort["fit"] if r["id"] in source_ids}
    blocked = {r["id"] for k in ("dev", "blind") for r in cohort[k]}
    if blocked & valid.keys() or set(valid) != source_ids:
        raise ValueError("Author program fit source does not match archived manifest")
    supported = {"math31": [], "code31": []}
    for key, row in valid.items():
        if receiver[key]["verdict"] == "pass" or UNSAFE.search(row["question"]) or len(row["tests"]) < 4:
            continue
        role = next((r for r, raw in (("math31", math), ("code31", code)) if key in raw and strict("code", raw[key])), None)
        if role is None:
            continue
        supported[role].append(row | {"donor": role})
    queue = []
    for role, rows in supported.items():
        budget = 5 if role == "math31" else 16
        queue += sorted(rows, key=lambda q: salt(q["id"]))[:budget]
    for q in queue:
        if check(q["reference"], q["tests"]) != "pass":
            raise ValueError(f"Safe author reference failed frozen tests: {q['id']}")
        q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
        if ext["row_prompt_hashes"][q["id"]] != hashlib.sha256(q["prompt"].encode()).hexdigest():
            raise ValueError(f"Changed author prompt in archived training pool: {q['id']}")
    return queue, paths + [extra]


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        for f, digest in p["pins"].items():
            io.verify(Path(f), digest)
        return p
    p = trial.read(source.LOCK)
    models = {r: p["models"][r] for r in ("fixed_masked", "code31", "math31")}
    tokenizer_files = {r: Path(m["path"]) / "tokenizer.json" for r, m in models.items()}
    tokenizers = {r: Tokenizer.from_file(str(path)) for r, path in tokenizer_files.items()}
    tok = tokenizers["fixed_masked"]
    math, math_paths = build_math()
    code, code_paths = build_code(tok)
    guards = p["guard"]
    for domain, rows in (("math", math), ("code", code)):
        guard_set = {tuple(q["input_ids"]) for q in guards[domain]}
        if guard_set & {tuple(q["input_ids"]) for q in rows}:
            raise ValueError("A known successful hard guard overlaps fit-side construction")
        for q in rows + guards[domain]:
            if any(reader.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for reader in tokenizers.values()):
                raise ValueError(f"Nonidentical specialist token coordinates {domain}/{q['id']}")
    paths = {Path(__file__), Path(baseline.__file__), Path(experts.__file__), Path(math_scoring.__file__), source.LOCK,
             MATH, CODE, CODE_POOL, *math_paths, *code_paths, *tokenizer_files.values(),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/_isolated_python.py"),
             *(Path(m["receipt"]) for m in models.values())}
    plan = {
        "pins": {str(f): io.sha(f) for f in sorted(paths)}, "models": models, "parameters": p["parameters"],
        "stops": p["stops"], "source_rows": {"math": math, "code": code}, "guard": guards,
        "source": "Author-source split only. Code archive true pass+EOS screens specialist successes before actual reruns. Math archive complete Math3.1 strict wins minus the known 0275 purely format case, plus up to 15 archive paired misses for a complete Code3.1 screen in the same inference as the other arms. No prior blind IDs.",
        "families": {
            "math": "Start/restart next substantive calculation before a declared answer. Observe token after line break or in a line with actual arithmetic already underway. The chosen action must contain substantive content. Do not use natural teacher's first divergence condition, punctuation or submitted final values.",
            "code": "Entering a statement or making a control/return decision after the fixed function signature. The chosen action must contain substantive content. Execute only inside the isolated author test evaluator. Teacher cannot provide a whole correct prefix."},
        "search": "For each source or hard guard, max 24 fixed phase positions in the actual receiver output, two highest teacher advantages shortlisted on the same prefix. Real native Flash top-4 within 4 logits validates each shortlist. One matched control from the native top-4 beyond the original winner and teacher action, receiver gap difference at most .75 and teacher margin below .25, substantive action. All arms share true cache, alter one token only, then complete freely. A full teacher genuine natural success is mandatory for use as a source, never for hard guards.",
        "gate": "At least two distinct previously failed source items per domain succeed strictly in a directed arm and fail in its same-prefix sham, at least two different original-to-proposed token pairs per domain, and every original ten hard guards preserves strict success under the diagnostic rule. Formal blind remains unopened until these and a BF16 physical author check pass. Author results do not count as independent outcomes.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def phase_positions(domain, ids, decoder):
    selected = []
    lower, upper = (12, 540) if domain == "math" else (0, 240)
    for j in range(lower, min(len(ids), upper)):
        if domain == "math":
            before = decoder(ids[max(0, j - 24):j])
            line = before.rsplit("\n", 1)[-1]
            if math_scoring.DECLARATION.search(before) or not (ARITHMETIC.search(line) or not line.strip()):
                continue
        else:
            before = decoder(ids[max(0, j - 20):j])
            line = before.rsplit("\n", 1)[-1]
            if line.lstrip().startswith("#") or (line.strip() and not CONTROL.search(line)):
                continue
        selected.append(j)
    if len(selected) > 24:
        return [selected[i * (len(selected) - 1) // 23] for i in range(24)]
    return selected


def substantive(tokenizer, word, stop):
    return word < stop and CONTENT.search(tokenizer.decode([word], skip_special_tokens=False)) is not None


@torch.inference_mode()
def prefix_preferences(model, rows, generated, positions):
    """Full unchanged prefix forward at each marked position, used to rank a small shortlist."""
    values = {}
    with olmo_layer_rope(model):
        for row in rows:
            key = row["id"]
            slots = positions[key]
            if not slots:
                continue
            prompt = row["input_ids"]
            sequence = torch.tensor([prompt + generated[key]["tokens"][:max(slots)]], device=model.device)
            hidden = model.model(input_ids=sequence, use_cache=False).last_hidden_state[0]
            include = torch.as_tensor([len(prompt) - 1 + j for j in slots], device=model.device)
            values[key] = model.lm_head(hidden[include]).cpu().float()
    return values


def nominate(rows, roles, original, positions, receiver, teachers, tokenizer, stop, domain):
    result = {}
    for q in rows:
        key = q["id"]
        role = roles.get(key)
        if role is None or key not in receiver:
            continue
        a, t = receiver[key], teachers[role][key]
        opportunities = []
        for i, j in enumerate(positions[key]):
            winner = original[key]["tokens"][j]
            if int(a[i].argmax()) != winner:
                continue
            for token in a[i].topk(4).indices.tolist():
                gain = float(t[i, token] - t[i, winner])
                gap = float(a[i, winner] - a[i, token])
                if token == winner or gain < TEACHER or gap > MAX_GAP or not substantive(tokenizer, token, stop):
                    continue
                prefix = tokenizer.decode(original[key]["tokens"][:j] + [token], skip_special_tokens=False)
                if domain == "math" and math_scoring.DECLARATION.search(prefix[-160:]):
                    continue
                if baseline.native.external.correct(domain, q, prefix)[0]:
                    continue
                opportunities.append({"index": j, "alternative": token, "winner": winner, "role": role, "score": gain,
                                      "receiver_shortlist_gap": gap})
        ranked = sorted(opportunities, key=lambda a: (-a["score"], a["receiver_shortlist_gap"], a["index"], a["alternative"]))
        selected = []
        for item in ranked:
            if any(item["index"] == z["index"] for z in selected):
                continue
            item["teacher_row"] = positions[key].index(item["index"])
            selected.append(item)
            if len(selected) == 2:
                break
        result[key] = selected
    return result


def matched(candidate, row, teacher, tok, stop):
    original_word = candidate["winner"]
    token = candidate["alternative"]
    observed = row.float().cpu()
    if int(observed.argmax()) != original_word or token not in observed.topk(4).indices.tolist():
        return None, "native_position_or_top4_disagrees_with_screen"
    gap = float(observed[original_word] - observed[token])
    if gap > MAX_GAP:
        return None, "outside_native_margin"
    options = []
    for word in observed.topk(4).indices.tolist():
        if word in (original_word, token) or not substantive(tok, word, stop):
            continue
        t_gain = float(teacher[word] - teacher[original_word])
        diff = abs(float(observed[original_word] - observed[word]) - gap)
        if diff <= MATCH and t_gain < TEACHER:
            options.append((diff, t_gain, word))
    if not options:
        return None, "no_substantive_margin_matched_sham"
    return min(options), None


def compare(model, tok, plan, domain, rows, original, candidates, teachers):
    all_arms, stats = {}, []
    for attempt in range(2):
        probe = {key: choices[attempt] for key, choices in candidates.items() if len(choices) > attempt}
        if not probe:
            continue
        replay, observed, _ = baseline.trace(model, tok, plan, domain, rows, probe)
        if any(not baseline.same(row, original[key]) for key, row in replay.items()):
            raise ValueError("Unguided native same-cache control did not reproduce its original tokens and stop")
        directed, sham, matched_stats = {}, {}, {}
        for q in rows:
            key = q["id"]
            if key not in probe:
                continue
            item = probe[key]
            teacher = teachers[item["role"]][key][item["teacher_row"]]
            rival, reason = matched(item, observed[key][0], teacher, tok, min(plan["stops"]))
            if rival is None:
                stats.append({"id": key, "attempt": attempt, **item, "no_control": reason})
                continue
            sham_word = rival[2]
            if baseline.native.external.correct(domain, q, tok.decode(original[key]["tokens"][:item["index"]] + [sham_word], skip_special_tokens=False))[0]:
                stats.append({"id": key, "attempt": attempt, **item, "no_control": "matched_prefix_already_solves"})
                continue
            directed[key] = item
            sham[key] = item | {"alternative": sham_word}
            matched_stats[key] = {"native_directed_gap": float(observed[key][0][item["winner"]].float() - observed[key][0][item["alternative"]].float()),
                                  "absolute_gap_difference": rival[0], "teacher_margin_at_sham": rival[1], "sham_token": sham_word}
        if not directed:
            continue
        results = {}
        for label, operations in (("directed", directed), ("sham", sham)):
            raw, _, _ = baseline.trace(model, tok, plan, domain, rows, operations, force=True)
            for key, row in raw.items():
                if key not in operations and not baseline.same(row, original[key]):
                    raise ValueError("Unguided sibling changed during the intervention")
                if key in operations:
                    event = operations[key]
                    expect = original[key]["tokens"][:event["index"]] + [event["alternative"]]
                    if row["tokens"][: len(expect)] != expect:
                        raise ValueError("Actual intervention changed a different prefix")
            results[label] = raw
        all_arms[str(attempt)] = results
        for key, options in directed.items():
            stats.append({"id": key, "attempt": attempt, **options, **matched_stats[key], **{
                g: {"strict": strict(domain, r[key]), "tokens": len(r[key]["tokens"]), "finish": r[key]["finish"], "answer": r[key]["reason"]}
                for g, r in ({"native": original} | results).items()}})
        print(domain, "native paired attempt", attempt, len(directed), flush=True)
    return stats, all_arms


def run(plan, domain, device):
    rows = plan["source_rows"][domain] + plan["guard"][domain]
    gids = {q["id"] for q in plan["guard"][domain]}
    model, tok = experts.load_model(plan["models"]["fixed_masked"], device)
    original, _, _ = baseline.trace(model, tok, plan, domain, rows)
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
    positions = {k: phase_positions(domain, row["tokens"], decode) for k, row in original.items()}
    ours = prefix_preferences(model, rows, original, positions)
    n_guard = sum(strict(domain, original[k]) for k in gids)
    print(domain, "native baseline and original strict guards", sum(strict(domain, a) for a in original.values()), n_guard, len(gids), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    roles, full, teachers = {}, {}, {}
    for role in ("code31", "math31"):
        model, _ = experts.load_model(plan["models"][role], device)
        chosen = [q for q in rows if q.get("donor") == role
                  or (role == "code31" and (q.get("need_code_teacher_screen") or q["id"] in gids))]
        natural, _, _ = baseline.trace(model, tok, plan, domain, chosen)
        full[role] = natural
        for key, row in natural.items():
            if key in gids or (strict(domain, row) and not strict(domain, original[key])):
                roles[key] = role
        selected = [q for q in chosen if roles.get(q["id"]) == role]
        teachers[role] = prefix_preferences(model, selected, original, positions)
        print(domain, "same-protocol complete teacher", role, len(chosen), sum(strict(domain, r) for r in natural.values()), len(selected), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    io.write_json(WORK / f"{domain}_source.json", {"protocol_sha256": io.sha(LOCK), "receiver": original, "teacher": full})
    shortlist = nominate(rows, roles, original, positions, ours, teachers, tok, min(plan["stops"]), domain)
    io.write_json(REPORT / f"{domain}_shortlist.json", {"protocol_sha256": io.sha(LOCK), "roles": roles, "shortlist": shortlist})
    if any(shortlist.values()):
        model, _ = experts.load_model(plan["models"]["fixed_masked"], device)
        stats, arms = compare(model, tok, plan, domain, rows, original, shortlist, teachers)
    else:
        stats, arms = [], {}
    for line in stats:
        line["guard"] = line["id"] in gids
        for key in ("winner", "alternative", "sham_token"):
            if key in line:
                line[f"{key}_text"] = decode([line[key]])
    causal = [v for v in stats if not v["guard"] and v.get("directed", {}).get("strict") and not v["sham"]["strict"]]
    lost = [v for v in stats if v["guard"] and v.get("native", {}).get("strict") and not v["directed"]["strict"]]
    raw = WORK / f"{domain}_causal.json"
    io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "arms": arms})
    summary = {"strict_teacher_only_sources": len(roles.keys() - gids), "strict_native_guards": n_guard,
               "all_guards": len(gids), "controlled_proposals": sum("native" in x for x in stats),
               "strict_causal_items": len({x["id"] for x in causal}),
               "strict_action_pairs": len({(x["winner"], x["alternative"]) for x in causal}),
               "lost_strict_guards": sorted({x["id"] for x in lost})}
    io.write_json(REPORT / f"{domain}_results.json", {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw),
        "source_sha256": io.sha(WORK / f"{domain}_source.json"), "summary": summary, "attempts": stats})
    print(domain, "causal family receipt", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "math", "code"))
    parser.add_argument("--device", default="cuda:0")
    opts = parser.parse_args()
    protocol = freeze()
    print("author family protocol", io.sha(LOCK), {k: len(v) for k, v in protocol["source_rows"].items()}, flush=True)
    if opts.action != "freeze":
        run(protocol, opts.action, opts.device)
