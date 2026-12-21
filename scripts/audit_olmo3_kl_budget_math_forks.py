"""Read-only reciprocal first-action replay for seven sealed KL math switches."""

import argparse
import fcntl
from itertools import takewhile
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_kl_budget_fresh_holdout as source
from scripts.ifeval_run import sha, verify, write_json


base, held = source.base, source.held
REPORT = source.REPORT / "math_fork_replay"
WORK = source.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ARCHIVE = source.REPORT / "paired.json"
ROLES = source.ROLES
GPUS = source.GPUS


def math_cases(plan):
    cases = {q["id"]: q for q in base.read(source.CASES)["math"]}
    return [cases[k] for k in plan["case_ids"]]


def archived(plan, role):
    r = plan["raw_receipts"][role]
    p = Path(r["raw_path"])
    verify(p, r["raw_sha256"])
    data = base.read(p)
    verify(source.LOCK, data["protocol_sha256"])
    return {q["id"]: q for q in data["rows"]}


def freeze():
    if LOCK.exists():
        saved = base.read(LOCK)
        for p, digest in saved["pins"].items():
            verify(Path(p), digest)
        return saved
    origin = source.freeze()
    comparison = base.read(ARCHIVE)
    verify(source.LOCK, comparison["protocol_sha256"])
    math = comparison["domains"]["math"]
    selected = set(math["new_strict_pass_ids"] + math["lost_strict_pass_ids"])
    if len(selected) != 7:
        raise ValueError("Must replay all seven strict math switches, without selecting after seeing outputs")
    case_ids = [q["id"] for q in base.read(source.CASES)["math"] if q["id"] in selected]
    pins = [Path(__file__), Path(source.__file__), source.LOCK, ARCHIVE, source.CASES, Path(base.scoring.__file__),
            Path(held.original_loader.native.__file__), Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/olmo_vocab_paired_parent.py")]
    evidence = {r: comparison["raw_receipts"][f"{r}/math"] for r in ROLES}
    raws = {r: archived({"raw_receipts": evidence}, r) for r in ROLES}
    forks = {}
    for k in case_ids:
        a, b = (raws[r][k] for r in ROLES)
        n = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(a["tokens"], b["tokens"])))
        if any(len(out["tokens"]) <= n for out in (a, b)):
            raise ValueError("An archived first split is an unrecorded exact stop ID; keep a separate termination-only audit")
        if a["strict"] == b["strict"]:
            raise ValueError("A selected pair does not change strict outcome")
        forks[k] = {"common_tokens": n, "next_id": {r: raws[r][k]["tokens"][n] for r in ROLES},
                    "original_winner": ROLES[0] if a["strict"] else ROLES[1]}
    plan = {
        "pins": {str(p): sha(p) for p in pins}, "raw_receipts": evidence, "models": origin["models"],
        "parameters": origin["parameters"], "batch": origin["batch"], "context": origin["context"]["math"],
        "cap": origin["caps"]["math"], "stops": origin["stops"], "gpus": GPUS, "case_ids": case_ids,
        "forks": forks, "graph": False,
        "scope": "Retrospective mechanism only, all strict switches from opened independent math. No new weight, selection, or score.",
        "control": "Unforced baseline and unchanged original winner rows in the switched batch. Both roles pack the same seven frozen prompts "
                   "once in original case order with cache batch eight. This removes the original full panel's ragged prompt scheduling.",
        "treatment": "If a losing arm naturally reaches its exact archived common prefix and picks its own archived next token, replace that "
                     "one action with the winning arm's archived token, then let all later actions run freely to the same total budget or actual EOS. "
                     "Perform reciprocal checkpoint roles. Leave token unchanged when the exact state or local factual action cannot be verified.",
        "text_only_termination": "Audit only complete explicit answer declarations in the original losing trajectory, before the next "
                                 "declaration or the original text end. This provides possible formatting/stop-only evidence outside generation, "
                                 "without inserting EOS, recovering any hidden reasoning, or changing formal scores.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def logit_pair(row, own, alt):
    row = row.float()
    values, ids = row.topk(4)
    return {"bf16_logits": {str(i): float(row[i]) for i in (own, alt)},
            "ranks_strictly_greater": {str(i): 1 + int((row > row[i]).sum()) for i in (own, alt)},
            "native_minus_other": float(row[own] - row[alt]),
            "top4": [[int(i), float(v)] for i, v in zip(ids.tolist(), values.tolist(), strict=True)]}


@torch.inference_mode()
def rollout(model, tok, plan, role, records, mode):
    cases = math_cases(plan)
    other = next(r for r in ROLES if r != role)
    n = len(cases)
    expected = [records[q["id"]]["tokens"] for q in cases]
    specs = [plan["forks"][q["id"]] for q in cases]
    inputs = [q["input_ids"] for q in cases]
    device = next(model.parameters()).device
    history = [[] for _ in cases]
    active = [True] * n
    results = [None] * n
    probes = [None] * n
    length = [len(ids) for ids in inputs] + [0] * (plan["batch"] - n)
    slots = list(range(n))
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"], graph=False)
        logits = decoder.prefill(inputs, slots)
        for i in range(plan["cap"]):
            proposed = logits.argmax(-1).tolist()
            next_ids = [0] * plan["batch"]
            for j, q in enumerate(cases):
                if not active[j]:
                    continue
                b = specs[j]
                choice = proposed[j]
                try_change = mode == "one" and b["original_winner"] != role
                if i == b["common_tokens"]:
                    own, alt = b["next_id"][role], b["next_id"][other]
                    reached = history[j] == expected[j][:i]
                    applied = try_change and reached and choice == own
                    probes[j] = {"index": i, "prefix_exact": reached, "native_id": choice, "expected_id": own,
                                 "other_id": alt, "apply_requested": try_change, "applied": applied}
                    if reached:
                        probes[j].update(logit_pair(logits[j], own, alt))
                    if applied:
                        choice = alt
                eos = choice in plan["stops"]
                if not eos:
                    history[j].append(choice)
                if eos or len(history[j]) == plan["cap"]:
                    text = tok.decode(history[j], skip_special_tokens=False)
                    correct, score = base.score("math", q, text)
                    results[j] = {"id": q["id"], "tokens": history[j], "stop_id": choice if eos else None,
                                  "finish": "eos" if eos else "length", "score": score, "correct": correct,
                                  "strict": correct and eos, "fork": probes[j]}
                    active[j] = False
                    length[j] = 0
                else:
                    next_ids[j] = choice
            if not any(active):
                break
            decoder.token[:, 0].copy_(torch.as_tensor(next_ids, dtype=torch.long))
            decoder.position.copy_(torch.as_tensor(length, dtype=torch.int32))
            logits = decoder.forward(decoder.token, decoder.slots, decoder.position)
            length = [t + 1 if j < n and active[j] else 0 for j, t in enumerate(length)]
    if any(x is None for x in results):
        raise ValueError("Math replay did not reach a legal EOS or cap for every case")
    return results


@torch.inference_mode()
def run(plan, role):
    m = plan["models"][role]
    folder = Path(m["path"])
    for f, digest in m["shards"].items():
        verify(folder / f, digest)
    device = torch.device(f"cuda:{plan['gpus'][role]}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    model = (held.load_paired_parent_vocab(folder, device) if role == "kl_budget"
             else held.original_loader.native.load_model(m, device)[0])
    if model.dtype != torch.bfloat16 or sum(x.numel() for x in model.parameters()) != plan["parameters"][role]:
        raise ValueError("Unexpected physical model precision or budget")
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in math_cases(plan)):
        raise ValueError("Prompt or tokenizer changed before reading the actual model")
    archive = archived(plan, role)
    modes = ("natural", "one")
    for mode in modes:
        raw = WORK / f"{role}_{mode}.json"
        receipt = REPORT / f"{role}_{mode}_completion.json"
        if receipt.exists():
            row = base.read(receipt)
            verify(LOCK, row["protocol_sha256"])
            verify(raw, row["raw_sha256"])
            continue
        print("actual replay", role, mode, flush=True)
        records = rollout(model, tok, plan, role, archive, mode)
        source.reserved.write_private(raw, {"protocol_sha256": sha(LOCK), "role": role, "mode": mode, "rows": records})
        write_json(receipt, {"protocol_sha256": sha(LOCK), "role": role, "mode": mode, "n": len(records),
                             "raw_path": str(raw), "raw_sha256": sha(raw)})
        print("complete", role, mode, sha(raw), flush=True)


def score_only_audit(tok, case, archived_row):
    preclose, closed, text = tok.decode(archived_row["tokens"], skip_special_tokens=False).rpartition("</think>")
    marks = list(base.scoring.DECLARATION.finditer(text))
    ends = [m.start() for m in marks[1:]] + [len(text)]
    candidates = [base.scoring.final_rational(text[:end]) for end in ends]
    parsed_gold = any(v is not None and str(v) == case["gold"] for v in candidates)
    # Use as a diagnostic for a formatting issue, never as a scored declaration.
    boxes = list(base.scoring.BOX.finditer(text))
    boxed_gold = False
    for m in boxes:
        content, _ = base.scoring.box_content(text, m.end())
        value = base.scoring.rational(content) if content is not None else None
        boxed_gold = boxed_gold or (value is not None and str(value) == case["gold"])
    preclose_value = base.scoring.final_rational(preclose) if closed else None
    return {"n_recognized_declarations": len(marks), "correct_completed_declaration_at_audited_cut": parsed_gold,
            "observed_thinking_close": bool(closed),
            "parseable_final_value_inside_closed_thinking": None if preclose_value is None else str(preclose_value),
            "correct_parseable_value_inside_closed_thinking": preclose_value is not None and str(preclose_value) == case["gold"],
            "contains_explicit_gold_box_even_if_format_rejected": boxed_gold}


def audit(plan):
    tok = Tokenizer.from_file(str(Path(plan["models"]["interp75"]["path"]) / "tokenizer.json"))
    records = {r: archived(plan, r) for r in ROLES}
    old = []
    for q in math_cases(plan):
        k = q["id"]
        f = plan["forks"][k]
        n = f["common_tokens"]
        loser = next(r for r in ROLES if r != f["original_winner"])
        old.append({"id": k, **f,
                    "archives": {r: {"finish": a[k]["finish"], "score": a[k]["score"], "strict": a[k]["strict"],
                                     "generated_length": len(a[k]["tokens"]),
                                     "branch_excerpt": tok.decode(a[k]["tokens"][n:n + 9], skip_special_tokens=False)}
                                 for r, a in records.items()},
                    "losing_archive_text_only": score_only_audit(tok, q, records[loser][k])})
    artifact = REPORT / "archived_audit.json"
    write_json(artifact, {"protocol_sha256": sha(LOCK), "cases": old})
    print(artifact, sha(artifact), flush=True)


def receipt_rows(role, mode):
    r = base.read(REPORT / f"{role}_{mode}_completion.json")
    verify(LOCK, r["protocol_sha256"])
    raw = Path(r["raw_path"])
    verify(raw, r["raw_sha256"])
    data = base.read(raw)
    verify(LOCK, data["protocol_sha256"])
    if role != data["role"] or mode != data["mode"]:
        raise ValueError("Receipt points to a different intervention")
    return r, {q["id"]: q for q in data["rows"]}


def summarize(plan):
    audit(plan)
    cases = math_cases(plan)
    source_rows = {r: archived(plan, r) for r in ROLES}
    evidence, ran = {}, {}
    for r in ROLES:
        for mode in ("natural", "one"):
            evidence[f"{r}/{mode}"], ran[r, mode] = receipt_rows(r, mode)
            if set(ran[r, mode]) != set(plan["case_ids"]):
                raise ValueError("Replay arms do not cover every preselected switch")
    answers = []
    for case in cases:
        k = case["id"]
        original_winner = plan["forks"][k]["original_winner"]
        status = {}
        for r in ROLES:
            ref, trial = (ran[r, mode][k] for mode in ("natural", "one"))
            archive = source_rows[r][k]
            minimal = lambda x: {f: x[f] for f in ("score", "strict", "correct", "finish", "stop_id", "fork")} | {"tokens_n": len(x["tokens"])}
            same = lambda a, b: (a["tokens"], a["finish"]) == (b["tokens"], b["finish"])
            status[r] = {
                "natural": minimal(ref), "one": minimal(trial), "natural_matches_archive": same(ref, archive),
                "natural_strict_matches_archive": ref["strict"] == archive["strict"],
                "archive_strict": archive["strict"], "trial_matches_natural": same(ref, trial),
                "usable_applied_one_token_counterfactual": bool(
                    r != original_winner and not ref["strict"] and ref["fork"] and ref["fork"]["prefix_exact"] and
                    ref["fork"]["native_id"] == ref["fork"]["expected_id"] and trial["fork"] and trial["fork"]["applied"]),
            }
        answers.append({"id": k, "original_winner": original_winner, "roles": status})
    aggregates = {r: {
        "natural_archived_full_output_parity": sum(a["roles"][r]["natural_matches_archive"] for a in answers),
        "natural_archived_strict_parity": sum(a["roles"][r]["natural_strict_matches_archive"] for a in answers),
        "natural_exact_fork": sum(bool(q["roles"][r]["natural"]["fork"] and q["roles"][r]["natural"]["fork"]["prefix_exact"] and
                                      q["roles"][r]["natural"]["fork"]["native_id"] == q["roles"][r]["natural"]["fork"]["expected_id"]) for q in answers),
        "usable_treatments": sum(q["roles"][r]["usable_applied_one_token_counterfactual"] for q in answers),
        "strict_rescues": sum(q["roles"][r]["usable_applied_one_token_counterfactual"] and q["roles"][r]["one"]["strict"] for q in answers),
        "winner_noop_exact": sum(q["original_winner"] == r and q["roles"][r]["trial_matches_natural"] for q in answers),
    } for r in ROLES}
    out = REPORT / "paired_forks.json"
    write_json(out, {"protocol_sha256": sha(LOCK), "raw_receipts": evidence, "summary": aggregates, "cases": answers})
    print(out, sha(out), aggregates, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("audit", *ROLES, "summarize"))
    args = cli.parse_args()
    frozen = freeze()
    print("frozen forks", sha(LOCK), flush=True)
    if args.operation == "audit":
        audit(frozen)
    elif args.operation in ROLES:
        gpu = GPUS[args.operation]
        with (base.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(frozen, args.operation)
    else:
        summarize(frozen)
