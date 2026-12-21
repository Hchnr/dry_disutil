"""Replay the same frozen arithmetic tasks with a wider continuation budget."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from scripts import eval_olmo3_causal_late_margin as primary
from scripts import olmo3_causal_late_margin_probe as probe
from scripts.ifeval_run import sha, verify, write_json

REPORT = primary.REPORT / "long_math"
WORK = primary.WORK / "long_math"
LOCK = REPORT / "protocol.json"
CAP = 3072


def freeze():
    panel = primary.get_panel()
    if LOCK.exists():
        p = probe.fit_read(LOCK)
        for path, digest in p["pins"].items():
            verify(path, digest)
        return p
    paths = [Path(__file__), primary.LOCK, primary.REVIEW, Path(primary.__file__),
             Path(probe.BASE.__file__), Path("src/drydistill/olmo_decode.py")]
    proofs = {}
    for role in primary.ROLES:
        receipt = primary.REPORT / f"{role}_math_completion.json"
        registered = probe.fit_read(receipt)
        verify(primary.LOCK, registered["protocol_sha256"])
        verify(registered["raw_path"], registered["raw_sha256"])
        paths.append(receipt)
        proofs[role] = registered
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    record = {"pins": {str(f): sha(f) for f in paths}, "case_sha256": panel["cases_sha256"],
              "original_cap": panel["caps"]["math"], "replay_cap": CAP, "baseline_receipts": proofs,
              "scope": "Post-hoc diagnostic on the identical 40 already scored math cases. Each model has a "
                       "fixed identical artifact and native B8 task scoring. The longer decode may alter "
                       "cache allocation and queue occupancy. Require the originally visible token prefix, "
                       "raw correctness and parsed answer to reproduce, plus full EOS and strict parity "
                       "when the original ended early, before attributing any change to the added budget."}
    write_json(LOCK, record)
    return record


def prefix_parity(case, old, new, original_cap, tokenizer):
    tokens = old["tokens"]
    exact = new["tokens"][:len(tokens)] == tokens
    if old["finish"] == "length":
        if len(tokens) != original_cap:
            raise ValueError("Old capped witness has an inconsistent length")
        same_termination_when_observed = True
    elif old["finish"] == "eos":
        same_termination_when_observed = new["finish"] == "eos" and new["tokens"] == tokens
    else:
        raise ValueError("Unregistered old stop rule")
    sliced = new["tokens"][:len(tokens)]
    correct, value = probe.BASE.score("math", case, tokenizer.decode(sliced, skip_special_tokens=False))
    strict = correct and old["finish"] == "eos" and same_termination_when_observed
    scores_match = correct == old["correct"] and strict == old["strict"] and value == old["score"]
    return {"prefix_exact": exact, "short_score_exact": scores_match,
            "observed_termination_exact": same_termination_when_observed,
            "parity": exact and scores_match and same_termination_when_observed}


def run(role, device):
    q, p = freeze(), primary.get_panel()
    if not (primary.REPORT / "teacher_results.json").exists() or any(
            not (probe.REPORT / f"{r}_unforced_development.json").exists() for r in ("fitted", "reverse")):
        raise ValueError("Finish the endpoint and unforced development audits first")
    ref = q["baseline_receipts"][role]
    verify(ref["raw_path"], ref["raw_sha256"])
    old = {x["id"]: x for x in probe.fit_read(ref["raw_path"])["rows"]}
    path = Path(ref["model"]["path"])
    for f, value in ref["model"]["shards"].items():
        verify(path / f, value)
    model = probe.BASE.common.load_model(path, device)
    if sum(w.numel() for w in model.parameters()) != probe.BASE.PARAMETERS:
        raise ValueError("Parameter count is not native")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    math = probe.fit_read(primary.CASES)["math"]
    cases = {r["id"]: r for r in math}
    for r in math:
        if tok.encode(r["prompt"], add_special_tokens=False).ids != r["input_ids"]:
            raise ValueError("The extended case uses a different tokenizer")
    print("start unmodified 3072 replay", role, len(math), flush=True)
    generated = probe.BASE.generate(model, tok, p | {"caps": p["caps"] | {"math": CAP}, "rows": {"math": math}},
                                    role, "math", "shared")
    if sorted(x["id"] for x in generated) != sorted(old):
        raise ValueError("Replay changed the registered case list")
    comparison = {}
    for new in generated:
        key = new["id"]
        comparison[key] = prefix_parity(cases[key], old[key], new, q["original_cap"], tok)
    raw = WORK / f"{role}_math_3072.json"
    probe.safety.reserved.write_private(raw, {"rows": generated, "comparison": comparison})
    write_json(REPORT / f"{role}_completion.json", {"protocol_sha256": sha(LOCK), "raw_path": str(raw),
               "raw_sha256": sha(raw), "model": ref["model"], "n": len(generated),
               "parity": sum(c["parity"] for c in comparison.values())})
    print("complete unmodified 3072 replay", role, "parity", sum(c["parity"] for c in comparison.values()), flush=True)


def stats():
    p = freeze()
    totals, sources, common, rows_by_role = {}, {}, None, {}
    for role in primary.ROLES:
        witness = probe.fit_read(REPORT / f"{role}_completion.json")
        verify(LOCK, witness["protocol_sha256"])
        verify(witness["raw_path"], witness["raw_sha256"])
        extended = probe.fit_read(witness["raw_path"])
        old_ref = p["baseline_receipts"][role]
        earlier = {x["id"]: x for x in probe.fit_read(old_ref["raw_path"])["rows"]}
        new = {x["id"]: x for x in extended["rows"]}
        ok = {i for i, q in extended["comparison"].items() if q["parity"]}
        common = ok if common is None else common & ok
        proper = {i for i in ok if earlier[i]["finish"] == "length"}
        new_correct = sorted(i for i in proper if not earlier[i]["correct"] and new[i]["correct"])
        preserved_late_eos = sorted(i for i in proper if earlier[i]["correct"] and new[i]["strict"])
        remaining = sorted(i for i in proper if earlier[i]["correct"] and not new[i]["correct"])
        totals[role] = {"n_pair_parity": len(ok), "old_length_cases_with_parity": len(proper),
                        "all_original_strict": sum(q["strict"] for q in earlier.values()),
                        "all_original_raw": sum(q["correct"] for q in earlier.values()),
                        "all_long_strict": sum(q["strict"] for q in new.values()),
                        "all_long_raw": sum(q["correct"] for q in new.values()),
                        "same_prefix_strict_gains": sorted(i for i in ok if new[i]["strict"] and not earlier[i]["strict"]),
                        "same_prefix_strict_losses": sorted(i for i in ok if not new[i]["strict"] and earlier[i]["strict"]),
                        "same_prefix_new_raw_correct": new_correct,
                        "same_prefix_already_correct_reaches_eos": preserved_late_eos,
                        "same_prefix_original_correct_changes_to_incorrect": remaining}
        sources[role] = witness
        rows_by_role[role] = earlier, new
    shared = {role: {"original_strict": sum(earlier[i]["strict"] for i in common),
                     "extended_strict": sum(new[i]["strict"] for i in common),
                     "original_raw": sum(earlier[i]["correct"] for i in common),
                     "extended_raw": sum(new[i]["correct"] for i in common)}
              for role, (earlier, new) in rows_by_role.items()}
    write_json(REPORT / "results.json", {"protocol_sha256": sha(LOCK), "raw_receipts": sources,
                                         "roles": totals, "common_parity_n": len(common), "common_parity_results": shared})
    print(totals, "common", len(common), shared, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "stats", *primary.ROLES))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "stats":
        stats()
    else:
        run(args.action, args.device)
