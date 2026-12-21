"""Control KV context while extending only the independent code bank's capped packets."""

import argparse
import ast
from collections import Counter
import fcntl
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.width_search import load_variable
from scripts import audit_olmo31_independent_code_score_replay as replay
from scripts import eval_olmo31_independent_compact_code as source
from scripts.ifeval_run import sha, verify, write_json


REPORT, WORK = source.REPORT / "cap_control", source.WORK / "cap_control"
LOCK = REPORT / "protocol.json"
DEVICES = dict(zip(source.PRIMARY, (4, 5), strict=True))
CAPS = (1024, 2048)
REPEATS = 8


def archive(plan, registry):
    rows, targets, receipts = {}, {}, {}
    for role in DEVICES:
        rows[role], targets[role] = {}, []
        for group in source.GROUPS:
            rows[role][group] = {}
            for start in range(0, len(registry[group]), plan["batch"]):
                ids = [case["id"] for case in registry[group][start:start + plan["batch"]]]
                outputs = source.read_packet(plan, role, group, start, ids)
                path, _ = source.packet(role, group, start)
                receipts[str(path)] = sha(path)
                rows[role][group].update((r["id"], r) for r in outputs)
                if any(r["finish"] not in ("eos", "length") for r in outputs):
                    raise ValueError("Unexpected additional native stop in full-program generation")
                capped = [r["id"] for r in outputs if r["finish"] == "length"]
                if capped:
                    if any(len(rows[role][group][key]["tokens"]) != CAPS[0] for key in capped):
                        raise ValueError("An archived capped response differs from the frozen native cap")
                    targets[role].append({"group": group, "start": start, "capped_ids": capped, "batch_ids": ids})
    return rows, targets, receipts


def freeze():
    old = source.freeze()
    registry = source.READ(source.ROWS)
    rows, targets, receipts = archive(old, registry)
    a = old["shape"]["code_closed"]
    if a != {"prompt_width": 448, "cap": 1024, "context": 1536} or old["batch"] != 8:
        raise ValueError("Historical physical settings changed")
    context = (a["prompt_width"] + CAPS[1] + 127) // 128 * 128
    source_paths = (Path(__file__), source.LOCK, source.ROWS, Path(source.__file__), Path(source.author.__file__),
                    Path(source.native.__file__), Path(source.native.official.__file__), Path(source.fmt.__file__),
                    Path(replay.__file__), replay.LOCK, replay.OUT, Path("src/drydistill/olmo_decode.py"),
                    Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/code_test.py"),
                    Path("src/drydistill/_isolated_python.py"))
    plan = {"pins": receipts | {str(f): sha(f) for f in source_paths}, "models": {r: old["models"][r] for r in DEVICES},
            "targets": targets, "historical_shape": a, "short_and_long": {str(c): a | {"cap": c, "context": context}
                                                                         for c in CAPS},
            "batch": old["batch"], "stops": old["stops"], "devices": DEVICES, "passive_trials": REPEATS,
            "scope": "Replay the complete original batches containing archived capped IDs on two fixed BF16 models. "
                     "Use the same enlarged KV context for 1024 and 2048, and audit the shared prefix versus the "
                     "actual historical context. Uncapped archived rows outside these packets carry their original "
                     "scores only when describing the effect of a longer budget conditional on the observed EOS. "
                     "No force, filter, early semantic stop or prompt change. Score a leading block only afterwards, "
                     "for the frozen capped IDs, with repeated identical sandbox checker inputs."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (REPORT / "freeze.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if LOCK.exists() and source.READ(LOCK) != plan:
            raise ValueError("Frozen artifacts, targets or native decoder settings changed")
        if not LOCK.exists():
            write_json(LOCK, plan)
    return old, registry, rows, plan


def native_packet_path(role, target):
    return REPORT / f"{role}_{target['group']}_{target['start']:02d}.json"


@torch.inference_mode()
def run(old, plan, registry, role):
    dev = DEVICES[role]
    device = torch.device("cuda", dev)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = plan["models"][role]
    source.math_held.verify_model(spec, old)
    root = Path(spec["path"])
    compact = role == source.PRIMARY[1]
    loader = load_variable if compact else source.native.official.BASE.common.load_model
    model = loader(root, device)
    if sum(p.numel() for p in model.parameters()) != spec["parameters"]:
        raise ValueError("Native checkpoint expanded physical parameters")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    lease = source.native.official.linear.WORK.parent / f"cuda{dev}.lease"
    with lease.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for target in plan["targets"][role]:
            group, start = target["group"], target["start"]
            cases = registry[group][start:start + plan["batch"]]
            if [q["id"] for q in cases] != target["batch_ids"] or any(
                    tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in cases):
                raise ValueError("Replay changed original lane assignment or prompt tokenization")
            receipt = native_packet_path(role, target)
            if receipt.exists():
                read_replay(role, target, plan)
                continue
            branches = {}
            for cap in CAPS:
                layout = old | {"shape": {"code_closed": plan["short_and_long"][str(cap)]}}
                output = source.native.packet(model, tok, cases, layout, "code_closed")
                for row in output:
                    text = tok.decode(row["tokens"], skip_special_tokens=False)
                    row["single_python_block"] = source.fmt.matching_format("fenced", text)
                    row["joint"] = row["strict"] and row["single_python_block"]
                branches[str(cap)] = output
                print(role, group, start, cap,
                      {row["id"]: (len(row["tokens"]), row["finish"], row["verdict"], row["joint"])
                       for row in output if row["id"] in target["capped_ids"]}, flush=True)
            raw = WORK / receipt.name
            source.SAVE(raw, branches)
            write_json(receipt, {"protocol_sha256": sha(LOCK), "model": spec, "raw": str(raw), "sha256": sha(raw),
                                 "target": target})


def read_replay(role, target, plan):
    receipt = native_packet_path(role, target)
    proof = source.READ(receipt)
    verify(LOCK, proof["protocol_sha256"])
    verify(proof["raw"], proof["sha256"])
    if proof["model"] != plan["models"][role] or proof["target"] != target or proof["raw"] != str(WORK / receipt.name):
        raise ValueError("Replayed checkpoint, IDs or path changed")
    result = {int(k): {x["id"]: x for x in rows} for k, rows in source.READ(proof["raw"]).items()}
    if sorted(result) != list(CAPS) or any(set(rows) != set(target["batch_ids"]) for rows in result.values()):
        raise ValueError("A native replay branch omitted packet members")
    return result, receipt


def outcome(row):
    return {k: row[k] for k in ("correct", "single_python_block", "joint", "finish", "verdict")} | {
        "token_count": len(row["tokens"])}


def layout(row, case, tok):
    text = tok.decode(row["tokens"], skip_special_tokens=False)
    code, tests = json.loads(replay.scorer_input(case, text))
    try:
        program = ast.parse(code)
        parsed = True
        function = any(isinstance(x, ast.FunctionDef) and x.name == case["entry"] for x in program.body)
    except (SyntaxError, ValueError):
        parsed, function = False, False
    return text, code, tests, parsed, function


def same(a, b):
    return (a["tokens"], a["finish"]) == (b["tokens"], b["finish"])


def compare(old, registry, rows, plan):
    tok = Tokenizer.from_file(str(Path(plan["models"][source.PRIMARY[0]]["path"]) / "tokenizer.json"))
    cases = {g: {q["id"]: q for q in data} for g, data in registry.items()}
    output, refs, repeated = {}, {}, {}
    for role, targets in plan["targets"].items():
        result = {"groups": {}, "matched_history": 0, "matched_long_prefix": 0, "replayed_rows": 0,
                  "target_effects": [], "context_or_length_control_mismatches": []}
        updated = {g: a.copy() for g, a in rows[role].items()}
        for target in targets:
            replayed, receipt = read_replay(role, target, plan)
            refs[str(receipt)] = sha(receipt)
            group = target["group"]
            for key in target["batch_ids"]:
                a, b, c = rows[role][group][key], replayed[CAPS[0]][key], replayed[CAPS[1]][key]
                history = same(a, b)
                prefix = same(b, c) if b["finish"] == "eos" else b["tokens"] == c["tokens"][:CAPS[0]]
                result["replayed_rows"] += 1
                result["matched_history"] += history
                result["matched_long_prefix"] += prefix
                if not (history and prefix):
                    result["context_or_length_control_mismatches"].append({"group": group, "id": key,
                        "same_history": history, "same_long_prefix": prefix})
                if key not in target["capped_ids"]:
                    continue
                admissible = history and prefix
                case = cases[group][key]
                arm_results = {}
                for name, row in (("archived", a), ("matched_context_short", b), ("long", c)):
                    text, code, tests, parsed, entry = layout(row, case, tok)
                    leading = source.fmt.FENCED_SOURCE.match(text.strip())
                    opportunities = {"native_extracted": code}
                    if leading:
                        opportunities["leading_closed_block_passive"] = leading.group(1).strip()
                    trials = {}
                    for label, program in opportunities.items():
                        digest = replay.digest_bytes(json.dumps([program, tests]).encode())
                        if digest not in repeated:
                            repeated[digest] = dict(Counter(check(program, tests) for _ in range(REPEATS)))
                        trials[label] = {"checker_input_sha256": digest, "verdicts": repeated[digest]}
                    arm_results[name] = outcome(row) | {"parseable_native_extraction": parsed,
                        "correct_named_top_level_function": entry, "leading_closed_fence": bool(leading), "passive": trials}
                if admissible:
                    updated[group][key] = c
                result["target_effects"].append({"group": group, "id": key, "causal_prefix_checks_pass": admissible,
                                                 "arms": arm_results})
        for group, population in rows[role].items():
            scores = {}
            for label, items in (("archived", population), ("extend_only_cap_with_exact_prefix", updated[group])):
                category = Counter()
                status = Counter()
                for key, row in items.items():
                    _, _, _, parsed, entry = layout(row, cases[group][key], tok)
                    status["executed"] += row["correct"]
                    status["joint"] += row["joint"]
                    status["single_block"] += row["single_python_block"]
                    status["eos"] += row["finish"] == "eos"
                    category["strict_pass" if row["joint"] else "executed_but_contract_or_eos_failed" if row["correct"]
                             else "parse_and_entry_valid_execution_failed" if parsed and entry
                             else "parseable_missing_named_entry" if parsed else "native_extraction_syntax_invalid"] += 1
                scores[label] = {"n": len(items), "scores": dict(status), "by_failure_type": dict(category)}
            result["groups"][group] = scores
        output[role] = result
    write_json(REPORT / "comparison.json", {"protocol_sha256": sha(LOCK), "new_receipts": refs, "results": output})
    print({r: {k: v for k, v in arm.items() if k != "target_effects"} for r, arm in output.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "compare", *DEVICES))
    args = cli.parse_args()
    old, registry, rows, plan = freeze()
    if args.stage == "compare":
        compare(old, registry, rows, plan)
    elif args.stage == "freeze":
        print(sha(LOCK), {k: [(t["group"], t["start"], t["capped_ids"]) for t in v] for k, v in plan["targets"].items()}, flush=True)
    else:
        run(old, plan, registry, args.stage)
