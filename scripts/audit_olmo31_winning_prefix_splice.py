"""Test finite native continuations into the strongest intact OLMo teacher."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import Splice, SpliceDecoder
from scripts import eval_olmo31_ffn_tie_replication as old
from scripts.ifeval_run import sha, verify, write_json

REPORT = old.REPORT.parent / "winning_prefix_splice"
WORK = old.WORK.parent / "winning_prefix_splice"
LOCK = REPORT / "protocol.json"
ROWS = WORK / "splice_rows.json"
ARMS = (1, 4, 16, 48)
DONORS = ("code", "half")
RECIPIENT = "math31"
ROLES = (RECIPIENT, *DONORS)


def first_difference(a, b):
    return next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), None)


def score_field(group):
    return "strict" if group.startswith("math") else "correct"


def freeze():
    archived = old.freeze()
    if LOCK.exists():
        plan = old.READ(LOCK)
        for name, digest in plan["files"].items():
            verify(Path(name), digest)
        verify(ROWS, plan["rows_sha256"])
        return plan
    rows, totals = {}, {}
    paths = [Path(__file__), Path("src/drydistill/olmo_prefix_splice.py"), old.LOCK, old.CASES]
    tokenizer = Tokenizer.from_file(str(Path(archived["sources"][RECIPIENT]["path"]) / "tokenizer.json"))
    for group, cases in old.READ(old.CASES).items():
        metric = score_field(group)
        run = {}
        for role in ROLES:
            proof = old.REPORT / f"{role}_{group}.json"
            raw = Path(old.READ(proof)["raw"])
            verify(old.LOCK, old.READ(proof)["protocol_sha256"])
            verify(raw, old.READ(proof)["raw_sha256"])
            paths += [proof, raw]
            run[role] = {r["id"]: r for r in old.READ(raw)["rows"]}
        entries = []
        for case in cases:
            i = case["id"]
            recipient = run[RECIPIENT][i]
            if recipient[metric]:
                continue
            donors = sorted(
                (r for r in DONORS if run[r][i][metric]),
                key=lambda r: (len(run[r][i]["tokens"]), r),
            )
            for donor in donors:
                outcome = run[donor][i]
                pivot = first_difference(recipient["tokens"], outcome["tokens"])
                if pivot is None:
                    continue
                common, suffix = outcome["tokens"][:pivot], outcome["tokens"][pivot:]
                max_tokens = min(len(suffix) - 1, len(outcome["tokens"]) // 2)
                allowed = []
                for n in ARMS:
                    if n <= max_tokens:
                        text = tokenizer.decode(common + suffix[:n], skip_special_tokens=False)
                        if not old.judge(group, case, text)["correct"]:
                            allowed.append(n)
                if not allowed:
                    continue
                foil = next(r for r in DONORS if r != donor)
                bad = run[foil][i]
                foil_suffix = bad["tokens"][pivot:]
                foil_valid = (not bad[metric] and bad["tokens"][:pivot] == common
                              and foil_suffix[:1] not in ([], suffix[:1])
                              and foil_suffix[:1] != recipient["tokens"][pivot:pivot + 1])
                entries.append({
                    "case": case, "common": common, "pivot": pivot, "donor": donor,
                    "native_first": recipient["tokens"][pivot], "donor_suffix": suffix[:max(ARMS)],
                    "allowed": allowed, "foil_suffix": foil_suffix[:max(ARMS)] if foil_valid else [],
                    "saved": {r: run[r][i] for r in ROLES}, "stage": "archive_audit" if
                    int.from_bytes(old.order("splice-split-v1", i)[:2], "big") % 3 == 0 else "development",
                })
                break
        totals[group] = {
            "complete": len(cases), "recipient_pass": sum(row[metric] for row in run[RECIPIENT].values()),
            "oracle_code_plus_math31": sum(run["code"][i][metric] or run[RECIPIENT][i][metric] for i in run[RECIPIENT]),
            "oracle_three_arms": sum(any(run[r][i][metric] for r in ROLES) for i in run[RECIPIENT]),
            "graft_candidates": len(entries),
        }
        rows[group] = sorted(entries, key=lambda e: old.order(group, e["case"]["id"]))
    if not all(rows.values()):
        raise ValueError("No paired replayable donor in a task family")
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    old.linear.controls.panel.probe.safety.reserved.write_private(ROWS, rows)
    plan = {
        "files": {str(p): sha(p) for p in paths}, "rows_sha256": sha(ROWS), "inventories": totals,
        "sources": {r: archived["sources"][r] for r in ROLES}, "limits": archived["limits"],
        "parameters": archived["parameters"], "stops": archived["stops"], "batch": archived["batch"],
        "arms": ARMS, "recipient": RECIPIENT,
        "scope": "Archived outcomes from the fixed 96 GSM and 48 HumanEval studies become development or an "
                 "archive audit by a hash of the underlying question ID. The strongest intact teacher is the "
                 "recipient. A completed winning Code3.1 or midpoint path is the donor. The first 1, 4, 16 "
                 "or 48 native tokens at their first distinct action can be grafted only if the common "
                 "recipient prefix and native first action reproduce, the forced segment itself doesn't "
                 "already pass, and the segment leaves some teacher response unreleased.",
        "review": "Donor choices based only on pre-existing full official-study outcomes. Equal-length self "
                  "prefix is deterministically the natural rollout; if the remaining complete model is "
                  "wrong and its shared first different action isn't either donor's or the recipient's, "
                  "its distinct same-history continuation is additionally tested. No physical checkpoint "
                  "is promoted by the retrospective results alone.",
    }
    write_json(LOCK, plan)
    return plan


def make_splice(row, dose, foil):
    tokens = row["foil_suffix"] if foil else row["donor_suffix"]
    return Splice(tuple(row["common"]), row["native_first"], tuple(tokens[:dose]))


def release(dec, tok, rows, group, plan, dose=0, foil=False):
    results = {}
    stop = generation.early_stop if group == "code_completion" else lambda *_: False
    cap = plan["limits"][group]
    with ThreadPoolExecutor(6) as judges:
        for begin in range(0, len(rows), plan["batch"]):
            local = rows[begin:begin + plan["batch"]]
            splices = [make_splice(row, dose, foil) for row in local]
            by_id = {row["case"]["id"]: s for row, s in zip(local, splices, strict=True)}
            dec.register_splices(splices)
            witness = old.BASE.common.WitnessTokenizer(tok)
            queue = [(row["case"], row["case"]["input_ids"], cap) for row in local]
            pending = []
            for q, text, count, stop_reason in dec.generate(queue, plan["stops"], witness, stop):
                tokens = list(witness.ids)
                if count != len(tokens) or text != tok.decode(tokens, skip_special_tokens=False):
                    raise ValueError("The live splice trace and tokenizer witness disagree")
                splice = by_id[q["id"]]
                record = {"tokens": tokens, "finish": stop_reason, "applied": splice.applied,
                          "reached_native_fork": splice.first_agreed, "margins": splice.margins}
                if splice.applied and len(splice.margins) != len(splice.applied):
                    raise ValueError("Missing a forced action margin")
                pending.append((q["id"], record, judges.submit(old.judge, group, q, text)))
            for ident, record, prediction in pending:
                answer = prediction.result()
                results[ident] = record | answer | {"strict": answer["correct"] and record["finish"] == "eos"}
    return results


def compiler_check(outcomes, collection, role):
    failures = []
    for row in collection:
        ident = row["case"]["id"]
        expected, actual = row["saved"][role], outcomes[ident]
        if any(expected[key] != actual[key] for key in ("tokens", "finish", "correct", "strict")):
            failures.append(ident)
    return failures


@torch.inference_mode()
def evaluate(plan, role, device):
    path = REPORT / f"{role}.json"
    artifact = WORK / f"{role}.json"
    if path.exists():
        rec = old.READ(path)
        verify(LOCK, rec["protocol_sha256"])
        verify(artifact, rec["output_sha256"])
        return
    spec = plan["sources"][role]
    root = Path(spec["path"])
    for shard, digest in spec["shards"].items():
        verify(root / shard, digest)
    model = old.BASE.common.load_model(root, device)
    if sum(x.numel() for x in model.parameters()) != plan["parameters"]:
        raise ValueError("Wrong OLMo3 native budget")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    original = old.READ(old.CASES)
    assessment = {}
    started = monotonic()
    for group, cases in old.READ(ROWS).items():
        rows = cases if role == RECIPIENT else [q for q in cases if q["donor"] == role]
        if not rows:
            continue
        width = (max(len(r["input_ids"]) for r in original[group]) + 63) // 64 * 64
        context = (width + plan["limits"][group] + 127) // 128 * 128
        archive_by_id = {r["case"]["id"]: r for r in rows}
        with decoder_layer_rope():
            normal = SpliceDecoder(model, batch=plan["batch"], context=context, physical_batch=plan["batch"],
                                   max_prompt=width)
            natural = release(normal, tok, rows, group, plan)
            # Shape variants are diagnosed with replay, never counted as causal wins.
            nonmatching = compiler_check(natural, rows, role)
            data = {"natural": natural, "replay_mismatch": nonmatching, "armed": {}, "foil": {}}
            if role == RECIPIENT:
                for n in plan["arms"]:
                    selected = [row for i, row in archive_by_id.items() if i not in nonmatching and n in row["allowed"]]
                    data["armed"][str(n)] = release(normal, tok, selected, group, plan, n)
                    selected = [
                        row for row in selected if len(row["foil_suffix"]) > n
                        and not old.judge(group, row["case"], tok.decode(
                            row["common"] + row["foil_suffix"][:n], skip_special_tokens=False
                        ))["correct"]
                    ]
                    data["foil"][str(n)] = release(normal, tok, selected, group, plan, n, True)
                    print(role, group, n, "completed", len(data["armed"][str(n)]), flush=True)
        assessment[group] = data
        print(role, group, "matched", len(natural) - len(nonmatching), "/", len(natural), flush=True)
    old.linear.controls.panel.probe.safety.reserved.write_private(artifact, assessment)
    write_json(path, {"protocol_sha256": sha(LOCK), "output_sha256": sha(artifact), "role": role,
                      "weights": spec, "wall_seconds": monotonic() - started})


def report():
    plan = freeze()
    evidence = {}
    for role in ROLES:
        rec = old.READ(REPORT / f"{role}.json")
        raw = WORK / f"{role}.json"
        verify(LOCK, rec["protocol_sha256"])
        verify(raw, rec["output_sha256"])
        evidence[role] = old.READ(raw)
    inventories = old.READ(ROWS)
    records = []
    for group, rows in inventories.items():
        recipient = evidence[RECIPIENT][group]
        for row in rows:
            i, donor = row["case"]["id"], row["donor"]
            expected = evidence[donor][group]
            both_verified = i not in recipient["replay_mismatch"] and i not in expected["replay_mismatch"]
            record = {"id": i, "group": group, "donor": donor, "stage": row["stage"], "pivot": row["pivot"],
                      "both_exact_archive_replays": both_verified, "allowed": row["allowed"], "dose": {}}
            if both_verified:
                for n in row["allowed"]:
                    entry = recipient["armed"][str(n)][i]
                    foil = recipient["foil"][str(n)].get(i)
                    actual = len(entry["applied"]) == n
                    success = actual and entry[score_field(group)]
                    replayed = 0
                    if actual:
                        own = row["pivot"] + n
                        original = row["saved"][donor]["tokens"]
                        replayed = next((k for k, (a, b) in enumerate(zip(entry["tokens"][own:], original[own:]))
                                         if a != b), min(len(entry["tokens"]), len(original)) - own)
                    record["dose"][str(n)] = {
                        "full_forced_window": actual, "recipient_succeeds": success,
                        "teacher_tokens_after_release_reproduced": max(0, replayed),
                        "ended_eos": entry["finish"] == "eos", "token_margins": entry["margins"],
                        "foil": None if foil is None else {
                            "full_forced_window": len(foil["applied"]) == n,
                            "succeeds": foil[score_field(group)],
                        }}
            records.append(record)
    aggregate = {}
    for size in plan["arms"]:
        applied = [r["dose"][str(size)] for r in records if str(size) in r["dose"]]
        entered = [r for r in applied if r["full_forced_window"]]
        aggregate[str(size)] = {
            "qualified_origins": len(applied), "fully_applied": len(entered),
            "successful": sum(r["recipient_succeeds"] for r in entered),
            "foils_fully_applied": sum(r["foil"] is not None and r["foil"]["full_forced_window"] for r in entered),
            "foils_succeed": sum(r["foil"] is not None and r["foil"]["full_forced_window"] and r["foil"]["succeeds"]
                                 for r in entered),
        }
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "per_question": records,
                                      "counts": aggregate, "archived_ceiling": plan["inventories"]})
    print(aggregate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("freeze", "report", *ROLES))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    p = freeze()
    for role in args.roles:
        if role == "freeze":
            print(p["inventories"], sha(LOCK), flush=True)
        elif role == "report":
            report()
        else:
            with (old.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                evaluate(p, role, device)
