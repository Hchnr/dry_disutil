"""Test whether a verified code-body decision survives a change of request format."""

import argparse
import fcntl
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import eval_olmo31_closed_loop_held as held
from scripts import olmo31_fit_code_prefix_closed_loop as closed
from scripts.ifeval_run import sha, verify, write_json

old = closed.old
READ = old.READ
REPORT = closed.REPORT / "cross_format_body"
WORK = closed.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
ROLES = ("anchor", "code31")
ARMS = ("natural", "scaffold", "shared_body", "teacher_body", "recipient_body")


def scaffold(row, tok):
    text = "```python\n" + row["question"]
    tokens = tok.encode(text, add_special_tokens=False).ids
    if tok.decode(tokens, skip_special_tokens=False) != text:
        raise ValueError("Scaffold did not preserve the original function stub")
    return tokens


def freeze():
    source = closed.freeze()
    complete = held.official.freeze()
    if LOCK.exists():
        p = READ(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        verify(ROWS, p["cases_sha256"])
        return p
    natural_path = closed.composition.previous.CASES
    official_path = closed.official_composition.WORK / "code_completion.json"
    natural = {r["case"]["id"]: r for r in READ(natural_path) if r["recipient"] == "anchor"}
    official = {r["case"]["id"]: r for r in READ(official_path)}
    alternate = {r["id"]: r for r in READ(held.official.CASES)["code_closed"]}
    roles = {"anchor": complete["sources"]["math31"], "code31": complete["sources"]["code"]}
    tokenizers = [Tokenizer.from_file(str(Path(s["path"]) / "tokenizer.json")) for s in roles.values()]
    tok = tokenizers[0]
    rows = []
    for q in READ(closed.CASES):
        signature = q["case"]
        key, pivot = signature["id"], q["pivot"]
        record = (natural | official)[key]
        fixed = record["native"]
        end = pivot + 8
        a, b = (fixed[role]["tokens"] for role in ROLES)
        if tuple(a[:pivot]) != tuple(b[:pivot]) or b[:end] != q["prefix"] or not fixed["code31"]["correct"]:
            raise ValueError("Source records no longer supply the verified teacher window")
        if len(a) < end or len(b) < 2 * end:
            continue
        base_id = key.removeprefix("code_completion/")
        given = alternate.get(base_id, {})
        prompt = given.get("prompt", "Implement the Python function specified below. Reply with the complete "
                           "Python code in one fenced block, including the function definition.\n\n"
                           + signature["question"].strip() + "\n\nWrite the complete Python implementation now.\n")
        prompt_ids = tok.encode(prompt, add_special_tokens=False).ids
        if any(t.encode(prompt, add_special_tokens=False).ids != prompt_ids for t in tokenizers):
            raise ValueError("The complete-program prompt has different tokenizations")
        full_case = signature | {"prompt": prompt, "input_ids": prompt_ids}
        frame = scaffold(signature, tok)
        seeds = {"natural": [], "scaffold": frame, "shared_body": frame + b[:pivot],
                 "teacher_body": frame + b[:end], "recipient_body": frame + a[:end]}
        for name, ids in seeds.items():
            text = tok.decode(ids, skip_special_tokens=False)
            if any(t in complete["stops"] for t in ids) or "```" in text.removeprefix("```python\n"):
                raise ValueError(f"Unexpected completion inside the registered seed: {key}/{name}")
            if name != "natural" and held.official.judge("code_closed", full_case, text + "\n```")["correct"]:
                raise ValueError(f"The intervention contains an already passing program: {key}/{name}")
        rows.append({"case": full_case, "signature": signature, "seeds": seeds, "pivot": pivot,
                     "source": record["cohort"], "native": fixed, "scaffold_tokens": len(frame)})
    if len(rows) < 5:
        raise ValueError("Insufficient matched source programs after the same-length control screen")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    old.SAVE(ROWS, rows)
    files = (Path(__file__), closed.LOCK, closed.CASES, natural_path, official_path, held.official.LOCK,
             held.official.CASES)
    protocol = {"pins": {str(x): sha(x) for x in files}, "cases_sha256": sha(ROWS), "roles": roles,
                "batch": 8, "limits": {"code_closed": complete["limits"]["code_closed"]},
                "parameters": source["parameters"], "stops": complete["stops"], "arms": ARMS,
                "minimum_transport_functions": 2, "scope": "Existing development functions only. "
                "Copy the function stub already available in the request and the same eight tokens after "
                "the signature fork from either native teacher. Controls contain only the stub or stop at "
                "the common history. Require that no seed passes all assertions by itself. After each "
                "finite seed all remaining tokens are unforced at the original full-code budget."}
    write_json(LOCK, protocol)
    print("frozen source functions", len(rows), sha(LOCK), flush=True)
    return protocol


@torch.inference_mode()
def run(plan, role, device):
    spec = plan["roles"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    model = held.official.BASE.common.load_model(root, device)
    if sum(t.numel() for t in model.parameters()) != plan["parameters"]:
        raise ValueError("Parameter mismatch in source comparison")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    registry = defaultdict(list)
    for case in READ(ROWS):
        registry[case["source"]].append(case)
    cap = plan["limits"]["code_closed"]
    width = max(512, ((max(len(q["case"]["input_ids"]) for qs in registry.values() for q in qs)+63)//64)*64)
    context = (width+cap+127)//128*128
    with decoder_layer_rope():
        dec = SpliceDecoder(model, batch=8, context=context, physical_batch=8, max_prompt=width)
        for arm in ARMS:
            path = REPORT / f"{role}_{arm}.json"
            if path.exists():
                receipt = READ(path)
                verify(LOCK, receipt["protocol_sha256"])
                verify(Path(receipt["raw"]), receipt["raw_sha256"])
                continue
            scores = {}
            for rows in registry.values():
                pick = lambda row, *_, variant=arm: old.ForcedSeed(tuple(row["seeds"][variant]))
                with patch.object(old.REPLAY, "make_splice", pick):
                    result = old.REPLAY.release(dec, tok, rows, "code_closed", plan)
                for row in rows:
                    key = row["case"]["id"]
                    tokens = row["seeds"][arm]
                    found = result[key]
                    if found["applied"] != tokens or found["tokens"][:len(tokens)] != tokens:
                        raise ValueError("Actual generation did not receive the fixed finite seed")
                    output = tok.decode(found["tokens"], skip_special_tokens=False)
                    found["closed_fence"] = bool(held.official.BASE.FENCED.search(output))
                    if arm != "natural":
                        suffix = output.removeprefix(tok.decode(scaffold(row["signature"], tok),
                                                               skip_special_tokens=False))
                        found["body_pass_without_fence"] = bool(generation.score(row["signature"], suffix)["correct"])
                    scores[key] = found
            raw = WORK / path.name
            old.SAVE(raw, scores)
            short = {k: {v: row[v] for v in ("correct", "finish", "closed_fence",
                                           "body_pass_without_fence") if v in row} for k, row in scores.items()}
            write_json(path, {"protocol_sha256": sha(LOCK), "raw": str(raw),
                              "raw_sha256": sha(raw), "case_outcomes": short})
            print(role, arm, sum(q["correct"] for q in scores.values()), len(scores), flush=True)


def summarize(plan):
    results = {}
    for role in ROLES:
        results[role] = arms = {}
        for arm in ARMS:
            q = READ(REPORT / f"{role}_{arm}.json")
            verify(LOCK, q["protocol_sha256"])
            verify(Path(q["raw"]), q["raw_sha256"])
            arms[arm] = q["case_outcomes"]
    a = results["anchor"]
    selected = [qid for qid, trial in a["teacher_body"].items() if trial["correct"] and not any(
        a[k][qid]["correct"] for k in ("shared_body", "recipient_body"))]
    rescued = [q for q in selected if not a["natural"][q]["correct"]]
    counts = {r: {arm: sum(q["correct"] for q in rows.values()) for arm, rows in arms.items()}
              for r, arms in results.items()}
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "counts": counts,
               "matched_code_body_wins": selected, "native_failures_rescued": rescued,
               "qualifies": len(rescued) >= plan["minimum_transport_functions"], "outcomes": results})
    print(counts, "rescued", len(rescued), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "report", *ROLES))
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    p = freeze()
    if args.action == "report":
        summarize(p)
    elif args.action == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cuda = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(cuda)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(p, args.action, cuda)
