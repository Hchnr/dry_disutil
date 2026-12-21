"""Check whether the two corrected program rows change archived short arithmetic."""

import argparse
from pathlib import Path

from scripts import olmo3_native_margin_fit as repair
from scripts import olmo3_short_math_action_transfer as arithmetic
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, verify, write_json


LOCK = repair.REPORT / "arithmetic_retention_protocol.json"
RESULT = repair.REPORT / "arithmetic_retention.json"


def audit(gpu):
    control = prior.REPORT / f"{prior.FITTED}.json"
    candidate = repair.REPORT / f"{repair.ROLE}.json"
    matched = {prior.FITTED: prior.READ(control), repair.ROLE: prior.READ(candidate)}
    original = arithmetic.freeze()
    cases = original["support"]
    if LOCK.exists():
        registration = prior.pinned(LOCK)
        if registration["gpu"] != gpu or registration["ids"] != [q["id"] for q in cases]:
            raise ValueError("Archived arithmetic cases or the paired GPU changed")
    else:
        previous = prior.pinned(repair.VERIFIED)
        if not previous["reload_b4_pass"]:
            raise ValueError("The physical correction was not approved by the reloaded margin check")
        sources = [Path(__file__), Path(arithmetic.__file__), arithmetic.LOCK, repair.VERIFIED, control, candidate]
        registration = {"pins": {str(path): sha(path) for path in sources}, "gpu": gpu,
                        "roles": list(matched), "ids": [q["id"] for q in cases], "batch": arithmetic.BATCH,
                        "cap": original["cap"], "scope": "Only the archived 24 arithmetic support prompts. "
                        "No subset selection, fitting, or evaluation on the separate math-transfer holdout."}
        write_json(LOCK, registration)
    archived = {}
    receipts = {}
    with prior.gpu_lease(gpu) as device:
        for role in registration["roles"]:
            raw = repair.WORK / f"arithmetic_{role}.json"
            receipt = repair.REPORT / raw.name
            if receipt.exists():
                data = prior.READ(receipt)
                verify(raw, data["raw_sha256"])
                verify(LOCK, data["protocol_sha256"])
                rows = prior.READ(raw)["rows"]
            else:
                net, tok = prior.model({"models": matched}, role, device)
                rows = []
                with arithmetic.olmo_layer_rope(net):
                    for start in range(0, len(cases), registration["batch"]):
                        subset = cases[start:start + registration["batch"]]
                        rows.extend(arithmetic.run_batch(net, tok, subset, original))
                del net
                write_json(raw, {"gpu": gpu, "role": role, "rows": rows})
                write_json(receipt, {"raw_sha256": sha(raw), "protocol_sha256": sha(LOCK)})
            if [r["id"] for r in rows] != registration["ids"]:
                raise ValueError("Arithmetic output order mismatch")
            for row in rows:
                row["actual_generated_tokens"] = len(row["tokens"]) + int(row["terminal"] is not None)
            archived[role] = rows
            receipts[str(receipt)] = sha(receipt)
            print(role, sum(row["strict"] for row in rows), sum(row["correct"] for row in rows), flush=True)
    before, after = (archived[role] for role in registration["roles"])
    result = {"pins": {str(LOCK): sha(LOCK)} | receipts, "gpu": gpu,
              "counts": {role: {"strict": sum(r["strict"] for r in rows), "correct": sum(r["correct"] for r in rows),
                               "eos": sum(r["terminal"] is not None for r in rows),
                               "generated_tokens": sum(r["actual_generated_tokens"] for r in rows)}
                         for role, rows in archived.items()},
              "paired": prior.paired(before, after), "identical_actions_and_terminal": sum(
                  x["tokens"] == y["tokens"] and x["terminal"] == y["terminal"] for x, y in zip(before, after, strict=True))}
    write_json(RESULT, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    audit(parser.parse_args().gpu)
