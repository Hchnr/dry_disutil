"""Run fixed output-row edits on the same physical device within each domain."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_action_exchange_code_confirmation as code
from scripts import eval_olmo3_action_exchange_math_matched_device as math_run
from scripts import eval_olmo3_kl_budget_fresh_holdout as reserved
from scripts import olmo3_execution_prefix_oracle as oracle
from scripts import olmo3_execution_prefix_readout as repair
from scripts.ifeval_run import sha, verify, write_json


REPORT, WORK, READ = repair.REPORT, repair.WORK, repair.core.panel.read
LOCK = REPORT / "execution_protocol.json"
ARMS = (oracle.BASE, *repair.ROLES)


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    old, ref = oracle.parent.freeze(), reserved.freeze()
    verify(reserved.CASES, ref["case_sha256"])
    if len(READ(reserved.CASES)["code"]) != 36:
        raise ValueError("The fixed program fixture is incomplete")
    deps = [Path(__file__), Path(code.__file__), Path(math_run.__file__), repair.LOCK,
            oracle.LOCK, oracle.parent.LOCK, reserved.LOCK, reserved.CASES]
    plan = {"pins": {str(x): sha(x) for x in deps}, "baseline": old["baseline"], "code_gpu": 3, "math_gpu": 0,
            "cases": {f"dev_{k}": v for k, v in old["cases"].items()},
            "reserved_cases_sha256": ref["case_sha256"], "batch": old["batch"], "stops": old["stops"],
            "caps": {"dev_code": old["caps"]["code"], "dev_math": old["caps"]["math"],
                     "fixed_code_36": ref["caps"]["code"]},
            "scope": "All fixed arms run on the same GPU within a domain. The fit case is exposed development. "
                     "The 36 reserved code cases did not enter fitting. No result selects a physical arm.",
            "matched_item_draws": 20000, "seed": 61584}
    write_json(LOCK, plan)
    return plan


def specification(plan, role):
    if role == oracle.BASE:
        return plan["baseline"]
    model = READ(REPORT / f"{role}.json")
    verify(repair.LOCK, model["protocol_sha256"])
    verify(REPORT/"fit_margin.json", model["fit_sha256"])
    if model["parameters"] != plan["baseline"]["parameters"] or model["changed_tensors"] != [repair.READOUT]:
        raise ValueError("Unmatched physical parameters or tensor scope")
    return model


def cases_for(plan, domain):
    if domain == "fixed_code_36":
        verify(reserved.CASES, plan["reserved_cases_sha256"])
        return READ(reserved.CASES)["code"]
    return plan["cases"][domain]


def paths(role, domain):
    return WORK / f"{role}_{domain}.json", REPORT / f"{role}_{domain}_completion.json"


def evaluate(plan, role, domain, device):
    raw, stamp = paths(role, domain)
    if stamp.exists():
        receipt = READ(stamp)
        verify(LOCK, receipt["protocol_sha256"])
        verify(raw, receipt["raw_sha256"])
        return
    model = specification(plan, role)
    items = cases_for(plan, domain)
    settings = {"batch": plan["batch"], "stops": plan["stops"], "cap": plan["caps"][domain], "cases": items}
    if domain == "dev_math":
        rows = math_run.generate({"baseline": model, "settings": settings}, device)
    else:
        with patch.object(code, "cases_for", lambda _: items):
            rows = code.generate({"models": {role: model}, "settings": settings}, role, device)
    if [r["id"] for r in rows] != [q["id"] for q in items]:
        raise ValueError("Output order differs from the frozen inputs")
    write_json(raw, {"protocol_sha256": sha(LOCK), "rows": rows})
    counts = {k: sum(row[k] for row in rows) for k in ("strict", "correct")}
    counts["eos"] = sum(row["finish"] == "eos" for row in rows)
    write_json(stamp, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw), "gpu": device.index,
                       "n": len(rows), "counts": counts})
    print(domain, role, counts, flush=True)


@torch.inference_mode()
def diagnose(plan, device):
    old, selected = oracle.freeze(), repair.freeze()
    result = {}
    for role in ARMS:
        spec = specification(plan, role)
        net = oracle.parent.open_model(spec, device)
        tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        rows = {}
        for q in old["targets"]:
            if q["id"] in selected["wins"]:
                row = oracle.generate(net, tok, q, old)[0]
                fit = selected["wins"][q["id"]]
                end = fit["competitive_steps"][0]["generated_index"]+1
                row["freely_selected_fitted_target"] = row["tokens"][:end] == fit["branch_words"][:end]
                rows[q["id"]] = row
                print(role, q["id"], row["score"], row["freely_selected_fitted_target"], flush=True)
        result[role] = rows
        del net
    raw = WORK/"free_branch_diagnosis.json"
    write_json(raw, {"protocol_sha256": sha(LOCK), "rows": result})
    summary = {k: {i: {f: x[f] for f in ("strict", "finish", "score", "freely_selected_fitted_target")}
                   for i, x in rows.items()} for k, rows in result.items()}
    write_json(REPORT/"free_branch_diagnosis.json", {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw),
                                                     "gpu": device.index, "cases": summary})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("freeze", "code", "math", "diagnose"))
    args = cli.parse_args()
    plan = freeze()
    if args.operation != "freeze":
        gpu = plan["code_gpu"] if args.operation == "code" else plan["math_gpu"]
        with (repair.core.panel.WORK.parent/f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            device = torch.device(f"cuda:{gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.operation == "diagnose":
                diagnose(plan, device)
            else:
                domains = ("dev_code", "fixed_code_36") if args.operation == "code" else ("dev_math",)
                for role in (ARMS if args.operation == "code" else ARMS[:2]):
                    for domain in domains:
                        evaluate(plan, role, domain, device)
