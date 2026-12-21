"""Measure whether a source-only month-boundary edit carries to new schedules."""

import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import fit_olmo31_unit_attention as fit
from scripts import probe_olmo31_unit_semantics as source
from scripts.ifeval_run import sha, verify, write_json

REPORT = source.REPORT / "period_variants"
LOCK, OUT = REPORT / "protocol.json", REPORT / "paired.json"
NUMBERS = (
    (18, 6, 4, 12), (24, 8, 5, 10), (33, 6, 5, 21),
    (27, 7, 4, 7), (21, 7, 5, 12), (36, 9, 6, 15),
    (42, 8, 4, 14), (24, 8, 6, 15), (15, 6, 4, 19),
    (45, 10, 7, 20), (39, 10, 5, 17), (48, 9, 6, 16),
)
ORDINAL = {4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh"}
ROLES = ("fixed_masked", "unit_candidate")


def freeze():
    if LOCK.exists():
        plan = source.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    settings = source.freeze()
    model = settings["models"]["fixed_masked"]
    tok = Tokenizer.from_file(str(Path(model["path"]) / "tokenizer.json"))
    data = []
    seen = {source.original.template(q["question"]) for q in settings["cases"]}
    truth_questions = {q["question"] for q in source.read_author()}
    for i, (monthly, duration, surcharge_month, surcharge) in enumerate(NUMBERS):
        month = ORDINAL[surcharge_month]
        close = (
            f"Mandy’s phone data plan charges ${monthly} per month for data. Her first month, she got a promotional "
            f"rate of one-third the normal price. However, in the {month} month she went over her data limit and was "
            f"charged an extra fee of ${surcharge}. How much did Mandy pay in the first {duration} months for data?"
        )
        paraphrase = (
            f"Ravi reviewed his first {duration} invoices for an online storage subscription. A full month cost "
            f"${monthly}, but his introductory first invoice was only one-third of that price. His {month} invoice "
            f"included an additional ${surcharge} overage charge. What did all {duration} invoices cost together?"
        )
        bills = [Fraction(monthly, 3) if billing_month == 1 else
                 Fraction(monthly + surcharge * int(billing_month == surcharge_month))
                 for billing_month in range(1, duration + 1)]
        expected = Fraction(monthly, 3) + monthly * (duration - 1) + surcharge
        if sum(bills) != expected or surcharge_month < 2 or surcharge_month >= duration:
            raise ValueError("Variant uses an invalid billing schedule")
        for family, text in (("same_wording_new_numbers", close), ("different_wording_new_numbers", paraphrase)):
            if text in truth_questions:
                raise ValueError("A synthetic variant exactly overlaps author train")
            if family == "different_wording_new_numbers" and source.original.template(text) in seen:
                raise ValueError("A reworded variant overlaps the original source wording")
            ids = tok.encode(source.original.PREFIX + text + "\n\nSolution:\n", add_special_tokens=False).ids
            data.append({"id": f"unit-bills-{family}-{i}", "family": family, "question": text, "input_ids": ids,
                         "gold": str(expected), "invoices": [str(value) for value in bills]})
    data.sort(key=lambda q: sha256(f"monthly-variant-replay-v1/{q['id']}".encode()).digest())
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = {"pins": {str(path):sha(path) for path in (Path(__file__),source.LOCK)}, "cases":data,
            "models":settings["models"], "batch":settings["batch"], "cap":512, "stops":settings["stops"],
            "scope":"Freeze before any physical fit validation. The same-wording and paraphrased arms each vary "
                    "the costs, horizon and surcharge month. Conditioned on the discovered source mechanism. "
                    "Never used to choose the layer, fit the update or select a held-test candidate."}
    write_json(LOCK,plan)
    print("synthetic mechanism input-only lock",len(data),sha(LOCK),flush=True)
    return plan


@torch.inference_mode()
def evaluate(plan, role, gpu):
    receipt = source.read(fit.QUALIFICATION)
    if not receipt["cold_source_preserved"]:
        raise ValueError("Require a verified physical checkpoint before evaluating variants")
    verify(fit.MODEL, receipt["model_sha256"])
    path = REPORT / f"{role}.json"
    if path.exists():
        result = source.read(path)
        verify(LOCK, result["protocol_sha256"])
        verify(fit.MODEL, result["model_sha256"])
        return result
    models = plan["models"] | {"unit_candidate":source.read(fit.MODEL)}
    rows = []
    with source.original.models.leases.gpu_lease(gpu) as device:
        model, tok = source.original.models.open_role(plan | {"models":models}, role, device)
        with olmo_layer_rope(model):
            for start in range(0,len(plan["cases"]),plan["batch"]):
                rows.extend(source.original.prior.TRIAL.run_batch(model,tok,plan["cases"][start:start+plan["batch"]],
                                                                  plan))
                print("billing variants",role,len(rows),flush=True)
    result = {"protocol_sha256":sha(LOCK),"model_sha256":sha(fit.MODEL),"gpu":gpu,"rows":rows}
    write_json(path,result)
    return result


def paired(plan):
    paths = {role:REPORT / f"{role}.json" for role in ROLES}
    readouts = {role:source.read(path) for role,path in paths.items()}
    for result in readouts.values():
        verify(LOCK,result["protocol_sha256"])
        verify(fit.MODEL,result["model_sha256"])
    rows = []
    for case,a,b in zip(plan["cases"],*(result["rows"] for result in readouts.values()),strict=True):
        if case["id"] != a["id"] or case["id"] != b["id"]:
            raise ValueError("Paired synthetic schedules drifted")
        rows.append({"id":case["id"],"family":case["family"],"base_strict":a["strict"],"candidate_strict":b["strict"],
                     "base_answer":a["answer"],"candidate_answer":b["answer"],"gold":case["gold"]})
    report = {"protocol_sha256":sha(LOCK),"raw_sha256":{role:sha(p) for role,p in paths.items()},"rows":rows,
              "wins":[q["id"] for q in rows if q["candidate_strict"] and not q["base_strict"]],
              "losses":[q["id"] for q in rows if q["base_strict"] and not q["candidate_strict"]]}
    write_json(OUT,report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","run","paired"))
    parser.add_argument("--role", choices=ROLES, default=ROLES[0])
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    config = freeze()
    if args.stage == "run":
        evaluate(config,args.role,args.gpu)
    elif args.stage == "paired":
        paired(config)
