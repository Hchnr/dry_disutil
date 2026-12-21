"""Cold-replay the fixed one-sixteenth arithmetic dose on already evaluated panels."""

import argparse
from math import isclose
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from drydistill.olmo_rope import olmo_layer_rope
from scripts import compare_olmo31_unit_same_tensor_controls as controls
from scripts import eval_olmo31_period_binding_variants as period
from scripts import eval_olmo31_unit_semantics_held as official
from scripts import fit_olmo31_unit_attention as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.source.REPORT / "one_sixteenth_followup"
WORK = fit.source.WORK / "one_sixteenth_followup"
LOCK, MODEL, COLD, OUT = (REPORT / name for name in ("protocol.json", "materialized.json", "cold.json", "paired.json"))
CHECKPOINT = WORK / "candidate"
DOSE = 1 / 16
PANELS = {"official_test": official, "period_variants": period}


def freeze():
    if LOCK.exists():
        plan = fit.source.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    record = fit.source.read(controls.OUT)
    verify(controls.LOCK, record["protocol_sha256"])
    old_cold = fit.source.read(fit.QUALIFICATION)
    verify(fit.MODEL, old_cold["model_sha256"])
    old_trial = record["controls"][f"writeback_{DOSE:g}"]
    if not old_cold["cold_source_preserved"] or not all(
        row["exact_native_prefix"] and row["native_trace"]["strict"] for row in old_trial["cases"]
    ):
        raise ValueError("The prespecified dose has no qualified one-tensor source precedent")
    pins = [Path(__file__), fit.MODEL, fit.QUALIFICATION, fit.source.LOCK, fit.evidence.LOCK, fit.evidence.OUT,
            controls.LOCK, controls.OUT]
    for module in PANELS.values():
        module.freeze()
        pins.extend([module.LOCK, module.REPORT / "fixed_masked.json", module.REPORT / "unit_candidate.json"])
    plan = {"pins": {str(path): sha(path) for path in pins}, "dose": DOSE, "source_precedent": old_trial,
            "scope": "Replay the source-qualified 1/16 dose using the stored full BF16 difference, with no "
                     "adjustment from either panel. The same 36 official and 24 billing prompts were already "
                     "evaluated at full dose. This is a separately labeled sensitivity follow-up."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("fixed low-dose follow-up protocol", sha(LOCK), flush=True)
    return plan


@torch.inference_mode()
def materialize(plan):
    if MODEL.exists():
        record = fit.source.read(MODEL)
        verify(LOCK, record["fit_protocol_sha256"])
        verify(CHECKPOINT / "model.safetensors", record["weights_sha256"])
        return record
    old = fit.source.read(fit.MODEL)
    source = fit.source.freeze()
    origin = Path(source["models"]["fixed_masked"]["path"]) / "model.safetensors"
    fitted = fit.CHECKPOINT / "model.safetensors"
    verify(origin, old["parent_weights_sha256"])
    verify(fitted, old["weights_sha256"])
    key = old["changed_tensor"]
    with (
        safe_open(origin, framework="pt", device="cpu") as original,
        safe_open(fitted, framework="pt", device="cpu") as full_dose,
    ):
        base = original.get_tensor(key).float()
        learned = full_dose.get_tensor(key).float() - base
    rounded = (base + plan["dose"] * learned).to(torch.bfloat16)
    actual = rounded.float() - base
    norm = float(torch.linalg.vector_norm(actual, dtype=torch.float64) /
                 torch.linalg.vector_norm(base, dtype=torch.float64))
    if not isclose(norm, plan["source_precedent"]["relative_frobenius"], rel_tol=1.e-5, abs_tol=1.e-9):
        raise ValueError(f"Stored BF16 replay dose does not match the GPU source precedent: {norm}")
    with patch.multiple(fit, CHECKPOINT=CHECKPOINT, MODEL=MODEL, LOCK=LOCK, WORK=WORK):
        record = fit.materialize(source, int(key.split(".")[2]), rounded)
    record.update(full_dose_receipt_sha256=sha(fit.MODEL), full_dose_weights_sha256=old["weights_sha256"],
                  reconstruction_dose=plan["dose"], actual_relative_frobenius=norm)
    write_json(MODEL, record)
    print(record, flush=True)
    return record


@torch.inference_mode()
def cold(plan, gpu):
    if COLD.exists():
        record = fit.source.read(COLD)
        verify(LOCK, record["protocol_sha256"])
        verify(MODEL, record["model_sha256"])
        return record
    source = fit.source.freeze()
    weight = fit.source.read(MODEL)
    verify(LOCK, weight["fit_protocol_sha256"])
    verify(fit.evidence.FRAMES, fit.source.read(fit.evidence.OUT)["frame_sha256"])
    inputs = torch.load(fit.evidence.FRAMES, weights_only=True)
    expected = {row["id"]:row for row in plan["source_precedent"]["cases"]}
    config = source | {"models": source["models"] | {"fixed_masked": weight}}
    with fit.BASE.models.leases.gpu_lease(gpu) as device:
        model, tok = fit.BASE.models.open_role(config, "fixed_masked", device)
        rows = fit.tests(model, tok, [inputs[k] for k in expected], fit.evidence.freeze())
    assert all(row["exact_prefix"] and row["trace"]["strict"] and
               fit.PILOT.brief(row["trace"]) == expected[row["id"]]["native_trace"] for row in rows), (
        "Cold low-dose trajectory did not reproduce the source precedent"
    )
    record = {"protocol_sha256":sha(LOCK),"model_sha256":sha(MODEL),"gpu":gpu,
              "source_replay":rows,"cold_source_preserved":True}
    write_json(COLD, record)
    for row in rows:
        print("cold BF16 source", row["id"], fit.PILOT.brief(row["trace"]), flush=True)
    return record


@torch.inference_mode()
def evaluate(panel, gpu):
    receipt = fit.source.read(COLD)
    verify(LOCK, receipt["protocol_sha256"])
    verify(MODEL, receipt["model_sha256"])
    if not receipt["cold_source_preserved"]:
        raise ValueError("Cold source replay did not pass")
    settings = PANELS[panel].freeze()
    path = REPORT / f"{panel}.json"
    if path.exists():
        result = fit.source.read(path)
        verify(LOCK, result["followup_sha256"])
        verify(MODEL, result["model_sha256"])
        return result
    model_plan = settings | {"models": settings["models"] | {"fixed_masked":fit.source.read(MODEL)}}
    rows = []
    with fit.BASE.models.leases.gpu_lease(gpu) as device:
        model,tok = fit.BASE.models.open_role(model_plan,"fixed_masked",device)
        with olmo_layer_rope(model):
            for start in range(0,len(settings["cases"]),settings["batch"]):
                batch = settings["cases"][start:start+settings["batch"]]
                rows.extend(fit.PILOT.TRIAL.run_batch(model,tok,batch,settings))
                print(panel,"one-sixteenth",len(rows),flush=True)
    result = {"protocol_sha256":sha(PANELS[panel].LOCK),"followup_sha256":sha(LOCK),
              "model_sha256":sha(MODEL),"gpu":gpu,"rows":rows}
    write_json(path,result)
    return result


def summarize():
    measures = {}
    for panel, module in PANELS.items():
        settings = module.freeze()
        names = ("fixed", "full_dose", "one_sixteenth")
        paths = (module.REPORT/"fixed_masked.json",module.REPORT/"unit_candidate.json",REPORT/f"{panel}.json")
        reads = [fit.source.read(path) for path in paths]
        for record in reads:
            verify(module.LOCK, record["protocol_sha256"])
        verify(LOCK, reads[-1]["followup_sha256"])
        verify(MODEL, reads[-1]["model_sha256"])
        rows = []
        for case,*arms in zip(settings["cases"],*(record["rows"] for record in reads),strict=True):
            if any(r["id"] != case["id"] for r in arms):
                raise ValueError("Follow-up case order drifted")
            row = {"id":case["id"],"family":case["family"]}
            for name, arm in zip(names, arms, strict=True):
                row[name] = {"strict":arm["strict"],"correct":arm["correct"],"eos":arm["terminal"] in settings["stops"],
                             "answer":arm["answer"],"length":len(arm["tokens"])+(arm["terminal"] is not None)}
            rows.append(row)
        summaries = {}
        for family in ("all", *sorted({r["family"] for r in rows})):
            cohort = [r for r in rows if family == "all" or r["family"] == family]
            summaries[family] = {"n":len(cohort)} | {
                role:{metric:sum(q[role][metric] for q in cohort) for metric in ("strict","correct","eos")}
                for role in names
            }
        paired = {
            role: {
                "gains":[r["id"] for r in rows if r[names[-1]]["strict"] and not r[role]["strict"]],
                "losses":[r["id"] for r in rows if r[role]["strict"] and not r[names[-1]]["strict"]],
                "eos_gains":[r["id"] for r in rows if r[names[-1]]["eos"] and not r[role]["eos"]],
                "eos_losses":[r["id"] for r in rows if r[role]["eos"] and not r[names[-1]]["eos"]]
            }
            for role in names[:-1]
        }
        measures[panel] = {"raw_sha256":{role:sha(path) for role,path in zip(names,paths,strict=True)},
                           "summaries":summaries,"paired":paired,"rows":rows}
        print(panel,summaries,paired,flush=True)
    write_json(OUT,{"protocol_sha256":sha(LOCK),"model_sha256":sha(MODEL),"panels":measures})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("materialize","cold","evaluate","summarize"))
    parser.add_argument("--panel",choices=PANELS,default="official_test")
    parser.add_argument("--gpu",type=int,default=1)
    args = parser.parse_args()
    protocol = freeze()
    if args.stage == "materialize":
        torch.set_num_threads(4)
        materialize(protocol)
    elif args.stage == "cold":
        cold(protocol,args.gpu)
    elif args.stage == "evaluate":
        evaluate(args.panel,args.gpu)
    else:
        summarize()
