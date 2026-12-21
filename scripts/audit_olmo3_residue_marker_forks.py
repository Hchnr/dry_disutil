"""Release residue fixes and matched alternatives from actual native code."""

import argparse
from pathlib import Path

import torch

from scripts import audit_olmo3_archive_prefix_bridge as bridge
from scripts import audit_olmo3_orientation_failure_semantics as census
from scripts import eval_olmo3_residue_marker_source as study
from scripts.ifeval_run import sha, verify, write_json


prior, native = study.prior, study.merge.native
MAX_RANK, MAX_GAP = 8, 3.


def inventory(mode):
    plan = study.freeze()
    if mode == "archive":
        records = [dict(q, stratum="wrapped") for q in prior.READ(census.panel.CASES)]
        receipts = [census.frozen_rows(study.merge.ROLE, shape)[:2] for shape in (4,1)]
        plan = plan | {"cap": census.panel.freeze()["cap"]}
    else:
        records = prior.READ(study.WORK / "source.json")
        receipts = []
        for shape in (4,1):
            path = study.REPORT / f"student_b{shape}.json"
            outcome = study.WORK / path.name
            verify(outcome, prior.pinned(path)["raw_sha256"])
            receipts.append((prior.READ(outcome)["rows"], path))
    return plan, records, receipts


def proposals(tok, records, receipts, scorer):
    pools = {}
    for case_number, case in enumerate(records):
        attempts = {}
        for shape, (rows, _) in zip((4,1), receipts, strict=True):
            row = rows[case_number]
            if case["id"] != row["id"]:
                raise ValueError("Natural source case IDs changed")
            if row["strict"] != (case["stratum"] == "literal"):
                continue
            text = tok.decode(row["tokens"], skip_special_tokens=False)
            for kind, edited in census.residue_edits(text):
                if kind != "wrap_marker" or scorer(case, edited)[0] != (case["stratum"] == "wrapped"):
                    continue
                new_tokens = census.retokenized_tail(tok, row["tokens"], edited)
                at = next((i for i,(a,b) in enumerate(zip(row["tokens"],new_tokens)) if a!=b), None)
                if at is not None:
                    start = case_number - case_number % shape
                    attempts[shape] = {"target": new_tokens[at], "offset": at, "lane": case_number-start,
                                       "batch": records[start:start+shape], "native": row["tokens"][at],
                                       "prefix": row["tokens"][:at]}
                    break
        if set(attempts) == {4,1}:
            pools[case["id"]] = {"stratum": case["stratum"], "family": case["pair"], "shapes": attempts}
    return pools


def capture(net, plan, raw, event):
    offset, target = event["offset"], event["target"]
    schedule = []
    for case in event["batch"]:
        trajectory = bridge.tokens(raw[case["id"]])
        if len(trajectory) > offset+1:
            trajectory = [*trajectory[:offset+1], plan["stops"][0]]
        schedule.append({"id": case["id"], "input_ids": case["input_ids"],
                         "kind": "preserve", "target": trajectory})
    sample = plan | {"calibration": [{"cohort": "residue_fork", "rows": schedule}]}
    steps, _, _, _ = native.capture(net, sample, torch.tensor([target], device=net.device), allow_conflicts=True)
    state = steps[offset]
    if not torch.equal(net.lm_head(state.hidden), state.loaded_logits):
        raise ValueError("Cached head did not reproduce full original BF16 logits")
    return state.loaded_logits[event["lane"], -1]


def interventions(net, tok, plan, spec, event, shape, raw):
    scores = capture(net, plan, raw, event)
    order = scores.float().argsort(descending=True,stable=True)[:MAX_RANK].tolist()
    target = event["target"]
    top = order[0]
    gap = float(scores[top]-scores[target])
    witness = {"offset": event["offset"], "top": top, "expected_top": event["native"],
               "target": target, "gap": gap, "rank": 1+int((scores > scores[target]).sum())+
               int((scores[:target] == scores[target]).sum())}
    if top != event["native"] or target not in order[1:] or gap > MAX_GAP or target in plan["stops"]:
        return witness
    control = next((a for a in order[1:] if a != target and a not in plan["stops"]
                    and scores[top]-scores[a] <= MAX_GAP), None)
    for label, token in (("wrap",target), ("foil",control)):
        if token is None:
            continue
        context = plan | {"mutable": [token], "max_rank": MAX_RANK, "max_gap": MAX_GAP}
        arm = bridge.generate(net,tok,context,spec,shape,bridge=(event["prefix"],[token],1,None))
        if arm["forced_steps"] and arm["forced_steps"][0]["offset"] != event["offset"]:
            raise ValueError("The intervention unexpectedly moved the decision")
        witness[label] = {k:arm[k] for k in ("strict","terminal","tokens","forced_steps","blocker")}
    return witness


@torch.inference_mode()
def run(mode, gpu):
    plan, records, sealed = inventory(mode)
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        model, tok = prior.model(plan,study.STUDENT,device)
        candidates = proposals(tok, records, sealed, study.panel.runner.source.panel.program_score)
        chosen = {}
        for case, row in candidates.items():
            chosen[case] = {"stratum": row["stratum"], "family": row["family"], "geometries": {}}
            for shape,(old,_) in zip((4,1),sealed,strict=True):
                event = row["shapes"][shape]
                spec = {"id":case,"batch":event["batch"],"lane":event["lane"]}
                measurement = interventions(model,tok,plan,spec,event,shape,{r["id"]:r for r in old})
                chosen[case]["geometries"][str(shape)] = measurement
                print(case,shape,{k:v for k,v in measurement.items() if k not in ("wrap","foil")},
                      {k:(bool(v["forced_steps"]),v["strict"]) for k,v in measurement.items()
                       if k in ("wrap","foil")},flush=True)
    def certified(case):
        return case["stratum"] == "wrapped" and all(
            r.get("wrap",{}).get("strict") and r["wrap"]["forced_steps"] and
            r.get("foil",{}).get("forced_steps") and not r["foil"]["strict"] for r in case["geometries"].values())

    families = sorted({r["family"] for r in chosen.values() if certified(r)})
    pins = {str(f):sha(f) for f in (Path(__file__), Path(census.__file__), study.LOCK, *(r for _,r in sealed))}
    result = {"pins":pins,"mode":mode,"gpu":gpu,"accepted_families":families,"calibration_gate":len(families)>=2,
              "max_rank":MAX_RANK,"max_gap":MAX_GAP,"results":chosen}
    write_json(study.REPORT/f"{mode}_forks.json",result)
    print(mode,"accepted independent families:",families,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("archive","source"))
    cli.add_argument("--gpu",type=int,default=6)
    args=cli.parse_args()
    run(args.mode,args.gpu)
