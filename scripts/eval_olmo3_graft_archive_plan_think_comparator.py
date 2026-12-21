"""Measure an untreated Think reference on the fixed old plan-screen questions."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo3_graft_archive_plan_complement as study
from scripts import olmo3_reciprocal_teacher_panel as teacher_panel
from scripts.ifeval_run import sha, verify, write_json


SPEC = Path("reports/delta_geometry/olmo3_think_complementarity/reciprocal_teacher_execution/protocol.json")
ORIGINAL = study.REPORT / "think_reference_protocol.json"
LOCK = study.REPORT / "think_reference_runtime_protocol.json"
OUT = study.REPORT / "think_reference.json"


def freeze():
    parent = study.freeze()
    if LOCK.exists():
        plan = study.PILOT.READ(LOCK)
        for p,digest in plan["pins"].items():
            verify(Path(p),digest)
        return plan
    spec = study.PILOT.READ(SPEC)["models"]["think"]
    original = study.PILOT.READ(study.OLD/"plan.json")
    canonical_path = Path(original["canonical_tokenizer"])
    think_path = Path(spec["path"])/"tokenizer.json"
    verify(think_path,spec["tokenizer_sha256"])
    canonical, think = (Tokenizer.from_file(str(p)) for p in (canonical_path,think_path))
    for q in parent["cases"]:
        if any(canonical.id_to_token(i) != think.id_to_token(i) for i in q["input_ids"]):
            raise ValueError(f"Think uses different token meanings on the prompt for {q['id']}")
    plan = {"pins": {str(p):sha(p) for p in (Path(__file__),Path(teacher_panel.__file__),study.LOCK,SPEC,
                                             ORIGINAL,canonical_path,think_path)},
            "cases": parent["cases"], "cap": parent["cap"], "stops": parent["stops"], "spec": spec, "batch": 4,
            "scope": "Descriptive same-prompt native Think reference on the already selected nine Math3.1 donor "
                     "development questions. Native batch groups distinct cases. No candidate fitting, dataset "
                     "selection, or causal attribution from differences between reference geometries.",
            "runtime_correction": "Use the original teacher-panel full-checkpoint loader because the compiled "
                                  "student loader expects a files manifest. No native reference was run earlier."}
    original_plan=study.PILOT.READ(ORIGINAL)
    if any(plan[key]!=original_plan[key] for key in ("cases","cap","stops","spec","batch")):
        raise ValueError("The loader correction cannot alter the reference comparison")
    write_json(LOCK,plan)
    print("think reference registered",sha(LOCK),flush=True)
    return plan


@torch.inference_mode()
def run(plan,gpu):
    if OUT.exists():
        verify(LOCK,study.PILOT.READ(OUT)["protocol_sha256"])
        return
    started = monotonic()
    with study.PILOT.graft.prior.gpu_lease(gpu) as device:
        net, tok = teacher_panel.open_role({"models":{"think":plan["spec"]}},"think",device)
        if net.dtype!=torch.bfloat16 or sum(p.numel() for p in net.parameters())!=plan["spec"]["parameters"]:
            raise ValueError("Unexpected Think physical checkpoint")
        rows=[]
        with olmo_layer_rope(net):
            for start in range(0,len(plan["cases"]),plan["batch"]):
                rows.extend(study.PILOT.TRIAL.run_batch(net,tok,plan["cases"][start:start+plan["batch"]],plan))
                print("Think",len(rows),[study.PILOT.status(r) for r in rows],round(monotonic()-started,1),flush=True)
    raw = study.WORK/"think_reference.json"
    write_json(raw,{"protocol_sha256":sha(LOCK),"rows":rows,"gpu":gpu})
    write_json(OUT,{"protocol_sha256":sha(LOCK),"raw_sha256":sha(raw),"gpu":gpu,
                    "counts":Counter(study.PILOT.status(r) for r in rows),
                    "rows":[{"id":r["id"]}|study.PILOT.brief(r) for r in rows]})
    print(sha(OUT),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("--gpu",type=int,choices=(2,3),default=3)
    args=parser.parse_args()
    config=freeze()
    if args.stage=="run":
        run(config,args.gpu)
