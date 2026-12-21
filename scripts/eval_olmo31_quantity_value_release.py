"""Release a single verified residual intervention into complete source generations."""

import argparse
from pathlib import Path

import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_quantity_value_transport as causal
from scripts import eval_olmo31_quantity_retrieval_query as outcome
from scripts import olmo31_quantity_retrieval_cases as design
from scripts.ifeval_run import sha, verify, write_json

REPORT = causal.REPORT
LOCK = REPORT / "release_protocol.json"
RESULT = REPORT / "native_release.json"
READ = design.previous.data.read
KEYS = ("native", "teacher_right", "teacher_wrong", "receiver_right")


def freeze():
    if LOCK.exists():
        old = READ(LOCK)
        for key,digest in old["pins"].items():
            verify(Path(key), digest)
        return old
    diagnostic = READ(causal.OUT)
    verify(causal.LOCK, diagnostic["protocol_sha256"])
    candidates = [x for x in diagnostic["paths"] if x["kind"] == "layer_residual"]
    candidate = max(candidates, key=lambda t: (t["arms"]["teacher_right"]["base_wins"],
                    -t["arms"]["teacher_wrong"]["base_wins"], -t["dose"], -t["layer"]))
    refs = (Path(__file__), causal.LOCK, causal.OUT, design.LOCK)
    result = {"pins": {str(p):sha(p) for p in refs}, "chosen": [candidate["layer"],candidate["dose"]],
              "scope": "Select the source complete-residual intervention with most correct initial first "
                       "choices, fewest equal-dose teacher-wrong correct choices, smaller dose and earlier "
                       "layer. With the same source original-role case order, provide one intervention to "
                       "the final prefill token only. Run ordinary native greedy after that point with "
                       "actual EOS and numerical values. Do not use this followup to select any physical "
                       "candidate or view held outcomes. Capture only source and matched controls."}
    write_json(LOCK,result)
    return result


@torch.inference_mode()
def run(gpu):
    lock, plan = freeze(), design.freeze()
    if RESULT.exists():
        verify(LOCK, READ(RESULT)["protocol_sha256"])
        return
    layer,dose = lock["chosen"]
    cases = [q for q in design.load_cases(plan, "source") if q["role"] in design.BASE_ROLE]
    source = causal.load("fixed_masked", "source")
    anchors = {role: causal.load(role, "anchor") for role in design.MODELS}
    moves = causal.direction((layer,"layer_residual"),source,anchors,cases)
    moves = {"native": torch.zeros_like(moves["teacher_right"])} | moves
    native = design.previous.BASE.models
    checks = {}
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net,tok = native.open_role(plan,"fixed_masked",device)
        with olmo_layer_rope(net):
            for label in KEYS:
                rows = []
                for start in range(0,len(cases),plan["batch"]):
                    block = cases[start:start + plan["batch"]]
                    offset = moves[label][start:start+len(block)].to(device)*dose
                    with causal.intervene(net,layer,"layer_residual",offset):
                        raw = design.previous.TRIAL.run_batch(net,tok,block,plan)
                    rows.extend(outcome.single_record(q,r) for q,r in zip(block,raw,strict=True))
                checks[label] = {"first":sum(q["first_correct"] for q in rows),
                      "correct":sum(q["correct"] for q in rows), "strict":sum(q["strict"] for q in rows),
                      "eos":sum(q["terminal"] is not None for q in rows), "rows":rows}
                print(label,{k:v for k,v in checks[label].items() if k!="rows"},flush=True)
    write_json(RESULT,{"protocol_sha256":sha(LOCK),"gpu":gpu,"arms":checks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args = parser.parse_args()
    if args.stage=="freeze":
        freeze()
    else:
        if args.gpu is None:
            parser.error("run requires GPU")
        run(args.gpu)
