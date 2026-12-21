"""Score Math3.1 on the already frozen arithmetic prompts as a native reference."""

import argparse
from pathlib import Path

import torch

from scripts import olmo3_archived_math_ffn_route as routing
from scripts.ifeval_run import sha, verify, write_json

REFERENCE = routing.REPORT / "dense_reference_protocol.json"
OUTPUT = routing.REPORT / "dense_reference.json"


def freeze():
    if not REFERENCE.exists():
        write_json(REFERENCE,{"route_protocol_sha256":sha(routing.LOCK),"script_sha256":sha(Path(__file__)),
                              "role":"math31","purpose":"Independent native termination reference on exactly the same "
                                                       "registered prompts, cap, token scoring and same-card question assignment."})
    plan = routing.BENCH.read(REFERENCE)
    verify(routing.LOCK,plan["route_protocol_sha256"])
    verify(Path(__file__),plan["script_sha256"])


def path_for(gpu):
    return routing.WORK/f"dense_reference_gpu{gpu}.json"


@torch.inference_mode()
def run(plan,gpu):
    path = path_for(gpu)
    if path.exists():
        verify(REFERENCE,routing.BENCH.read(path)["reference_sha256"])
        return
    model,tok = routing.PANEL.open_role({"models":plan["teachers"]},"math31",torch.device(f"cuda:{gpu}"))
    rows = []
    with routing.memo.proof.action.steppable(model) as step:
        for case in plan["cases"][gpu-3::2]:
            entry = routing.decode(step,tok,case,step(case["input_ids"]),plan)
            rows.append({"id":case["id"],**entry})
            print(gpu,case["id"],entry["exact"],entry["strict"],flush=True)
    write_json(path,{"reference_sha256":sha(REFERENCE),"gpu":gpu,"rows":rows})


def summarize(plan):
    rows,digests = [],{}
    for gpu in (3,4):
        path = path_for(gpu)
        value = routing.BENCH.read(path)
        verify(REFERENCE,value["reference_sha256"])
        if [r["id"] for r in value["rows"]]!=[q["id"] for q in plan["cases"][gpu-3::2]]:
            raise ValueError("Native reference used a different question order")
        rows.extend(value["rows"])
        digests[str(path)] = sha(path)
    result = {"reference_sha256":sha(REFERENCE),"raw_sha256":digests,"n":len(rows),
              "eos":sum(r["terminal"] is not None for r in rows),"exact":sum(r["exact"] for r in rows),
              "strict":sum(r["strict"] for r in rows)}
    write_json(OUTPUT,result)
    print(result,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","report"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    args = parser.parse_args()
    plan = routing.freeze()
    freeze()
    if args.mode=="freeze":
        return
    if args.mode=="report":
        summarize(plan)
        return
    if args.gpu is None:
        parser.error("Probe requires --gpu")
    with routing.TRIAL.device_lease(args.gpu):
        run(plan,args.gpu)


if __name__ == "__main__":
    main()
