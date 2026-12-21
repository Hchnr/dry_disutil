"""Check the bounded teacher result against existing full HumanEval and official GSM8K."""

import argparse
from pathlib import Path

import torch

from scripts import eval_olmo31_order_role_regression as history
from scripts import eval_olmo31_quantity_bounded_residual as evaluation
from scripts import olmo31_quantity_retrieval_cases as design
from scripts.ifeval_run import sha, verify, write_json

REPORT = evaluation.REPORT
LOCK = REPORT / "utility_protocol.json"
READ = design.previous.data.read
PANELS = ("gsm8k","humaneval")


def freeze():
    if LOCK.exists():
        result = READ(LOCK)
        for p,digest in result["pins"].items():
            verify(Path(p),digest)
        return result
    evaluation.freeze()
    math = history.design.earlier.math
    math.freeze()
    code_settings = history.design.earlier
    code_settings.freeze()
    references = {"gsm8k": math.REPORT / "fixed_masked.json",
                  "humaneval":code_settings.control.archived("fixed_masked","human")}
    inputs = (evaluation.LOCK, Path(__file__), math.LOCK, code_settings.LOCK, *references.values())
    setup = {"pins":{str(q):sha(q) for q in inputs},"references":{k:str(q) for k,q in references.items()},
             "scope":"Run the standard 36 official math and all 164 HumanEval functions on the physical "
                     "true-teacher checkpoint. Compare exact task IDs and actual EOS or function tests "
                     "under the existing frozen evaluation policy. No utility data enter model selection."}
    write_json(LOCK,setup)
    return setup


def counts(reference, candidate):
    native = {q["id"]:q for q in reference}
    current = {q["id"]:q for q in candidate}
    if list(native) != list(current):
        raise ValueError("The official evaluation IDs or execution order changed")
    answer = {}
    for key in ("correct","strict"):
        def get(q):
            return q[key] if key in q else q["correct"] and q["eos"]
        old, new = [set(k for k,q in values.items() if get(q)) for values in (native,current)]
        answer[key] = {"baseline":len(old),"candidate":len(new),"gains":sorted(new-old),"losses":sorted(old-new)}
    return answer


@torch.inference_mode()
def run(panels, gpu):
    lock, evalplan = freeze(), evaluation.freeze()
    todo = [p for p in panels if not (REPORT / f"teacher_right_{p}_utility.json").exists()]
    if not todo:
        return
    native = design.previous.BASE.models
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net,tok = native.open_role(evalplan,"teacher_right",device)
        for task in todo:
            if task == "gsm8k":
                rows, ref = history.generate_math(net,tok)
            else:
                rows, ref = history.generate_code(net,tok,evalplan["stops"])
            base = READ(Path(lock["references"][task]))["rows"]
            paired = counts(base,rows)
            refs = (LOCK,ref,Path(lock["references"][task]))
            result = {"pins":{str(p):sha(p) for p in refs},"panel":task,"rows":rows,"pairs":paired}
            write_json(REPORT / f"teacher_right_{task}_utility.json",result)
            print(task,len(rows),paired,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels",nargs="+",choices=PANELS,default=PANELS)
    parser.add_argument("--gpu",type=int,choices=(3,4),required=True)
    args = parser.parse_args()
    run(args.panels,args.gpu)
