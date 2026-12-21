"""Measure whether the same emitted digit allows a role-selective EOS writeback."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

from scripts import fit_olmo31_role_digit_writeback as digit
from scripts.ifeval_run import sha, verify, write_json

REPORT = digit.REPORT / "source_eos_transition"
LOCK, OUT = REPORT/"protocol.json", REPORT/"paired.json"


def freeze():
    if LOCK.exists():
        plan=digit.role.data.read(LOCK)
        for path,digest in plan["pins"].items():
            verify(Path(path),digest)
        return plan
    writeback=digit.freeze()
    result=digit.role.data.read(digit.RESULTS)
    verify(digit.LOCK,result["protocol_sha256"])
    raw=digit.role.data.read(digit.REPORT/"source_native.json")
    native={r["id"]:r for r in raw["math"]["fixed"]}
    conditions=[]
    for item in writeback["source"]:
        if item["role"]=="base_reworded":
            continue
        trace=native[item["id"]]
        for chosen in (item["target_id"],item["foil_id"]):
            conditions.append({"id":item["id"],"pair_id":item["pair_id"],"query_role":item["role"],"chosen":chosen,
                               "correct":chosen==item["target_id"],"was_native_first":trace["tokens"][:1]==[chosen],
                               "input_ids":item["input_ids"]+[chosen]})
    plan=writeback | {"pins":{str(f):sha(f) for f in (Path(__file__),digit.LOCK,digit.RESULTS,
                                                        digit.REPORT/"source_native.json")},
                        "conditions":conditions,
                        "scope":"Source-only counterfactual conditioning. The same digit is appended to each "
                                "role prompt, once correct and once incorrect. This measures the following "
                                "natural EOS readout on both cache histories and does not score those digits "
                                "as authentic generation. Project correct hidden states away from all wrong "
                                "digits and already-successful correct EOS hidden states. The single-target "
                                "EOS-row Cauchy–Schwarz bound is local to these fixed source states. "
                                "No writeback or holdout inference in this assay."}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(LOCK,plan)
    return plan


@torch.inference_mode()
def run(plan,gpu):
    if OUT.exists():
        result=digit.role.data.read(OUT)
        verify(LOCK,result["protocol_sha256"])
        return result
    rows=plan["conditions"]
    with digit.role.BASE.models.leases.gpu_lease(gpu) as device:
        model,_=digit.role.BASE.models.open_role(plan,"fixed_masked",device)
        hidden,scores=digit.streamed_actions(model,rows,plan)
        preferred=plan["stops"][0]
        normal=scores.clone()
        normal[:,plan["stops"]]=-torch.inf
        eos_margin=scores[:,preferred]-normal.amax(dim=1)
        natural_eos=torch.isin(scores.argmax(dim=1),torch.tensor(plan["stops"],device=device))
        guards=[j for j,r in enumerate(rows) if not r["correct"] or bool(natural_eos[j])]
        # Double precision avoids inflating small distinguishing components.
        wall=digit.protect_basis(hidden[guards].double(),plan["fit"]["svd_floor_relative"])
        wnorm=float(model.lm_head.weight[preferred].float().norm())
        two={}
        for j,row in enumerate(rows):
            two.setdefault((row["pair_id"],row["chosen"]),{})[row["correct"]]=(j,row)
        measures=[]
        for (ident,token),item in two.items():
            a,q=item[True]
            b,r=item[False]
            h=hidden[a].double()
            projected=h-(h@wall.T)@wall
            length=float(projected.norm())
            need=max(0.,0.125-float(eos_margin[a]))
            lower=need/(wnorm*length) if length else None
            measures.append({"id":ident,"digit_token":token,"correct_role":q["query_role"],
                             "correct_was_native_first":q["was_native_first"],
                             "incorrect_was_native_first":r["was_native_first"],
                             "correct_eos_margin":float(eos_margin[a]),"incorrect_eos_margin":float(eos_margin[b]),
                             "correct_eos_argmax":bool(natural_eos[a]),"incorrect_eos_argmax":bool(natural_eos[b]),
                             "same_digit_hidden_cosine":float(cosine_similarity(hidden[a],hidden[b],dim=0)),
                             "projected_norm_fraction":length/float(h.norm()),
                             "single_row_relative_frobenius_lower_bound":lower})
    outcomes=Counter(
        (q["correct_eos_argmax"],q["incorrect_eos_argmax"])
        for q in measures
    )
    result={"protocol_sha256":sha(LOCK),"gpu":gpu,"target_eos_id":preferred,"guard_rank":int(wall.shape[0]),
            "pairs":measures,"counts":{str(k):v for k,v in outcomes.items()}}
    write_json(OUT,result)
    print("same-digit EOS outcomes",result["counts"],"guard rank",wall.shape[0],flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,default=2)
    args=parser.parse_args()
    run(freeze(),args.gpu)
