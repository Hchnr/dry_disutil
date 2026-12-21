"""Decompose same-prefix terminal score gaps in aligned OLMo final coordinates."""

import argparse
from pathlib import Path
from statistics import median

import torch

from scripts import olmo3_short_math_action_fit as action
from scripts import olmo3_short_math_action_transfer as trial
from scripts import olmo3_short_math_answer_boundary as boundary
from scripts.ifeval_run import sha, verify, write_json

OUTPUT = boundary.REPORT / "terminal_geometry.json"


def observe(model, q, tokens, offset):
    with boundary.hidden_states(model) as captured:
        row = boundary.suffix_scores(model,q,tokens,[offset])[0]
    return row,captured[0][0].float()


def decompose(q, teacher_role, student, teacher, support, prefix):
    key = q["id"]
    student_tokens = support["student"][key]["tokens"]
    teacher_tokens = support[teacher_role][key]["tokens"]
    logits_student, hs = observe(student,q,student_tokens,prefix)
    logits_teacher, ht = observe(teacher,q,student_tokens,prefix)
    logits_on_policy,_ = observe(teacher,q,teacher_tokens,len(teacher_tokens))
    eos = boundary.EOS
    peers = logits_student.clone()
    peers[eos] = -torch.inf
    rival = int(peers.argmax())
    ws = student.lm_head.weight[rival].float()-student.lm_head.weight[eos].float()
    wt = teacher.lm_head.weight[rival].float()-teacher.lm_head.weight[eos].float()
    source_valid = support[teacher_role][key]["terminal"] == eos
    if not source_valid:
        raise ValueError("True native source stop differs from same-prefix EOS probe")
    weight_component = float(torch.dot(wt-ws,(hs+ht)/2))
    activation_component = float(torch.dot((ws+wt)/2,ht-hs))
    measured_student = float(logits_student[rival]-logits_student[eos])
    measured_teacher = float(logits_teacher[rival]-logits_teacher[eos])
    return {"id": key,"offset": prefix,"rival": rival,"student_fixed_rival_gap": measured_student,
            "teacher_fixed_rival_gap": measured_teacher, "teacher_max_rival_gap": float(logits_teacher.max()-logits_teacher[eos]),
            "weight_contribution": weight_component,"activation_contribution": activation_component,
            "bf16_rounding_residual": measured_teacher-measured_student-weight_component-activation_component,
            "same_prefix_activation_cosine": float(torch.nn.functional.cosine_similarity(hs,ht,dim=0)),
            "same_prefix_pair_weight_cosine": float(torch.nn.functional.cosine_similarity(ws,wt,dim=0)),
            "teacher_native_terminal_top_rank_in_prefill": 1+int((logits_on_policy>logits_on_policy[eos]).sum()),
            "teacher_native_completion_length": len(teacher_tokens)+1}


@torch.inference_mode()
def audit(plan,gpu):
    raw = trial.bench.read(boundary.FIT)
    verify(boundary.LOCK,raw["protocol_sha256"])
    q_by_id = {q["id"]: q for q in plan["support"]}
    roles = ("student", "math31", "think")
    support = {role: action.scores_by_id(plan,role) for role in roles}
    dev = torch.device(f"cuda:{gpu}")
    student,_ = trial.open_role(plan,"student",dev)
    result = {"protocol_sha256": sha(trial.LOCK),"answer_boundary_sha256": sha(boundary.FIT),
              "implementation_sha256": sha(Path(__file__)), "gpu": gpu,"roles": {}}
    for role in roles[1:]:
        teacher,_ = trial.open_role(plan,role,dev)
        rows = [decompose(q_by_id[key],role,student,teacher,support,states[0]["offset"])
                for key,states in raw["boundaries"].items() if role in states[0]["teacher_gaps"]]
        del teacher
        torch.cuda.empty_cache()
        columns = ("student_fixed_rival_gap","teacher_fixed_rival_gap","teacher_max_rival_gap","weight_contribution",
                   "activation_contribution","bf16_rounding_residual","same_prefix_activation_cosine",
                   "same_prefix_pair_weight_cosine","teacher_native_terminal_top_rank_in_prefill")
        result["roles"][role] = {"n": len(rows),"medians": {name:median(r[name] for r in rows) for name in columns},
                                 "larger_absolute_activation_term": sum(abs(r["activation_contribution"]) >
                                                                         abs(r["weight_contribution"]) for r in rows),
                                 "teacher_native_top1_prefill": sum(r["teacher_native_terminal_top_rank_in_prefill"] == 1
                                                                  for r in rows), "rows": rows}
        print(role,result["roles"][role]["medians"],flush=True)
    write_json(OUTPUT,result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",type=int,choices=(3,4),required=True)
    args = parser.parse_args()
    plan = trial.freeze()
    with trial.device_lease(args.gpu):
        audit(plan,args.gpu)


if __name__ == "__main__":
    main()
