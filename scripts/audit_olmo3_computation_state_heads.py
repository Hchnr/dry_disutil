"""Measure full-vocabulary crossed body/head responses in frozen prompted arithmetic."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from scripts import audit_olmo3_computation_state_teacher as main
from scripts.ifeval_run import sha, verify, write_json


REPORT = main.REPORT / "matched_history_heads"
WORK = main.WORK / "matched_history_heads"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "measurements.json"


def freeze():
    primary=main.freeze()
    if LOCK.exists():
        plan=main.old.READ(LOCK)
        for p,h in plan["pins"].items():
            verify(Path(p),h)
        return plan
    primary_source=main.WORK/"teacher_native.json"
    REPORT.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True,mode=0o700)
    plan={"pins":{str(p):sha(p) for p in (Path(__file__),main.LOCK,Path(main.__file__))},
          "gpu":1,"scope":"Same prompted integer stage as the native recipient B6 archive. Use earliest "
                           "verified wrong intermediate checkpoint with correct previous checkpoints and a "
                           "one-token numerical intervention/foil for at most six preordered developmental histories. "
                           "No teacher-outcome gate for this descriptive local census. Run exact prompt plus "
                           "the recipient-generated prefix through both bodies and both physical heads on the "
                           "same device. A different top action for the native student readout is a geometry "
                           "mismatch and excluded from active comparison. No interventions or weight updates.",
          "registration_timing":"Local design specified before inspecting teacher trajectories; filesystem "
                                "registration followed the completion of the primary archive. The teacher "
                                "native archive is not read or used by this local-only measurement."
                                if primary_source.exists() else "Registered before teacher-native archive publication.",
          "limit":primary["max_single_cases"], "independent_opened":False}
    write_json(LOCK,plan)
    print("local-only locked",sha(LOCK),flush=True)
    return plan


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        verify(LOCK,main.old.READ(OUT)["protocol_sha256"])
        return
    primary=main.freeze()
    archive=main.WORK/"student_native.json"
    saved=main.old.READ(archive)
    verify(main.LOCK,saved["protocol_sha256"])
    if [q["id"] for q in primary["cases"]]!=[r["id"] for r in saved["rows"]]:
        raise ValueError("Unexpected frozen student archive order")
    sp, tp=(primary[name] for name in ("student","teacher"))
    vocab=main.old.Tokenizer.from_file(str(Path(sp["path"])/"tokenizer.json"))
    source_vocab=main.old.Tokenizer.from_file(str(Path(tp["path"])/"tokenizer.json"))
    candidates, counters = [], Counter()
    for q,baseline in zip(primary["cases"],saved["rows"],strict=True):
        if baseline["strict"]:
            counters["native_strict"]+=1
            continue
        action,reason=main.get_action(vocab,q,baseline,primary)
        if action is not None:
            prefix=baseline["tokens"][:action["offset"]]
            if any(vocab.id_to_token(i)!=source_vocab.id_to_token(i) for i in prefix):
                counters["role_dependent_prefix_token"]+=1
                continue
            text, marks=main.score_checkpoints(vocab,q,prefix)
            if any(marks.get(i,{}).get("value")!=q["checkpoints"][i-1] for i in range(1,action["checkpoint"])):
                counters["prior_checkpoints_not_verified_in_actual_prefix"]+=1
                continue
            candidates.append((q,action,prefix))
        counters[reason]+=1
    measured=[]
    if candidates:
        with main.GRAFT.prior.gpu_lease(plan["gpu"]) as device:
            student,_=main.GRAFT.prior.model({"models":{"student":sp}},"student",device)
            teacher,_=main.TRIAL.PANEL.open_role({"models":{"math31":tp}},"math31",device)
            with main.PROOF.action.steppable(student) as recv, main.PROOF.action.steppable(teacher) as donor:
                for q,action,prefix in candidates[:plan["limit"]]:
                    input_ids=q["input_ids"]+prefix
                    recv_out=recv(input_ids)
                    teach_out=donor(input_ids)
                    ids=[action[k] for k in ("teacher_token","native_token","foil_token")]
                    linear=torch.nn.functional.linear
                    heads={"student_body_student_head":recv_out.logits,
                           "teacher_body_teacher_head":teach_out.logits,
                           "teacher_body_student_head":linear(donor.hidden,student.lm_head.weight,student.lm_head.bias),
                           "student_body_teacher_head":linear(recv.hidden,teacher.lm_head.weight,teacher.lm_head.bias)}
                    response={k:main.ranking(v,*ids) for k,v in heads.items()}
                    original=response["student_body_student_head"]
                    actual_geometry=original["top1"]==ids[1]
                    dx=float(torch.nn.functional.cosine_similarity(recv.hidden.float(),donor.hidden.float(),dim=0))
                    record={"id":q["id"],"family":q["family"],"action":action,"actual_geometry_replayed":actual_geometry,
                            "identical_prompt_history_tokens":len(input_ids),"body_cosine":dx,"full_vocab":response}
                    measured.append(record)
                    print(record,flush=True)
    valid=[r for r in measured if r["actual_geometry_replayed"]]
    summary={"protocol_sha256":sha(LOCK),"source_raw_sha256":sha(archive),"candidate_reasons":counters,
             "candidates":len(candidates),"measured":len(measured),"actual_geometry_replayed":len(valid),
             "teacher_top1_valid":sum(r["full_vocab"]["teacher_body_teacher_head"]["top1"]==r["action"]["teacher_token"]
                                      for r in valid),
             "teacher_body_rank_improves":sum(r["full_vocab"]["teacher_body_student_head"]["target_rank"]<
                                              r["full_vocab"]["student_body_student_head"]["target_rank"] for r in valid),
             "teacher_head_rank_improves":sum(r["full_vocab"]["student_body_teacher_head"]["target_rank"]<
                                              r["full_vocab"]["student_body_student_head"]["target_rank"] for r in valid),
             "independent_opened":False,"rows":measured}
    write_json(OUT,summary)
    print("local summary",sha(OUT),counters,len(valid),summary["teacher_top1_valid"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    a=p.parse_args()
    config=freeze()
    if a.stage=="run":
        run(config)
