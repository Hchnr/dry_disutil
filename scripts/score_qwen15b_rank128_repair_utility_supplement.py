"""Separately measure original utility after the lexical model's strict failure."""

import argparse
from pathlib import Path

from score_qwen15b_ffn_kl_fold import verified
from score_qwen15b_multilingual_ffn import PREVIOUS as UTILITY, formal
from score_qwen15b_rank128_script_repair import ARM, REPORT as PREVIOUS, TEACHER
from score_qwen15b_rank512_fisher import check_files,install_link
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save

REPORT=PREVIOUS/"original_utility_supplement"
WORK=Path("/tmp/dry_disutil_20261218/qwen15b_rank128_repair_utility_supplement")


def freeze(args):
    prior=read(PREVIOUS/"plan.json")
    model=read(PREVIOUS/"construction.json")
    gates=read(PREVIOUS/"confirmation/decisions.json")
    if gates["formal_original_open"] or model["plan_sha256"]!=sha256(PREVIOUS/"plan.json"):
        raise ValueError("The fixed original strict non-admission and physical entity are required")
    if gates["summary_sha256"]!=sha256(PREVIOUS/"confirmation/summary.csv"):
        raise ValueError("The previous strict evaluation is not the exact original")
    candidate=Path(prior["work"])/ARM
    official=UTILITY/"general_quality/protocol.json"
    quality=read(official)
    cases={}
    for task,setting in quality["datasets"].items():
        teacher=prior["comparison_cache"]["formal"][task][TEACHER]
        metadata,rows=read_run(verified(teacher))
        data=Path(setting["data"])/f"{task}.jsonl"
        if (len(rows[task])!=setting["documents"] or metadata["data"][task]["sha256"]!=sha256(data)
                or sha256(candidate/"tokenizer.json")!=metadata["tokenizer_sha256"]):
            raise ValueError("Changed the original scoring rows or tokenizer")
        cases[task]={**teacher,"documents":len(rows[task]),"source":str(data),"source_sha256":sha256(data)}
    files=[Path(__file__),PREVIOUS/"plan.json",PREVIOUS/"construction.json",PREVIOUS/"confirmation/decisions.json",
           PREVIOUS/"confirmation/summary.csv",official,Path("scripts/score_qwen15b_multilingual_ffn.py"),
           Path("scripts/score_qwen15b_vocab_subspace.py"),Path("scripts/report_query_quality_gate.py"),
           Path("src/drydistill/qwen_vocab_subspace.py"),Path("src/drydistill/eval_score.py")]
    p={"intent":"Original project utility only, supplemental diagnostic after strict non-admission. "
                "The earlier decisions remain unchanged. No weight, token, sample or threshold selection.",
       "candidate":str(candidate),"candidate_files":model["files"][ARM],"parameters":model["parameters"],
       "strict_previous":gates,"frozen_source_files":{str(x):sha256(x)for x in files},
       "original_teacher_documents":cases,"original_gates":quality["gate"],"device":args.device,"work":str(args.work)}
    return p,prior,model


def run(args):
    args.report.mkdir(exist_ok=True)
    args.work.mkdir(parents=True,exist_ok=True)
    plan,prior,model=freeze(args)
    lock=args.report/"plan.json"
    if lock.exists() and read(lock)!=plan:
        raise ValueError("Changed the supplemental utility protocol")
    if not lock.exists():
        save(lock,plan)
    if args.action=="freeze":
        return
    check_files(Path(plan["candidate"]),plan["candidate_files"])
    check_files(Path(prior["source"]),prior["source_sha256"])
    install_link(args.work/ARM,Path(plan["candidate"]))
    record=args.report/"construction.json"
    if record.exists()and read(record)!=model:
        raise ValueError("The exact old construction receipt was changed")
    if not record.exists():
        save(record,model)
    formal(args,{**prior,"old_language":prior["original_rank512_raw_scores"]},model,[ARM])
    output=args.report/"general_quality"
    save(args.report/"receipt.json",{"plan_sha256":sha256(lock),"earlier_strict_formal_open":
                                    plan["strict_previous"]["formal_original_open"],
          "candidate_parameters":model["parameters"],"outputs":{name:sha256(output/name)
               for name in ("protocol.json","quality_gate.csv","quality_gate_per_item.csv","quality_gate_decisions.json")}})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run"))
    cli.add_argument("--device",choices=("cuda:7",),default="cuda:7")
    cli.add_argument("--work",type=Path,default=WORK)
    cli.add_argument("--report",type=Path,default=REPORT)
    run(cli.parse_args())
