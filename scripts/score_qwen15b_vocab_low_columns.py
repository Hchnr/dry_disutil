"""Compare physically narrowed exact rows with a fresh, matched full-vocabulary screen."""

import argparse
import bisect
import csv
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

import diagnose_qwen15b_ffn_chinese_vocabulary as factorial
import export_qwen15b_vocab_low_columns as experiment
import score_qwen15b_vocab_exact_demote as prior
from report_query_frontier import relative, save as save_csv
from score_qwen15b_split_tail_directions import normalize
from score_qwen15b_vocab_subspace import read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = experiment.REPORT
OUT = REPORT / "fresh_capacity_screen"
DEVICE = experiment.DEVICE
BASE = "qualified_3p080678_input_complement"
SALT = "qwen15b-exact-coordinate14-independent-v1"
S = factorial.narrow.prior.screen


def old_demotion_source():
    lock=prior.OUT / "protocol.json"
    last=read(lock)
    cache={}
    rows={}
    seen=set()
    for group in last["opus"]["cohorts"].values():
        note=group["publication"]
        name=note["file"]
        if name not in cache:
            if sha256(name)!=note["sha256"]:
                raise ValueError("Published source for archived demotion rows changed")
            p=pq.ParquetFile(name)
            offsets=[0]
            for j in range(p.num_row_groups):
                offsets.append(offsets[-1]+p.metadata.row_group(j).num_rows)
            cache[name]=p,offsets,{}
        p,offsets,groups=cache[name]
        pair=group["pair"]
        rows.setdefault(pair,set())
        for d in group["documents"]:
            for i in d["rows"]:
                j=bisect.bisect_right(offsets,i)-1
                if j not in groups:
                    groups[j]=p.read_row_group(j,columns=["translation"]).column(0).to_pylist()
                values=groups[j][i-offsets[j]]
                seen.update(normalize(x) for x in values.values())
                rows[pair].add(i)
    return lock, rows, seen, last["new_c4"]


def collect_rule():
    d=read(REPORT/"construction.json")
    p=read(REPORT/"plan.json")
    rule={
        "source_sha256":{str(f):sha256(f) for f in (Path(__file__),REPORT/"construction.json",REPORT/"plan.json",
                    experiment.anchor.REPORT/"qualification_receipt.json",prior.OUT/"protocol.json",prior.OUT/"decision.json",
                    Path(experiment.__file__),Path(S.__file__),Path(factorial.__file__))},
        "candidate":d,"old_base":p["qualified_base"],"physical_same_budget_failed_alternative":p["same_budget_negative_control"],
        "mode_scope":"Fresh old-tail Russian and Chinese, same conditional +0.5% versus the qualified 3.081% "
                     "input-complement artifact; ordinary Arabic and C4 paired upper ≤+0.25%. "
                     "Old demotion target diagnostics use the now fully known different 144 exact-demotion "
                     "exposed documents for description only. Do not alter any mask, predictors or model.",
        "primary_reference":BASE, "newly_dropped_coordinates":14, "additional_calibration_tokens":0,
    }
    OUT.mkdir(exist_ok=True)
    p=OUT/"preregistered_new_scope.json"
    if p.exists() and read(p)!=rule:
        raise ValueError("Fresh vocabulary coordinate rules changed")
    if not p.exists():
        save(p,rule)


def screen(action):
    collect_rule()
    past_lock, previous_rows, previous_texts, c4=old_demotion_source()
    ordinary_c4=S.utility.old_c4_hosts_and_texts
    ordinary_opus=S.scorer.historical_opus
    history=[*S.HISTORY]
    for folder in sorted(REPORT.parent.glob("qwen15b_*/fresh_capacity_screen")):
        p=folder/"protocol.json"
        if p.is_file() and folder!=OUT and "new_opus" in read(p):
            if p not in history:
                history.append(p)

    def reject_opus(tok):
        good, ind, refs=ordinary_opus(tok)
        extras, extra_texts, extra_witness=experiment.anchor.last_factorial_exclusions()
        ind["en-zh"].update(extras)
        for pair, rows in previous_rows.items():
            ind[pair].update(rows)
        return good | previous_texts | extra_texts, ind, {**refs,str(past_lock):sha256(past_lock),
                                str(extra_witness):sha256(extra_witness)}

    def reject_c4():
        hosts,texts,refs=ordinary_c4()
        hosts.update(x["host"] for x in c4["records"])
        texts.update(x["text_sha256"] for x in c4["records"])
        return hosts,texts,{**refs,str(past_lock):sha256(past_lock)}

    def native_qualified(receipt,device):
        if receipt!=read(experiment.anchor.REPORT/"construction.json"):
            raise ValueError("The same-body fully qualified reference changed")
        return experiment.anchor.native(device)

    with (patch.multiple(S, REPORT=REPORT,OUT=OUT,ARM=experiment.ARM,BASE=BASE,DEVICE=DEVICE,
                         ANCHOR=experiment.anchor.REPORT,HISTORY=history,SALT=SALT,
                         load_native=experiment.native,prepared_student=native_qualified),
          patch.object(S.utility,"old_c4_hosts_and_texts",reject_c4),
          patch.object(S.scorer,"historical_opus",reject_opus)):
        if not (OUT/"protocol.json").exists():
            S.prepare()
        if action=="run":
            S.run()


@torch.inference_mode()
def same_budget():
    if not (OUT/"decision.json").is_file():
        raise ValueError("Finish the independent physical candidate before the archive comparison")
    old_rule=prior.registration()
    _, restored=prior.restore(read(prior.OUT/"protocol.json"),old_rule)
    cases={name:docs for name,docs in restored.items() if name.endswith("_new")}
    groups=factorial.packed_history.inputs(cases)
    model=experiment.native(DEVICE)
    current=factorial.score_all(model,groups)
    source=prior.OUT/"per_document.csv"
    with source.open() as f:
        failed={(r["cohort"],r["id"]):r for r in csv.DictReader(f) if r["scope"]=="all"}
    raw, scores = [], []
    for name, samples in current.items():
        subset = []
        for key, nll in samples.items():
            archived = failed[name, key]
            if int(archived["tokens"]) != len(nll):
                raise ValueError("Same-budget held-out token boundaries do not agree")
            row = {"cohort": name, "id": key, "tokens": len(nll), "candidate": float(nll.sum()),
                   "same_budget_failed": float(archived["candidate"]), "qualified": float(archived["qualified"]),
                   "teacher": float(archived["teacher"])}
            subset.append(row)
        raw.extend(subset)
    for label in (*current,"pooled"):
        rows = [r for r in raw if label=="pooled" or r["cohort"]==label]
        for control in ("same_budget_failed","qualified","teacher"):
            def take(key):
                return [{"id":r["id"],"tokens":r["tokens"],"nll":r[key]} for r in rows]
            _,point,lo,hi=relative(take("candidate"),take(control))
            scores.append({"cohort":label,"reference":control,"documents":len(rows),"relative_pct":point,"lower":lo,"upper":hi})
    folder=REPORT/"same_budget_old_new_tail"
    folder.mkdir(exist_ok=True)
    save_csv(folder/"per_document.csv",raw)
    save_csv(folder/"summary.csv",scores)
    save(folder/"receipt.json",{"only_descriptive_previously_scored":True,"same_parameter_count":read(REPORT/"construction.json")["parameters"],
                               "old_scores_sha256":sha256(source),"summary_sha256":sha256(folder/"summary.csv")})
    print("Same-budget exact-row geometry versus demotion",scores,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run","same_budget"))
    action=parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if action=="same_budget":
        same_budget()
    else:
        static=REPORT/"static_rank_transfer.json"
        if not static.exists():
            static.symlink_to("static_distribution.json")
        screen(action)
