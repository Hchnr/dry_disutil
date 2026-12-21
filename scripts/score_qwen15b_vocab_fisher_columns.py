"""Check held-aside true labels and new natural passages for Fisher-selected columns."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch

import export_qwen15b_vocab_fisher_columns as trial
import score_qwen15b_vocab_low_columns as runner
from report_query_frontier import save as write_csv
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from score_qwen15b_vocab_subspace import read

REPORT = trial.REPORT
OUT = REPORT/"fresh_capacity_screen"
DEVICE = trial.DEVICE
BASE = runner.BASE
PREVIOUS = runner.REPORT
SALT = "qwen15b-exact-fisher9-independent-v1"


def registration():
    refs=(Path(__file__),Path(trial.__file__),REPORT/"plan.json",REPORT/"construction.json",
          REPORT/"static_distribution.json",trial.anchor.REPORT/"qualification_receipt.json",
          PREVIOUS/"fresh_capacity_screen/decision.json")
    rule={"source_sha256":{str(p):sha256(p) for p in refs},
          "physical_candidate":read(REPORT/"construction.json"),"source_qualified_baseline":read(trial.anchor.REPORT/"construction.json"),
          "held_aside_probe_scope":"Existing independently registered PROBE windows. They never affect construction, "
                                   "protection, axes, holdout samples or gate values.",
          "natural_gates":"Fresh Russian and Chinese legacy true-tail documents each paired <=+0.50% versus the "
                          "qualified 3.080678% model; ordinary Arabic/C4 <=+0.25%. Control spans after scanning "
                          "solely by unchanged logical tail membership under openly pinned source rows. "
                          "Same original strict 800 and utility only if all admissions clear."}
    OUT.mkdir(exist_ok=True)
    lock=OUT/"preregistered_fisher_scope.json"
    if lock.exists() and read(lock)!=rule:
        raise ValueError("The prospective softmax-aware verification plan changed")
    if not lock.exists():
        save(lock,rule)


@torch.inference_mode()
def probe():
    meta=read(REPORT/"plan.json")
    _,data,notes,counts=trial.anchor.base.prior.calibration.inputs()
    if notes!=meta["training_documents"] or counts!=meta["unique_training_input_tokens"]:
        raise ValueError("The actual FIT and held-aside PROBE tokens changed")
    native_readout=trial.anchor.base.prior.readout
    sequences={(lang,i+1): ids for lang,split in data.items() for i,ids in enumerate(split["probe"])}
    qualified=trial.anchor.native(DEVICE)
    anchors=native_readout.run_reference(qualified,sequences,DEVICE)
    del qualified
    gc.collect()
    candidate=trial.native(DEVICE)
    values=native_readout.measure(candidate,trial.ARM,DEVICE,sequences,anchors)
    raw=REPORT/"held_training_probe.csv"
    write_csv(raw,values)
    summary={lang:native_readout.describe([r for r in values if r["domain"]==lang]) for lang in data}
    save(REPORT/"held_training_probe.json",{"orthogonal_to_fit_frozen_count":counts["probe"],
         "real_target_positions":sum(v["next_token_targets"] for v in summary.values()),"domains":summary,
         "mean_true_label_delta_7_domains":sum(v["delta_nll_vs_qualified"] for v in summary.values())/len(summary),
         "raw_sha256":sha256(raw),"not_used_by_construction":True})
    print("Held training native true-label delta",
          {k:v["delta_nll_vs_qualified"] for k,v in summary.items()},flush=True)


def fresh(action):
    registration()
    link=REPORT/"static_rank_transfer.json"
    if not link.exists():
        link.symlink_to("static_distribution.json")
    with patch.multiple(runner,experiment=trial,REPORT=REPORT,OUT=OUT,BASE=BASE,DEVICE=DEVICE,
                        SALT=SALT,collect_rule=registration):
        runner.screen(action)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("probe","freeze","run"))
    mode=parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    probe() if mode=="probe" else fresh(mode)
