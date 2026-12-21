"""Verify reconstructed BF16 weights and isolate their input and output effects."""

import csv
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

import export_qwen15b_vocab_low_columns as trial
import score_qwen15b_vocab_low_columns as experiment
from report_query_frontier import relative, save as write_csv
from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = trial.REPORT / "physical_input_output_audit"
DEVICE = trial.DEVICE
SELECT = ("ar_ordinary","ru_exposed","zh_exposed")


@torch.inference_mode()
def compare():
    REPORT.mkdir(exist_ok=True)
    src = experiment.OUT / "protocol.json"
    refs = (Path(__file__),Path(trial.__file__),Path(experiment.__file__),src,
            experiment.OUT/"decision.json",experiment.OUT/"per_document.csv",trial.REPORT/"construction.json")
    plan={"source_sha256":{str(p):sha256(p) for p in refs},"already_scored_cohorts":SELECT,
          "purpose":"Check unchanged body and recovered exact row geometry. Restore prior exact input and output arms "
                    "on the same narrow physical model solely to diagnose archived frozen failures. No tuning or new deployment."}
    save(REPORT/"protocol.json",plan)
    with patch.object(experiment.S.scorer,"OUT",experiment.OUT),patch.object(experiment.S.replay,"save",lambda *x:None):
        _, items, mapping=experiment.S.replay.prepare_replay()
    cases={k:items[k] for k in SELECT}
    wider=trial.anchor.native(DEVICE)
    narrow=trial.native(DEVICE)
    xp, yp = [net.get_input_embeddings() for net in (wider,narrow)]
    xh, yh = [net.get_output_embeddings() for net in (wider,narrow)]
    previous={k:v for k,v in wider.model.named_parameters() if not k.startswith("embed_tokens.")}
    latest={k:v for k,v in narrow.model.named_parameters() if not k.startswith("embed_tokens.")}
    if set(previous)!=set(latest):
        raise ValueError("A main-trunk parameter name changed")
    bits={k:previous[k].dtype==latest[k].dtype and previous[k].equal(latest[k]) for k in previous}
    folder=Path(trial.read(trial.REPORT/"construction.json")["path"])
    axes=load_file(folder/"vocabulary.safetensors")
    kept=axes["kept_columns"].to(DEVICE).long()
    protected=axes["protected_rows"].to(DEVICE).long()
    norm=(yp.weight.float()-xp.weight.float()).norm()/xp.weight.float().norm()
    exact_kept=torch.equal(xp.weight.index_select(1,kept),yp.weight.index_select(1,kept))
    exact_protected=torch.equal(xp.weight.index_select(0,protected),yp.weight.index_select(0,protected))
    exact_old={key:torch.equal(getattr(xh,key),getattr(yh,key))
               for key in ("coefficients","basis","indices","directions","correction","logical_rows")}
    ids = {}
    for token, physical in enumerate(mapping["tail_to_prototype"]):
        if physical>=mapping["physical_size"]:
            ids.setdefault(physical,token)
    near=torch.tensor(list(ids.values()),device=DEVICE)
    differences=0
    for q in near.split(512):
        differences += int((xp(q).view(torch.int16)!=yp(q).view(torch.int16)).sum())
    evidence={"main_trunk_tensors":len(bits),"main_trunk_changed_tensors":[k for k,v in bits.items()if not v],
              "all_kept_BF16_coordinates_same":exact_kept,"all_protected_BF16_rows_same":exact_protected,
              "legacy_tail_input_bit_mismatches":differences,"legacy_tail_input_coordinates":near.numel()*1536,
              "legacy_head_state_exact":exact_old,
              "full_reconstructed_runtime_exact_table_relative_rms":float(norm)}
    if not all([all(bits.values()),exact_kept,exact_protected,all(exact_old.values()),differences==0]):
        save(REPORT/"runtime_audit.json",evidence)
        raise ValueError("The diagnostic found a native model reconstruction error")
    print("Reconstructed runtime geometry and old near rows independently verified",evidence,flush=True)
    arms={}
    for name,i,o in (("both_reconstructed",yp,yh),("exact_input",xp,yh),("exact_output",yp,xh),("both_exact",xp,xh)):
        narrow.set_input_embeddings(i)
        narrow.set_output_embeddings(o)
        arms[name]={k:SCORE.score(narrow,docs,mapping,DEVICE) for k,docs in cases.items()}
        print("Coordinate failure intervention",name,flush=True)
    with (experiment.OUT/"per_document.csv").open() as input_file:
        known={(r["cohort"],r["id"]):r for r in csv.DictReader(input_file)}
    old_scope=known[SELECT[0],arms["both_exact"][SELECT[0]][0]["id"]]
    refkey=next(k for k in old_scope if k.startswith(experiment.BASE) and k.endswith("_nll"))
    raw,summary=[],[]
    for q in SELECT:
        args=arms["both_exact"][q]
        diff=max(abs(r["nll"]-float(known[q,r["id"]][refkey])) for r in args)
        evidence[f"both_exact_vs_qualified_{q}_max_abs_total_NLL"]=diff
        if diff!=0.:
            raise ValueError("Restoring both roles did not reproduce the exact archived qualified model")
        for i in range(len(args)):
            ids=args[i]["id"]
            if any(other[q][i]["id"]!=ids for other in arms.values()):
                raise ValueError("The archived role intervention lost exact pairing")
            raw.append({"cohort":q,"id":ids,"targets":args[i]["tokens"],**{k:v[q][i]["nll"] for k,v in arms.items()}})
        for name in arms:
            _,point,low,hi=relative(arms[name][q],args)
            summary.append({"cohort":q,"role":name,"point_pct":point,"lower_pct":low,"upper_pct":hi})
    write_csv(REPORT/"per_document.csv",raw)
    write_csv(REPORT/"summary.csv",summary)
    save(REPORT/"runtime_audit.json",{**evidence,"summary_sha256":sha256(REPORT/"summary.csv")})


SCORE=experiment.S.scorer


if __name__=="__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    compare()
