"""A weight-only, exactly matched FFN128 ablation for the fused compact model."""

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from olmo2_ffn_gauge_audit import selection
from query_layered_frontier import write_student
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.generation import prompt, score
from drydistill.generation_report import bootstrap
from drydistill.query_compact import read_weights
from scripts import rebalance_fused_qk_ffn as previous
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events
from scripts.report_math_code_channel_formal import paired

MODE = "ffn128-balanced-weight"
DIR = REPORTS / "math_delta_path_qk_ffn128_weight_ablation"
LOCK = DIR / "construction.json"
EVAL = DIR / "evaluation.json"
RESULT = DIR / "scores.json"
NATIVE = previous.ART / "ffn128"
TARGET = previous.ART / MODE
RECEIPT = NATIVE / "mapping.json"
SOURCE = previous.energy.DENSE
OUT = previous.WORK / f"reserve_{MODE}.json"
OLD_RUN = previous.WORK / "reserve_ffn128.json"
OLD_RECEIPT = previous.REPORT / "ffn128.json"
PROJECTORS = ("gate","up","down")
REMOVE, COUNT, ORIGINAL = 128, 6_932_262_912, 7_298_011_136


def seal(file, obj):
    file.parent.mkdir(parents=True,exist_ok=True)
    if file.exists():
        if read_json(file)!=obj:
            raise ValueError(f"The immutable receipt changed at {file}")
    else:
        write_json(file,obj)
    return obj


def build_plan():
    native = read_json(RECEIPT)
    verify(RECEIPT,sha(OLD_RECEIPT))
    verify(previous.LOCK,native["protocol_sha256"])
    verify(NATIVE/"config.json",native["config_sha256"])
    dense = read_json(SOURCE/"fusion.json")
    if native["parameters"]!=COUNT or dense["total_parameters"]!=ORIGINAL or native["ffn_width"]!=10880:
        raise ValueError("Expected the original aligned FFN128 experiment and correct dense directional ancestor")
    fixed = seal(LOCK, {
        "source_sha256": {str(f):sha(f) for f in (
            Path(__file__),Path("scripts/olmo2_ffn_gauge_audit.py"),Path("scripts/rebalance_fused_qk_ffn.py"),
            Path("scripts/query_layered_frontier.py"),previous.LOCK,OLD_RECEIPT,RECEIPT,
            SOURCE/"fusion.json",SOURCE/"config.json",NATIVE/"config.json")},
        "source_dense_model":str(SOURCE),"dense_source_shards":dense["shards"],
        "matched_model":str(NATIVE),"matched_model_sha256":native["weight_sha256"],
        "native_config_sha256":native["config_sha256"],"shared_parameter_count":COUNT,"original_parameters":ORIGINAL,
        "delete_rows_per_layer":REMOVE,"candidate":str(TARGET),
        "selector":"Use only dense directional BF16 gate, up and down tensors. "
                   "Score each channel by ||gate_row||² + 2 sqrt(||up_row||² ||down_column||²), with FP64 accumulation. "
                   "Remove the smallest 128 per layer, preserving original index order on exact ties.",
        "scope":"An exact structural and parameter control for FFN128. Reuse every non-FFN weight and config from the matched "
                "student. No calibration, forward or backward calls in construction.",
    })
    return fixed,native


def keys(layer):
    return tuple(f"model.layers.{layer}.mlp.{p}_proj.weight" for p in PROJECTORS)


def bitwise(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.view(torch.int16).equal(b.view(torch.int16))


@torch.inference_mode()
def export():
    fixed,native = build_plan()
    mapping = TARGET/"mapping.json"
    if mapping.exists():
        built=read_json(mapping)
        verify(LOCK,built["construction_protocol_sha256"])
        verify(TARGET/"model.safetensors",built["weight_sha256"])
        return built
    started = monotonic()
    for file,digest in fixed["dense_source_shards"].items():
        verify(SOURCE/file,digest)
    verify(NATIVE/"model.safetensors",fixed["matched_model_sha256"])
    source = read_weights(SOURCE)
    current = read_weights(NATIVE)
    config = read_json(NATIVE/"config.json")
    dense_width = read_json(SOURCE/"config.json")["intermediate_size"]
    if set(source)!=set(current) or len(current)!=355 or config["intermediate_size"] != dense_width-REMOVE:
        raise ValueError("Unexpected layerwise inventory or shared FFN width")
    diag_masks = {r["layer"]:set(r["removed"]) for r in native["ffn"]}
    stats, ff_names = [],set()
    for layer in range(config["num_hidden_layers"]):
        gate_key, up_key, down_key = keys(layer)
        gate, up, down = (source[k] for k in (gate_key,up_key,down_key))
        gate2 = gate.double().square_().sum(1)
        up2 = up.double().square_().sum(1)
        down2 = down.double().square_().sum(0)
        scores = gate2 + 2 * (up2 * down2).sqrt()
        if len(scores)!=dense_width or not torch.isfinite(scores).all():
            raise ValueError(f"Malformed weight scores in FFN {layer+1}")
        cut = selection(scores,REMOVE)
        balanced = sorted(cut)
        original = sorted(diag_masks[layer])
        keep=torch.ones(dense_width,dtype=torch.bool)
        keep[balanced]=False
        shared_keep=torch.ones(dense_width,dtype=torch.bool)
        shared_keep[original]=False
        for key,w,axis in ((gate_key,gate,0),(up_key,up,0),(down_key,down,1)):
            ff_names.add(key)
            old_slice=(w[shared_keep] if axis==0 else w[:,shared_keep]).contiguous()
            if not bitwise(old_slice,current[key]):
                raise ValueError(f"The reference FFN is not an exact slice of its declared dense source: {key}")
            current[key]=(w[keep] if axis==0 else w[:,keep]).contiguous()
        stats.append({"layer":layer+1,"removed":balanced,"removed_overlap":len(cut & diag_masks[layer]),
                      "removed_score_min":float(scores[balanced].min()),"removed_score_max":float(scores[balanced].max()),
                      "removed_score_mean":float(scores[balanced].mean()),
                      "matched_removed_score_mean":float(scores[original].mean())})
        print("weight-only rank layer",layer+1,"matched deletions",stats[-1]["removed_overlap"],flush=True)
    count=sum(w.numel() for w in current.values())
    if count!=COUNT or len(ff_names)!=96:
        raise ValueError("The actual tensor budget differs from FFN128")
    digest=write_student(current,config,NATIVE,TARGET)
    copyfile(NATIVE/"config.json",TARGET/"config.json")
    copyfile(NATIVE/"chat_template.jinja",TARGET/"chat_template.jinja")
    nonff_verified=0
    with safe_open(NATIVE/"model.safetensors",framework="pt",device="cpu") as old, safe_open(
        TARGET/"model.safetensors",framework="pt",device="cpu"
    ) as compiled:
        for key in compiled.keys():
            if key in ff_names:
                reference=current[key]
            else:
                reference=old.get_tensor(key)
                nonff_verified+=1
            if not bitwise(compiled.get_tensor(key),reference):
                raise ValueError(f"An actual saved tensor differed at {key}")
    if nonff_verified!=259:
        raise ValueError("The exact non-FFN verification didn't cover the entire inventory")
    built={
        "construction_protocol_sha256":sha(LOCK),"parameters":count,"original_parameters":ORIGINAL,
        "ffn_width":config["intermediate_size"],"weight_sha256":digest,"config_sha256":sha(TARGET/"config.json"),
        "matched_model_sha256":fixed["matched_model_sha256"],"bitwise_nonff_tensors":nonff_verified,
        "ffn_dense_source_slices":len(ff_names),"layers":stats,"seconds":monotonic()-started,
        "calibration_tokens":0,"forward_calls":0,"backward_calls":0,
    }
    seal(mapping,built)
    seal(DIR/"mapping.json",built)
    print("exported", count, digest, sha(mapping),flush=True)
    return built


def freeze_evaluation():
    built=read_json(TARGET/"mapping.json")
    verify(LOCK,built["construction_protocol_sha256"])
    parent=read_json(previous.LOCK)
    reference=read_json(OLD_RUN)
    verify(previous.LOCK,reference["protocol_sha256"])
    verify(OLD_RECEIPT,reference["checkpoint_sha256"])
    rows=parent["cohorts"]["reserve"]
    if len(rows)!=160 or len(reference["rows"])!=160:
        raise ValueError("The frozen reserve is incomplete")
    tok=Tokenizer.from_file(parent["generation"]["tokenizer"])
    native=Tokenizer.from_file(str(TARGET/"tokenizer.json"))
    for case in rows:
        text,limit=prompt(case["row"],parent["generation"])
        if limit!=case["limit"] or any(th.encode(text,add_special_tokens=False).ids!=case["input"] for th in(tok,native)):
            raise ValueError("The scripted and original tokenizers must agree on the inherited prompt IDs")
    return seal(EVAL,{
        "original_reserve_protocol_sha256":sha(previous.LOCK),"original_reserve_score_sha256":sha(OLD_RUN),
        "original_model_file_sha256":sha(OLD_RECEIPT),"candidate_mapping_sha256":sha(TARGET/"mapping.json"),
        "construction_protocol_sha256":sha(LOCK),"settings":parent["generation"],"frozen_cohort":"reserve",
        "checkpoint_params":COUNT,"source_sha256":{str(f):sha(f) for f in (Path(__file__),
              Path(previous.energy.engine.__file__),Path("scripts/compression_nll.py"),Path("src/drydistill/olmo_decode.py"),
              Path("src/drydistill/query_compact.py"),Path("src/drydistill/generation.py"))},
        "comparison":"The original 160-item reserve with the same Prompt, BF16, native CompactProjection, layered RoPE, "
                     "Flash Decoder and stopping rules. Retain original FFN128 scores for identical IDs.",
    }), rows, tok


@torch.inference_mode()
def evaluate(device):
    plan, rows, tok = freeze_evaluation()
    if OUT.exists():
        prior=read_json(OUT)
        verify(EVAL,prior["eval_protocol_sha256"])
        verify(TARGET/"mapping.json",prior["checkpoint_sha256"])
        return
    verify(TARGET/"model.safetensors",read_json(TARGET/"mapping.json")["weight_sha256"])
    if torch.cuda.mem_get_info(torch.device(device))[0] < 27*1024**3:
        raise RuntimeError("GPU3 must have at least 27 GiB free for the original batch and cache")
    torch.cuda.set_device(device)
    torch.manual_seed(plan["settings"]["seed"])
    native=load_checkpoint(TARGET,device)
    if sum(p.numel() for p in native.parameters())!=COUNT:
        raise ValueError("The normal loader did not materialize the exact matched budget")
    print("generating inherited reserve",len(rows),flush=True)
    generated, preflight=previous.energy.engine.generate(native,rows,tok,plan["settings"])
    seal(OUT,{"eval_protocol_sha256":sha(EVAL),"checkpoint_sha256":sha(TARGET/"mapping.json"),
              "rows":generated,"preflight":preflight,"parameters":COUNT})
    print("actual reserve generations",sha(OUT),preflight,flush=True)


def score_result():
    lock, rows, tok=freeze_evaluation()
    data=read_json(OUT)
    verify(EVAL,data["eval_protocol_sha256"])
    verify(TARGET/"mapping.json",data["checkpoint_sha256"])
    reference=read_json(OLD_RUN)
    outputs = {"diagonal":reference["rows"],"balanced":data["rows"]}
    inventory={case["row"]["id"]:case["row"] for case in rows}
    trace = {r:{x["id"]:x for x in q} for r,q in outputs.items()}
    if any(len(outputs[k])!=160 or set(x)!=set(inventory) for k,x in trace.items()):
        raise ValueError("Mismatched paired benchmarks")
    keys_math=[i for i,x in inventory.items() if x["task"]=="gsm_diag"]
    keys_code=[i for i,x in inventory.items() if x["task"]=="mbpp_diag"]
    metric_ids={"raw_math":keys_math,"completed_math":keys_math,"explicit_completed_math":keys_math,
                "math_cap":keys_math,"execution":keys_code}
    observed={}
    for role,out in trace.items():
        scores={k:[] for k in metric_ids}
        for uid,test in inventory.items():
            pred=out[uid]
            if tok.decode(pred["generated"],skip_special_tokens=False)!=pred["text"] or (
                len(pred["generated"])!=pred["total_new"]
            ):
                raise ValueError("Archived continuation differs from its emitted tokens")
            verdict=score(test,pred["text"])
            if any(pred[k]!=v for k,v in verdict.items()):
                raise ValueError(f"Execution or numeric scoring changed for {role}/{uid}")
            if test["task"]=="mbpp_diag":
                scores["execution"].append(verdict["correct"])
                continue
            ok=verdict["correct"]
            capped=pred["finish"]=="length"
            completed=ok and not capped
            scores["raw_math"].append(ok)
            scores["completed_math"].append(completed)
            scores["math_cap"].append(capped)
            scores["explicit_completed_math"].append(
                completed and any(e["category"]=="explicit_final" for e in events(pred["text"],test["answer"]))
            )
        observed[role]=scores
    roles=tuple(observed)
    metrics={k:np.asarray([observed[r][k] for r in roles],dtype=float) for k in metric_ids}
    differences={}
    for k,v in metrics.items():
        means, draws=bootstrap({k:v},10000,20261219)
        differences[k]=paired(means[k][1]-means[k][0],draws[k][1]-draws[k][0]) | {
            "gained_ids":[i for i,a,b in zip(metric_ids[k],v[1],v[0],strict=True) if a>b],
            "lost_ids":[i for i,a,b in zip(metric_ids[k],v[1],v[0],strict=True) if a<b],
        }
    macros={}
    for m in ("raw_math","completed_math"):
        center, trials=bootstrap({m:metrics[m],"execution":metrics["execution"]},10000,20261219)
        p,d=center["specialty"],trials["specialty"]
        macros[m]={"point_percent":dict(zip(roles,p.tolist(),strict=True)),"balanced_vs_diagonal":paired(p[1]-p[0],d[1]-d[0])}
    counts={k:dict(zip(roles,array.sum(1).astype(int).tolist(),strict=True)) for k,array in metrics.items()}
    observed_ids={k:list(v) for k,v in metric_ids.items()}
    scoped_evidence={r:{k:[i for i,b in zip(metric_ids[k],items,strict=True) if b] for k,items in scores.items()}
                     for r,scores in observed.items()}
    sealed={"evaluation_protocol_sha256":sha(EVAL),"candidate_generation_sha256":sha(OUT),
            "diagonal_generation_sha256":lock["original_reserve_score_sha256"],"counts":counts,
            "comparisons":differences,"macros":macros,"counts_by_task":{"math":len(keys_math),"program":len(keys_code)},
            "observed_ids":observed_ids,"per_metric_success_ids":scoped_evidence,
            "identical_emitted_vs_diagonal":{"math":sum(trace["diagonal"][i]["generated"]==trace["balanced"][i]["generated"] for i in keys_math),
                                           "code":sum(trace["diagonal"][i]["generated"]==trace["balanced"][i]["generated"] for i in keys_code)},
            "preflight":data["preflight"]}
    seal(RESULT,sealed)
    print("scores",counts,differences,macros,sha(RESULT),flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("export","run","score"))
    cli.add_argument("--device",default="cuda:3")
    args=cli.parse_args()
    torch.set_num_threads(8 if args.stage=="export" else 4)
    if args.stage=="export":
        export()
    elif args.stage=="run":
        evaluate(args.device)
    else:
        score_result()
