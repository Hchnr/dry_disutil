"""Audit one physically compressed fusion on the frozen external Math/Code cohort."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.generation import prompt, score
from drydistill.generation_report import bootstrap
from drydistill.query_compact import CompactProjection, read_weights
from scripts import math_counterfactual_protocol as counter
from scripts import math_delta_path_protocol as prior
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events
from scripts.report_math_code_channel_formal import paired

ROLE = "directional-direct-qk"
ENTITY = prior.ARTIFACTS / ROLE
ENTITY_SHA256 = "41a2b5499aabd5b827db772e74f46c861369d93d128cbad9d7704a9e4fde8e97"
COMPOSITION = Path("reports/query_compact/olmo3_fusion_compose_qk/protocol.json")
STAGED = prior.ARTIFACTS / f"{ROLE}-eval-single"
RUN = prior.WORK / f"holdout_{ROLE}.json"
FOLDER = REPORTS / "math_delta_path_direct_qk"
LOCK = FOLDER / "protocol.json"
SCORES = FOLDER / "scores.json"
REFERENCES = ("code", "math31", "directional")
NAMES = (*REFERENCES, ROLE)
COUNT = 6_932_262_912
ORIGINAL = 7_298_011_136
REPS, SEED = 10_000, 20261219


def seal(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != obj:
            raise ValueError(f"Frozen receipt differs at {path}")
    else:
        write_json(path, obj)
    return obj


def freeze():
    cohort, settings, tokenizer = prior.plan()
    entries = cohort["cohort"]["holdout"]
    verify(ENTITY / "fusion.json", ENTITY_SHA256)
    model = read_json(ENTITY / "fusion.json")
    verify(COMPOSITION, model["lock_sha256"])
    if model["total_parameters"] != COUNT or model["verified_equal_tensors"] != 355:
        raise ValueError("The composed checkpoint is different from the authorized physical artifact")
    native = Tokenizer.from_file(str(ENTITY / "tokenizer.json"))
    for case in entries:
        rendered, limit = prompt(case["row"], settings)
        if (native.encode(rendered, add_special_tokens=False).ids != case["input"]
            or tokenizer.encode(rendered, add_special_tokens=False).ids != case["input"]
            or limit != case["limit"]):
            raise ValueError(f"The fixed prompt IDs changed at {case['row']['id']}")
    receipts = {}
    wanted = {c["row"]["id"] for c in entries}
    for role in REFERENCES:
        archived = prior.checked_run("holdout", role)
        if len(archived["rows"]) != len(wanted) or {x["id"] for x in archived["rows"]} != wanted:
            raise ValueError(f"The archive does not cover the same frozen inputs: {role}")
        receipts[role] = {
            "raw_output_sha256": sha(prior.data_path("holdout",role)),
            "model_receipt_sha256": sha(prior.receipt(role)), "preflight": archived["preflight"],
        }
    lock = seal(LOCK, {
        "evaluation_cohort_sha256": sha(prior.LOCK), "generation_settings": settings,
        "composition_protocol_sha256": sha(COMPOSITION), "composed_checkpoint_sha256": ENTITY_SHA256,
        "composed_params": COUNT, "dense_params": ORIGINAL, "raw_reference_receipts": receipts,
        "source_sha256": {str(p):sha(p) for p in (Path(__file__), Path(counter.__file__), Path(prior.__file__),
             Path("scripts/compression_nll.py"), Path("src/drydistill/width_search.py"),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/query_compact.py"),
             Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/generation.py"), Path(settings["tokenizer"]))},
        "fixed_generation": "Use the original layered-RoPE Flash Decoder and exact inputs, batch/cache, stopping rules, scorer, emitted tokens.",
        "local_loader": "Byte-identical per tensor aggregation of the original three immutable shards for compression_nll.load_checkpoint.",
        "statistical_scope": "External diagnostic reuse. Same-item 10000 bootstrap comparisons. "
                             "Dense directional is the primary retention comparison. Report raw and completion-aware metrics and intervals.",
    })
    return lock, model, entries, tokenizer


def stage_files(model):
    STAGED.mkdir(parents=True, exist_ok=True)
    weights = STAGED / "model.safetensors"
    receipt = STAGED / "stage_receipt.json"
    if receipt.exists():
        ready = read_json(receipt)
        verify(weights,ready["staged_sha256"])
        verify(STAGED / "config.json",model["extra_files"]["config.json"])
        if ready["composed_checkpoint_sha256"] != ENTITY_SHA256 or ready["verified_tensors"] != 355:
            raise ValueError("The local loader copy changed")
        return ready
    for file, digest in (model["shards"] | model["extra_files"]).items():
        verify(ENTITY / file, digest)
    source = read_weights(ENTITY)
    if len(source) != 355 or sum(p.numel() for p in source.values()) != COUNT:
        raise ValueError("The shard inventory or count changed")
    temporary = weights.with_suffix(".pending")
    save_file(source, temporary, metadata={"format": "pt"})
    temporary.replace(weights)
    with safe_open(weights, framework="pt", device="cpu") as rebuilt:
        for name, tensor in source.items():
            value = rebuilt.get_tensor(name)
            if value.shape != tensor.shape or value.dtype != torch.bfloat16 or not torch.equal(
                tensor.view(torch.int16), value.view(torch.int16)
            ):
                raise ValueError(f"Irreversible tensor discrepancy while staging: {name}")
    for file in ("config.json","generation_config.json","tokenizer.json"):
        copyfile(ENTITY / file, STAGED / file)
        verify(STAGED / file,model["extra_files"][file])
    payload = {"composed_checkpoint_sha256":ENTITY_SHA256,"staged_sha256":sha(weights),
               "verified_tensors":len(source),"parameters":COUNT}
    return seal(receipt,payload)


@torch.inference_mode()
def run(device):
    locked, identity, cards, tok = freeze()
    if RUN.exists():
        saved = read_json(RUN)
        verify(LOCK,saved["evaluation_protocol_sha256"])
        if saved["checkpoint_sha256"] != ENTITY_SHA256:
            raise ValueError("A different checkpoint occupies this external run path")
        print("reusing checked physical output",sha(RUN),flush=True)
        return
    torch.cuda.set_device(device)
    torch.manual_seed(locked["generation_settings"]["seed"])
    started = monotonic()
    ready = stage_files(identity)
    print("byte-exact loader materialized", ready, flush=True)
    model = load_checkpoint(STAGED, device)
    if sum(p.numel() for p in model.parameters()) != COUNT:
        raise ValueError("The normal compression loader did not materialize the frozen count")
    seen = {}
    handles = []
    for layer_id, layer in enumerate(model.model.layers):
        for name in ("q_proj","k_proj"):
            module = getattr(layer.self_attn,name)
            if not isinstance(module,CompactProjection) or "forward" in vars(module):
                raise ValueError("Expected the original CompactProjection forward")
            calls = set()
            seen[f"{layer_id}.{name}"] = calls

            def hook(_, args, __, calls=calls):
                calls.add("decode" if args[0].shape[1] == 1 else "prefill")

            handles.append(module.register_forward_hook(hook))
    if len(seen) != 64:
        raise ValueError("The fixed shape requires all 32 Q/K pairs")
    print("generating",len(cards),"cases using original CompactProjection/Decoder",flush=True)
    try:
        output, preflight = counter.generate(model,cards,tok,locked["generation_settings"])
    finally:
        for handle in handles:
            handle.remove()
    if any(v != {"prefill","decode"} for v in seen.values()):
        raise ValueError("One or more compact forwards did not execute both normal phases")
    write_json(RUN, {"evaluation_protocol_sha256":sha(LOCK),"checkpoint_sha256":ENTITY_SHA256,
                     "staged":ready,"parameter_count":COUNT,"normal_compact_modules":len(seen),
                     "saw_prefill_and_decode_on_each_compact_module":True, "preflight":preflight,
                     "seconds":monotonic()-started,"rows":output})
    print("raw output",sha(RUN),len(output),preflight,flush=True)


def evaluate():
    lock, _, cases, tok = freeze()
    new = read_json(RUN)
    verify(LOCK,new["evaluation_protocol_sha256"])
    if new["checkpoint_sha256"]!=ENTITY_SHA256:
        raise ValueError("The score must use the original composed artifact")
    outputs = {**{r:prior.checked_run("holdout",r)["rows"] for r in REFERENCES},ROLE:new["rows"]}
    looked = {r:{x["id"]:x for x in seq} for r,seq in outputs.items()}
    inventory = {x["row"]["id"]:x["row"] for x in cases}
    if any(set(d)!=set(inventory) or len(d)!=len(outputs[r]) for r,d in looked.items()):
        raise ValueError("The evaluated IDs differ")
    ids_m = [i for i,row in inventory.items() if row["task"]=="gsm_diag"]
    ids_c = [i for i,row in inventory.items() if row["task"]=="mbpp_diag"]
    metrics = {"raw_math":ids_m,"completed_math":ids_m,"explicit_completed_math":ids_m,"math_cap":ids_m,"execution":ids_c}
    observed = {}
    case_evidence = {}
    for role,q in looked.items():
        values = {m:[] for m in metrics}
        traces = {}
        for i,row in inventory.items():
            prediction = q[i]
            if tok.decode(prediction["generated"],skip_special_tokens=False)!=prediction["text"] or (
                len(prediction["generated"])!=prediction["total_new"]
            ):
                raise ValueError("Generation text is not a rendering of its archived emitted IDs")
            verdict = score(row,prediction["text"])
            if any(prediction[k]!=v for k,v in verdict.items()):
                raise ValueError(f"Changed inherited scoring at {role}:{i}")
            correct = int(verdict["correct"])
            capped = prediction["finish"]=="length"
            row_metrics = {"execution":correct}
            if row["task"]=="gsm_diag":
                natural = int(correct and not capped)
                explicit = int(natural and any(e["category"]=="explicit_final" for e in events(prediction["text"],row["answer"])))
                row_metrics = {"raw_math":correct,"completed_math":natural,"explicit_completed_math":explicit,"math_cap":int(capped)}
            for key,val in row_metrics.items():
                values[key].append(val)
            traces[i] = {"emitted_n":prediction["total_new"],"finish":prediction["finish"],**row_metrics}
        observed[role] = values
        case_evidence[role] = traces
    arrays = {m:np.asarray([observed[r][m] for r in NAMES],dtype=float) for m in metrics}
    comparisons = {}
    for name, mat in arrays.items():
        centers, draws = bootstrap({name:mat},REPS,SEED)
        keys = metrics[name]
        comparisons[name] = {}
        for j,ref in enumerate(REFERENCES):
            differences = mat[-1]-mat[j]
            comparisons[name][ref] = paired(centers[name][-1]-centers[name][j],draws[name][-1]-draws[name][j]) | {
                "higher_ids": [i for i,d in zip(keys,differences,strict=True) if d>0],
                "lower_ids": [i for i,d in zip(keys,differences,strict=True) if d<0],
            }
    macros = {}
    for name in ("raw_math","completed_math"):
        center, sampled = bootstrap({name:arrays[name],"execution":arrays["execution"]},REPS,SEED)
        macro, draws = center["specialty"], sampled["specialty"]
        macros[name] = {
            "value_percent":dict(zip(NAMES,macro.tolist(),strict=True)),
            "vs_dense":paired(macro[-1]-macro[2],draws[-1]-draws[2]),
            "vs_best_teacher":paired(macro[-1]-max(macro[:2]),draws[-1]-draws[:2].max(axis=0)),
        }
    traces = {r:{name:sum(looked[r][i]["generated"]==looked[ROLE][i]["generated"] for i in keys)
             for name,keys in (("math",ids_m),("programs",ids_c))} for r in REFERENCES}
    totals = {metric:dict(zip(NAMES,mat.sum(1).astype(int).tolist(),strict=True)) for metric,mat in arrays.items()}
    result = {"protocol_sha256":sha(LOCK),"checkpoint_sha256":ENTITY_SHA256,"new_generation_sha256":sha(RUN),
              "baseline_receipts":lock["raw_reference_receipts"],"parameters":{"physical":COUNT,"dense":ORIGINAL},
              "denominators":{"math":len(ids_m),"programs":len(ids_c)},"counts":totals,"paired":comparisons,
              "macro":macros,"identical_trajectory_with_physical":traces,"case_evidence":case_evidence,
              "raw_generation_preflight":new["preflight"]}
    write_json(SCORES,result)
    print("counts",totals,"dense comparisons",{k:v["directional"] for k,v in comparisons.items()},
          "macros",macros,"scores",sha(SCORES),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","score"))
    cli.add_argument("--device",default="cuda:4")
    args = cli.parse_args()
    torch.set_num_threads(4)
    if args.stage=="freeze":
        freeze()
        print(sha(LOCK))
    elif args.stage=="run":
        run(args.device)
    else:
        evaluate()
