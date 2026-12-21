"""Export the admitted gain bundle as a native BF16 model and lock official generation."""

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch

import torch
from query_layered_frontier import write_student
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from drydistill.query_compact import read_weights
from scripts import eval_olmo31_donor_formal as prior
from scripts import eval_olmo31_topology_formal as formal
from scripts import olmo31_reciprocal_rope_gains as experiment
from scripts.ifeval_run import sha, verify, write_json

ROLE="reciprocal_full"
ART=experiment.ART
REPORT=experiment.REPORT/"formal"
RAW=experiment.RAW/"formal"
LOCK=REPORT/"protocol.json"
CHECKPOINT=REPORT/"checkpoint.json"


def read(path):
    return experiment.read(path)


def export():
    plan=experiment.checked()
    results=read(experiment.REPORT/"results.json")
    verify(experiment.PLAN,results["protocol_sha256"])
    if not results["phase_gate_passed"]:
        raise ValueError("Frozen independent phase gate did not admit export")
    if CHECKPOINT.exists():
        receipt=read(CHECKPOINT)
        verify(ART/ROLE/"model.safetensors",receipt["weights_sha256"])
        return receipt
    start=monotonic()
    parent=Path(plan["parent"])
    verify(parent/"model.safetensors",plan["parent_weights_sha256"])
    built=read(experiment.REPORT/"construction.json")
    ref=built["physically_changed_weights"]["reciprocal"]
    gain_path=Path(ref["path"])
    verify(gain_path,ref["sha256"])
    gain=load_file(gain_path)
    state=read_weights(parent)
    if not gain.keys()<=state.keys() or len(gain)!=64:
        raise ValueError("Change scope is not the frozen 64 native gains")
    if len(state)!=355 or any(v.dtype!=torch.bfloat16 for v in state.values()):
        raise ValueError("Unexpected native model tensor inventory")
    if any(state[key].shape!=value.shape or value.dtype!=torch.bfloat16 for key,value in gain.items()):
        raise ValueError("Edited tensor shape or BF16 dtype changed")
    changed=sum(int((state[k]!=v).sum()) for k,v in gain.items())
    state.update(gain)
    if sum(x.numel() for x in state.values())!=plan["parameters"]:
        raise ValueError("Native parameter count changed")
    destination=ART/ROLE
    weights_sha=write_student(state,read(parent/"config.json"),parent,destination)
    copyfile(parent/"chat_template.jinja",destination/"chat_template.jinja")
    with safe_open(destination/"model.safetensors",framework="pt",device="cpu") as file:
        if set(file.keys())!=set(state) or any(not torch.equal(file.get_tensor(k),v) for k,v in state.items()):
            raise ValueError("Native model file did not preserve the exact tested tensor state")
    shas={f.name:sha(f) for f in destination.iterdir() if f.is_file() and f.name!="model.safetensors"}
    immutable_assets=("config.json","tokenizer.json","tokenizer_config.json","generation_config.json","chat_template.jinja")
    for name in immutable_assets:
        verify(parent/name,shas[name])
    receipt={"parent_weights_sha256":plan["parent_weights_sha256"],"eligible_screen_sha256":sha(experiment.REPORT/"results.json"),
             "gain_bundle_sha256":ref["sha256"],"weights_sha256":weights_sha,"parameters":plan["parameters"],
             "native_metadata":shas,"path":str(destination),"changed_bf16_gain_coefficients":changed,
             "native_tensors_audited":len(state),"seconds":monotonic()-start,"bytes":(destination/"model.safetensors").stat().st_size,
             "exporter_sha256":sha(Path(__file__))}
    REPORT.mkdir(parents=True,exist_ok=True)
    write_json(CHECKPOINT,receipt)
    print("native exact export",receipt,flush=True)
    return receipt


def freeze():
    if LOCK.exists():
        locked=read(LOCK)
        for f,digest in locked["sources"].items():
            verify(Path(f),digest)
        return locked
    receipt=export()
    old=read(prior.LOCK)
    _,prompt_sha,cases=formal.prompt_batches(old["settings"],old["expected_ids"])
    tokenizer=Tokenizer.from_file(str(Path(receipt["path"])/"tokenizer.json"))
    if prompt_sha!=old["prompt_sha256"] or len(cases)!=1483 or any(
        ids!=tokenizer.encode(text,add_special_tokens=False).ids for _,ids,_,text in cases
    ):
        raise ValueError("Exact official prompts, order, budget or prompt tokenization changed")
    for refs in old["controls"].values():
        for path,digest in refs.items():
            verify(Path(path),digest)
    clock_ref=Path("results/ifeval_fusion/olmo31_donor_topology_factorial")
    runtime={p.stem:read(p)["seconds"] for p in sorted(clock_ref.glob("*.json")) if "seconds" in read(p)}
    locked={"sources":{str(p):sha(p) for p in (Path(__file__),Path(formal.__file__),prior.LOCK,CHECKPOINT,
                      experiment.PLAN,experiment.REPORT/"results.json",experiment.REPORT/"completion_audit.json",
                      Path("src/drydistill/olmo_decode.py"),Path("src/drydistill/olmo_rope.py"),
                      Path("src/drydistill/generation.py"),Path("src/drydistill/code_test.py"))},
            "controls":old["controls"],
            "candidates":{ROLE:{"receipt_sha256":sha(CHECKPOINT),"weights_sha256":receipt["weights_sha256"],
                                 "config_sha256":receipt["native_metadata"]["config.json"]}},
            "parameters":receipt["parameters"],"settings":old["settings"],"expected_ids":old["expected_ids"],
            "prompt_sha256":prompt_sha,"bootstrap":old["bootstrap"],"previous_full_specialty_wall_seconds":runtime,
            "scope":"Ready-only official lock for one admitted fixed BF16 entity. Exact project test 1319 GSM8K and 164 HumanEval, paired original Code3.1 and Math3.1. "
                    "Original raw GSM8K+execution rule plus actual completion sensitivity. The original 14,256 common gate remains separate and mandatory. No selection based on formal outcomes."}
    write_json(LOCK,locked)
    print("frozen original run",sha(LOCK),len(cases),runtime,flush=True)
    return locked


def run(device):
    locked=freeze()
    with patch.multiple(formal,RUN=RAW,LOCK=LOCK,freeze=lambda:locked),patch.object(formal.transfer,"ART",ART):
        formal.run(ROLE,device)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("export","freeze","run"))
    parser.add_argument("--device",default="cuda:5")
    args=parser.parse_args()
    if args.stage=="run":
        run(args.device)
    elif args.stage=="export":
        export()
    else:
        freeze()
