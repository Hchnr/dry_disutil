"""Add the archived rounded-uniform donor to the fixed OLMo attention replay."""

import argparse
from pathlib import Path

import torch

from compression_nll import load_checkpoint
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_rope_attention_replay as replay
from scripts.ifeval_run import sha, verify, write_json

REPORT = replay.REPORT
SOURCE = replay.radius.SOURCE / "late_uniform_donor/boundary_rounding"
LOCK, OUT = REPORT/"uniform_protocol.json", REPORT/"uniform_result.json"


@torch.inference_mode()
def run(device):
    if OUT.exists():
        raise FileExistsError(OUT)
    paths = [SOURCE/f"uniform_{x}.json" for x in ("donor","reciprocal")]
    p,c = map(replay.read,paths)
    prior = replay.read(replay.LOCK)
    assert p["parameters"] == c["parameters"] == 7298011136
    assert p["dose_sha256"] == c["dose_sha256"] == sha(SOURCE/"dose.json")
    assert p["protocol_sha256"] == c["protocol_sha256"] == sha(SOURCE/"protocol.json")
    config = Path(p["path"])/"config.json"
    parent, child = [Path(x["path"])/"model.safetensors" for x in (p,c)]
    spec = {
        "source_sha256": {str(x):sha(x) for x in [*paths,replay.LOCK,Path(__file__),Path(replay.__file__)]},
        "original_replay_protocol_sha256": sha(replay.LOCK),
        "parent_weights_sha256":p["weights_sha256"],"child_weights_sha256":c["weights_sha256"],
        "design":"Read the stored rounded uniform model and archived reciprocal gains, then run all ten earlier "
                 "fixed replays without posthoc selection. No model weights saved or fitted.",
    }
    if LOCK.exists() and replay.read(LOCK) != spec:
        raise ValueError("Changed uniform replay specification")
    if not LOCK.exists():
        write_json(LOCK,spec)
    verify(parent,p["weights_sha256"])
    verify(config,p["native_config_sha256"])
    verify(config.parent/"tokenizer.json",p["tokenizer_sha256"])
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    gains,digest = replay.device_gains({"child_file":str(child)},device)
    old = replay.read(replay.radius.OUT)
    if digest != old["groups"]["original_reciprocal"]["candidate_loaded_gain_bytes_sha256"]:
        raise ValueError("Uniform candidate is expected to have the exact same BF16 Q/K gains")
    model = load_checkpoint(parent.parent,device)
    assert model.dtype == torch.bfloat16 and sum(x.numel() for x in model.parameters()) == p["parameters"]
    record = {"protocol_sha256":sha(LOCK),"device":torch.cuda.get_device_name(device),"attention_replays":
              {"rounded_uniform":{"candidate_loaded_gain_sha256":digest,"cases":[]}}}
    for case in prior["cases"]:
        ids = torch.tensor(case["ids"],device=device)[None]
        with olmo_layer_rope(model), replay.Observer(
            model,case["queries"],{"reciprocal":gains},"original_reciprocal",case,{}
        ) as observer:
            a = model(input_ids=ids,use_cache=False,logits_to_keep=observer.queries).logits[0]
            observer.changed=True
            b = model(input_ids=ids,use_cache=False,logits_to_keep=observer.queries).logits[0]
        if len(observer.rows)!=32 or any("full" not in l for l in observer.rows) or observer.base_scores:
            raise ValueError("Missing one or more native attention replays")
        native_ids, changed_ids = a.argmax(-1).tolist(), b.argmax(-1).tolist()
        record["attention_replays"]["rounded_uniform"]["cases"].append({
            "id":case["id"],"task":case["task"],"length":len(case["ids"]),"queries":case["queries"],
            "layers":observer.rows,"next_ids_parent":native_ids,"next_ids_reciprocal":changed_ids,
        })
        del observer
        write_json(OUT,record)
        print(case["id"],"length",len(case["ids"]),
              "readout flips",sum(a!=b for a,b in zip(native_ids,changed_ids)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:2")
    run(torch.device(parser.parse_args().device))
