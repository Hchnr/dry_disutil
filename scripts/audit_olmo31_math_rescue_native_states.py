"""Record the original fusion state at each causal Math-to-code fork."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_math_code_branch_rescue as math
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts.ifeval_run import sha, verify, write_json

REPORT = math.REPORT / "native"
LOCK, OUT = REPORT / "protocol.json", REPORT / "states.json"
STATES = trial.WORK / "math_donor_code_forks.safetensors"


def freeze():
    if LOCK.exists():
        plan = math.read(LOCK)
        for path, digest in plan["files"].items():
            verify(Path(path), digest)
        return plan
    math.checked()
    selected = math.read(math.RESCUES)
    verify(math.LOCK, selected["protocol_sha256"])
    verify(math.OUT, selected["math_raw_sha256"])
    targets = [
        {"id": row["id"], "zero_based_emitted_position": row["zero_based_position"],
         "archived_fusion_token": row["fusion_token"], "archived_code_token": row["math_token"]}
        for row in selected["rows"] if row["causal"] and row["zero_based_position"] > 0
    ]
    if not targets:
        raise ValueError("No verified Math rescue at an original incremental position")
    paths = (Path(__file__), Path(native.__file__), math.LOCK, math.RESCUES, trial.LOCK,
             trial.split_lock(math.SPLIT), trial.log_path(math.SPLIT, "fusion"))
    plan = {"files": {str(path): sha(path) for path in paths}, "targets": targets,
            "scope": "Original full fusion prompt order and original BF16 graph; Math donor traces establish "
                     "causal targets. No fitting or held-out use."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def capture(device):
    protocol, plan = freeze(), trial.checked()
    if OUT.exists():
        raise FileExistsError(OUT)
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    items = trial.items(plan, math.SPLIT, tokenizer)
    model = trial.model_for(plan, "fusion", device)
    with decoder_layer_rope():
        decoder, graph = native.graph_decoder(model, plan)
        rows, features, counts = native.run_tape(
            decoder, graph, items, plan, protocol["targets"], tokenizer, model.lm_head
        )
    if rows != math.read(trial.log_path(math.SPLIT, "fusion"))["rows"]:
        raise ValueError("Historical generation or code execution differs")
    records, states = [], {}
    for item in protocol["targets"]:
        key = item["id"]
        feature = features[key]
        logits = feature["native_logits"]
        if (int(logits.argmax()) != item["archived_fusion_token"]
            or feature["runtime"]["rebatch_bf16_logit_exact_count"] != logits.numel()):
            raise ValueError("Native capture failed complete BF16 head verification")
        detail = native.state_stats(logits, item["archived_fusion_token"], item["archived_code_token"])
        states[f"{key}.hidden"] = feature["native_hidden"]
        states[f"{key}.logits"] = logits
        records.append(item | {"native": detail, "runtime": feature["runtime"]})
    candidate = STATES.with_suffix(".pending")
    save_file(states, candidate)
    candidate.replace(STATES)
    result = {"protocol_sha256": sha(LOCK), "original_rows_exact": len(rows), "records": records,
              "state_path": str(STATES), "state_sha256": sha(STATES), **counts}
    write_json(OUT, result)
    print("Exact original tasks", len(rows), "causal Math supports", len(records), sha(OUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture"))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        capture(args.device)
