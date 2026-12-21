"""Capture native graph states for the executed rank-three rescue alternatives."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_composed_code_forks as composed
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts.ifeval_run import sha, verify, write_json

REPORT = composed.REPORT / "native_states"
LOCK = REPORT / "protocol.json"
EVIDENCE = REPORT / "capture.json"
STATES = trial.WORK / "composed_seed_native.safetensors"
read = trial.previous.read


def freeze():
    if LOCK.exists():
        return checked()
    composed.protocol()
    plan = trial.checked()
    source = composed.REPORT / "seed.json"
    proof = read(source)
    verify(composed.LOCK, proof["protocol_sha256"])
    baseline = trial.results(plan, "seed", "fusion")
    targets = []
    for row in proof["rows"]:
        selected = row["arms"]["matched_alternative"]
        if not selected["rescued"]:
            continue
        key, position = row["id"], row["first_token"] - 1
        old = row["arms"]["fusion"]
        if not old["replays_original_fusion_tokens"] or old["rescued"] or row["arms"]["code"]["rescued"]:
            raise ValueError("Alternative was not independently rescued against both controls")
        if position <= 0 or baseline[key]["tokens"][position] != old["token"]:
            raise ValueError("The alternative did not come from the registered incremental position")
        targets.append({
            "id": key, "zero_based_emitted_position": position,
            "archived_fusion_token": old["token"], "archived_code_token": selected["token"],
        })
    if len(targets) != 2:
        raise ValueError("Expected the two archived alternative rescues")
    inputs = (Path(__file__), Path(native.__file__), composed.LOCK, source, trial.LOCK,
              trial.split_lock("seed"), trial.log_path("seed", "fusion"))
    result = {"files": {str(path): sha(path) for path in inputs}, "targets": targets,
              "source": "Both original models initially failed; the registered alternative alone did not "
                        "pass, and only its forced-then-free continuation rescued the task."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, result)
    return result


def checked():
    plan = read(LOCK)
    for path, digest in plan["files"].items():
        verify(Path(path), digest)
    return plan


@torch.inference_mode()
def capture(device):
    audit, plan = checked(), trial.checked()
    if EVIDENCE.exists():
        raise FileExistsError(EVIDENCE)
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    tasks = trial.items(plan, "seed", tokenizer)
    model = trial.model_for(plan, "fusion", device)
    with decoder_layer_rope():
        decoder, recordings = native.graph_decoder(model, plan)
        rows, states, counts = native.run_tape(
            decoder, recordings, tasks, plan, audit["targets"], tokenizer, model.lm_head
        )
    original = read(trial.log_path("seed", "fusion"))["rows"]
    if rows != original:
        raise ValueError("Full seed schedule did not exactly reproduce native outputs and execution")
    recorded, values = [], {}
    for target in audit["targets"]:
        key = target["id"]
        state = states[key]
        logits = state["native_logits"]
        if int(logits.argmax()) != target["archived_fusion_token"]:
            raise ValueError("Rescued target was not captured at the native decision")
        if state["runtime"]["rebatch_bf16_logit_exact_count"] != logits.numel():
            raise ValueError("The captured state cannot be checked against the original full BF16 head")
        values[f"{key}.hidden"] = state["native_hidden"]
        values[f"{key}.logits"] = logits
        details = native.state_stats(logits, target["archived_fusion_token"], target["archived_code_token"])
        recorded.append(target | {"native": details, "runtime": state["runtime"]})
    pending = STATES.with_suffix(".pending")
    save_file(values, pending)
    pending.replace(STATES)
    result = {
        "protocol_sha256": sha(LOCK), "source_sha256": sha(trial.log_path("seed", "fusion")),
        "states": str(STATES), "states_sha256": sha(STATES), "rows_exact": len(rows),
        "records": recorded, **counts,
    }
    write_json(EVIDENCE, result)
    print({"rows_exact": len(rows), "records": recorded}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("freeze")
    sub.add_parser("capture").add_argument("device")
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze()
    else:
        capture(args.device)
