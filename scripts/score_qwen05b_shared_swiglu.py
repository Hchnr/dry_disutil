"""Test physical 10.03% compression without deleting any SwiGLU channels."""

import argparse
import fcntl
import gc
import json
import math
import shutil
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_report import interval, paired_ppl
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.qwen_ffn_shared_factors import factor_weights, load_shared_factor_qwen
from drydistill.single_export import common_state
from drydistill.single_probe import inputs

SOURCE = Path("data/models/qwen")
WORK = Path("/tmp/dry_disutil_20261218/qwen05b_shared_swiglu")
REPORT = Path("reports/query_compact/qwen05b_shared_swiglu")
SCORING = (
    ("data/eval", "wiki_validation", 32),
    ("data/pg19", "wiki_pg19_validation", 32),
)
CONTROL = {
    "teacher": SOURCE,
    "old_uniform_cal32": Path("artifacts/s/4096_cal_cal32"),
    "old_variable_kl": Path("artifacts/width_search_corrected/qwen_4096_kl"),
}
ARMS = ("weights", "activation_metric", "product_metric")
RANKS = {"input_rank": 672, "output_rank": 672}
TARGET = 444_487_552


def input_files(folder):
    return {name: sha256(folder / name) for name in ("config.json", "model.safetensors", "tokenizer.json")}


def freeze():
    config = json.loads(Path("configs/single.json").read_text())
    config["calibration"] = [4]
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    train, fingerprint = inputs(config, tokenizer, "train", "cpu")
    paths = [Path(__file__), Path("src/drydistill/qwen_ffn_shared_factors.py"), Path("src/drydistill/eval_score.py"),
             Path(config["data_root"]) / "wiki_train.jsonl", Path("configs/single.json")]
    protocol = {
        "calibration": {"split": "WikiText-2 train", "size": train.numel(),
                        "input_sha256": fingerprint, "seed": config["segment_seed"]},
        "artifacts": {k: input_files(v) for k, v in CONTROL.items()},
        "paths": {str(p): sha256(p) for p in paths},
        "data": {task: {"sha256": sha256(Path(folder) / f"{task}.jsonl"), "limit": limit}
                 for folder, task, limit in SCORING},
        "score": {"context": 2048, "tokens_per_batch": 8192, "logits_chunk": 2048, "fused": True,
                  "resamples": 10_000, "seed": 20261219},
        "ranks": RANKS,
        "parameters": TARGET,
        "hypothesis": "Retain all 4864 nonlinear channels using a shared gate/up input factor and a "
                      "down-output subspace. At fixed physical ranks, compare weight geometry, "
                      "input/output activation metric, and the diagonal metric from the SwiGLU product "
                      "Jacobian times squared down-column norm on the very same examples.",
        "entry_gate": "To advance the product fit, require paired PPL improvement over weight and plain "
                      "activation fits (95% upper below 1 on both development groups) and PPL vs teacher "
                      "95% upper at most 1.05 on both. Prior FFN width controls have the same parameter count.",
    }
    protocol_path = REPORT / "protocol.json"
    if protocol_path.is_file():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("The locked factor experiment changed")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        save(protocol_path, protocol)
    return protocol, tokenizer, train


def collect_activation(net, tokens):
    inputs_by_layer, outputs_by_layer = {}, {}

    def record_input(layer):
        def hook(_module, args):
            inputs_by_layer[layer] = args[0].flatten(0, 1)

        return hook

    def record_output(layer):
        def hook(_module, _args, output):
            outputs_by_layer[layer] = output.flatten(0, 1)

        return hook

    with ExitStack() as controls:
        for i, block in enumerate(net.model.layers):
            controls.callback(block.mlp.register_forward_pre_hook(record_input(i)).remove)
            controls.callback(block.mlp.register_forward_hook(record_output(i)).remove)
        net.model(input_ids=tokens, use_cache=False)
    return [(inputs_by_layer[i], outputs_by_layer[i]) for i in range(len(net.model.layers))]


def export(arm, net, examples, state):
    output = WORK / arm
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "model.safetensors"
    if (output / "mapping.json").exists():
        previous = json.loads((output / "mapping.json").read_text())
        if previous["weight_sha256"] != sha256(weights) or previous["protocol_sha256"] != sha256(REPORT / "protocol.json"):
            raise ValueError(f"Export receipt changed for {arm}")
        return previous
    start = monotonic()
    full_state = state.copy()
    for i, block in enumerate(net.model.layers):
        mlp = block.mlp
        factors = factor_weights(
            mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight, **RANKS,
            examples=None if arm == "weights" else examples[i], product_metric=arm == "product_metric",
        )
        full_state.update({f"model.layers.{i}.mlp.{name}": x.cpu() for name, x in factors.items()})
    parameters = sum(t.numel() for t in full_state.values())
    if parameters != TARGET:
        raise ValueError(f"The proposed physical budget changed: {parameters}")
    per_model_config = json.loads((SOURCE / "config.json").read_text())
    per_model_config["shared_swiglu_factors"] = RANKS
    save(output / "config.json", per_model_config)
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt"):
        shutil.copyfile(SOURCE / name, output / name)
    temp = weights.with_suffix(".part")
    save_file(full_state, temp, metadata={"format": "pt"})
    temp.replace(weights)
    receipt = {"weight_sha256": sha256(weights), "parameters": parameters,
               "protocol_sha256": sha256(REPORT / "protocol.json"), "ranks": RANKS,
               "data_tokens": 0 if arm == "weights" else 2048,
               "teacher_batch_forwards": 0 if arm == "weights" else 1,
               "backward_steps": 0, "elapsed_transform_export_seconds": monotonic() - start}
    save(output / "mapping.json", receipt)
    print("Export", arm, parameters, receipt["elapsed_transform_export_seconds"], flush=True)
    return receipt


def paired(current, original, scoring):
    if [(x["id"], x["tokens"]) for x in current] != [(x["id"], x["tokens"]) for x in original]:
        raise ValueError("The scored continuations differ")
    tokens = sum(x["tokens"] for x in current)
    return {"ppl": math.exp(sum(x["nll"] for x in current) / tokens),
            "relative": math.exp(sum(a["nll"] - b["nll"] for a, b in zip(current, original, strict=True)) / tokens),
            "ci95": interval(paired_ppl(current, original, scoring["resamples"],
                                        np.random.default_rng(scoring["seed"]))),
            "documents": len(current), "tokens": tokens}


@torch.inference_mode()
def run(device):
    protocol, tokenizer, train = freeze()
    scoring = protocol["score"]
    net = load_checkpoint(SOURCE, device)
    before = monotonic()
    observed = collect_activation(net, train.to(device))
    torch.cuda.synchronize(device)
    elapsed = monotonic() - before
    shared = common_state(net)
    exports = {arm: export(arm, net, observed, shared) for arm in ARMS}
    save(REPORT / "construction.json", {"exports": exports, "capture_seconds": elapsed, "gpu": torch.cuda.get_device_name(device)})
    del net, observed, shared
    gc.collect()
    torch.cuda.empty_cache()
    prepared = {task: task_inputs(Path(folder), task, tokenizer, {"context_length": scoring["context"]},
                                  scoring, limit) for folder, task, limit in SCORING}
    raw = {task: {} for _, task, _ in SCORING}
    for arm, directory in (CONTROL | {name: WORK / name for name in ARMS}).items():
        member = load_shared_factor_qwen(directory, device) if arm in ARMS else load_checkpoint(directory, device)
        count = sum(p.numel() for p in member.parameters())
        if count != (494_032_768 if arm == "teacher" else TARGET):
            raise ValueError(f"Unexpected live parameter count in {arm}: {count}")
        for task, packed in prepared.items():
            raw[task][arm] = score_task(member, packed, scoring["logits_chunk"], scoring["fused"])
            save(REPORT / f"{task}_{arm}.json", raw[task][arm])
            print("Scored", task, arm, count, flush=True)
        del member
        gc.collect()
        torch.cuda.empty_cache()
    comparison = {}
    for _, task, _ in SCORING:
        rows = raw[task]
        comparison[task] = {arm: paired(items, rows["teacher"], scoring) for arm, items in rows.items()}
        comparison[task]["product_vs_plain"] = paired(rows["product_metric"], rows["activation_metric"], scoring)
        comparison[task]["product_vs_weights"] = paired(rows["product_metric"], rows["weights"], scoring)
        comparison[task]["product_vs_prior_kl"] = paired(rows["product_metric"], rows["old_variable_kl"], scoring)
    gates = [x["product_metric"]["ci95"][1] <= 1.05 and x["product_vs_plain"]["ci95"][1] < 1
             and x["product_vs_weights"]["ci95"][1] < 1 for x in comparison.values()]
    save(REPORT / "result.json", {"paired": comparison, "product_gate_passed": all(gates),
                                "protocol_sha256": sha256(REPORT / "protocol.json")})
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    with (WORK.parent / f"cuda{args.device}.lease").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)
