"""Isolate errors from the shared input factor and the down output factor."""

import argparse
import fcntl
import gc
import json
from pathlib import Path

import score_qwen05b_shared_swiglu as old
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.qwen_ffn_shared_factors import load_shared_factor_qwen


class FactorSide(nn.Module):
    def __init__(self, original, factored, side):
        super().__init__()
        self.input_factor = factored.input_factor if side == "input" else nn.Identity()
        self.gate_proj = factored.gate_proj if side == "input" else original.gate_proj
        self.up_proj = factored.up_proj if side == "input" else original.up_proj
        self.output_factor = factored.output_factor if side == "output" else nn.Identity()
        self.down_proj = factored.down_proj if side == "output" else original.down_proj

    def forward(self, inputs):
        hidden = self.input_factor(inputs)
        h = F.silu(self.gate_proj(hidden)) * self.up_proj(hidden)
        return self.down_proj(self.output_factor(h))


@torch.inference_mode()
def run(device):
    report = old.REPORT / "factor_side_diagnosis"
    report.mkdir(exist_ok=True)
    candidate_path = old.WORK / "product_metric"
    parent = json.loads((old.REPORT / "protocol.json").read_text())
    prior = json.loads((old.REPORT / "result.json").read_text())
    if sha256(old.REPORT / "protocol.json") != prior["protocol_sha256"]:
        raise ValueError("The prior experiment is no longer sealed")
    receipt = json.loads((candidate_path / "mapping.json").read_text())
    if sha256(candidate_path / "model.safetensors") != receipt["weight_sha256"]:
        raise ValueError("The product factors no longer match the original")
    if old.input_files(old.SOURCE) != parent["artifacts"]["teacher"]:
        raise ValueError("The original teacher changed")
    lock = report / "protocol.json"
    protocol = {
        "parent_sha256": sha256(old.REPORT / "protocol.json"),
        "parent_result_sha256": sha256(old.REPORT / "result.json"),
        "candidate_mapping_sha256": sha256(candidate_path / "mapping.json"),
        "code_sha256": sha256(Path(__file__)),
        "controls": ["only original product input factor", "only original product down-output factor"],
        "decision": "Reuse existing development texts to diagnose location only. Single-side controls have "
                    "different physical parameter counts, and no new fit, calibration or acceptance test.",
    }
    if lock.exists() and json.loads(lock.read_text()) != protocol:
        raise ValueError("Diagnostic inputs changed")
    if not lock.exists():
        save(lock, protocol)
    teacher = load_checkpoint(old.SOURCE, device)
    product = load_shared_factor_qwen(candidate_path, device)
    original = [layer.mlp for layer in teacher.model.layers]
    tokenizer = Tokenizer.from_file(str(old.SOURCE / "tokenizer.json"))
    cfg = parent["score"]
    prepared = {task: task_inputs(Path(folder), task, tokenizer, {"context_length": cfg["context"]},
                                  cfg, limit) for folder, task, limit in old.SCORING}
    metrics = {}
    for side in ("input", "output"):
        for i, layer in enumerate(teacher.model.layers):
            layer.mlp = FactorSide(original[i], product.model.layers[i].mlp, side).eval()
        count = sum(p.numel() for p in teacher.parameters())
        metrics[side] = {"parameters": count, "paired": {}}
        for task, packed in prepared.items():
            raw = score_task(teacher, packed, cfg["logits_chunk"], cfg["fused"])
            base = json.loads((old.REPORT / f"{task}_teacher.json").read_text())
            both = json.loads((old.REPORT / f"{task}_product_metric.json").read_text())
            save(report / f"{task}_{side}.json", raw)
            stats = old.paired(raw, base, cfg)
            full_ppl = old.paired(both, base, cfg)["ppl"]
            metrics[side]["paired"][task] = {**stats, "both_ppl": full_ppl}
            print(side, task, count, stats, "both PPL", full_ppl, flush=True)
    save(report / "result.json", {"protocol_sha256": sha256(lock), "metrics": metrics})
    del teacher, product, original
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    with (old.WORK.parent / f"cuda{args.device}.lease").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)
