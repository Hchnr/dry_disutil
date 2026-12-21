"""Measure native top-two logits at a recorded greedy branch point."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from bench_fixed_olmo_mask_graph import MASK, original_inputs
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan

from drydistill.bpe_visibility import VisibleBPE
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


@torch.inference_mode()
def run(device_name, repeated, output):
    plan_path = MASK / "plan.json"
    paired = output.parent / "paired.json"
    plan = source_plan(plan_path)
    old = json.loads(paired.read_text())
    if output.exists() or old["plan_sha256"] != file_hash(plan_path):
        raise ValueError("The original branch proof changed or the output exists")
    doc = next(row for row in old["requests"] if row["locale"] == "en")
    votes = [x["student_native"]["ids"] for x in doc["pairs"]]
    a, b = next((x, y) for x in votes for y in votes if x != y)
    index = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
    case = plan["models"]["ascii"]
    folder = Path(case["path"])
    if any(file_hash(folder / k) != v for k, v in case["files"].items()):
        raise ValueError("The native branch checkpoint changed")
    tokenizer = {"student": VisibleBPE.from_pretrained(folder),
                 "teacher": Tokenizer.from_file(str(Path(plan["models"]["teacher"]["path"]) / "tokenizer.json"))}
    reference = json.loads((MASK / "native_device_pairs.json").read_text())
    original = next(row for row in original_inputs(plan, reference, tokenizer) if row["locale"] == "en")
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    initial = gpu_snapshot(device)
    model = load_checkpoint(folder, device)
    prompt = torch.tensor([[model.config.eos_token_id, *original["ids"]["student"]]], device=device)
    pieces = torch.tensor(a[:index], device=device)
    rows = []
    with olmo_layer_rope(model, enabled=True):
        for _ in range(repeated):
            cache = model(prompt, use_cache=True, logits_to_keep=1)
            for forced in pieces:
                cache = model(forced.reshape(1, 1), past_key_values=cache.past_key_values, use_cache=True, logits_to_keep=1)
            scores = cache.logits[0, -1].float()
            values, ids = scores.topk(2)
            rows.append({"top2_ids": ids.tolist(), "top2_logits": values.tolist(),
                         "top2_gap": float(values[0] - values[1]),
                         "recorded_branch_logits": scores[[a[index], b[index]]].tolist()})
    dump(output, {"plan_sha256": file_hash(plan_path), "paired_sha256": file_hash(paired), "locale": "en",
                   "prompt_sha256": original["sha256"], "first_divergent_generated_index_zero_based": index,
                   "common_generated_prefix_ids": a[:index], "observed_original_branch_ids": [a[index], b[index]],
                   "replay": rows, "device": device_name, "before_gpu": initial, "after_gpu": gpu_snapshot(device)})
    print(index, [a[index], b[index]], rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.device, args.repeats, args.output)
