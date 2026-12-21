"""Freeze one greedy continuation of the existing training document and check its quality."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from query_body_fisher import token_record
from query_calibration_diversity import digest
from query_robust_head_groups import freeze_inputs

from drydistill.eval_data import sha256
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_probe import dump, load


def greedy(model, prompt, limit):
    configuration = model.generation_config.eos_token_id
    eos = {configuration} if isinstance(configuration, int) else set(configuration or [])
    current, cache, generated, losses = prompt, None, [], []
    for _ in range(limit):
        step = model(current, use_cache=True, past_key_values=cache, logits_to_keep=1)
        logits = step.logits[0, -1].float()
        best, index = logits.max(0)
        prediction = int(index)
        generated.append(prediction)
        losses.append(float(logits.logsumexp(0) - best))
        if prediction in eos:
            break
        cache, current = step.past_key_values, index.reshape(1, 1)
    return generated, losses


def summarize_generation(generated, losses, original_nll, plan):
    words = Counter(generated)
    tuples = list(zip(generated, generated[1:], generated[2:], generated[3:]))
    distinct = len(set(tuples)) / len(tuples) if tuples else 0.0
    maximum = max(words.values(), default=0) / max(1, len(generated))
    mean = sum(losses) / len(losses)
    guard = plan["generation_guard"]
    return {"generated_tokens": len(generated), "unique_token_ids": len(words), "max_single_token_share": maximum,
            "distinct_fourgrams": distinct, "original_mean_nll": original_nll, "greedy_mean_nll": mean,
            "nll_reduction": original_nll - mean, "generated_token_ids_sha256": digest(generated),
            "eligible": len(generated) == plan["synthetic_tokens"] and distinct >= guard["min_distinct_fourgrams"]
            and maximum <= guard["max_single_token_share"] and original_nll - mean >= guard["min_mean_nll_reduction_nats"]}


@torch.inference_mode()
def run(args):
    plan = json.loads(args.plan.read_text())
    freeze_inputs(plan)
    destination = Path(plan["outputs"]["artifact"])
    if destination.exists():
        raise ValueError("The frozen trajectory cannot be replaced")
    teacher, tokenizer = load("source", {"models": {"source": {"path": plan["teacher"]}}}, args.device)
    ids, provenance = token_record(tokenizer, args.calibration, plan["unique_tokens"])
    condition = plan["prefix_tokens"]
    if (provenance["doc_id"], provenance["dataset_sha256"], digest(ids[:condition]), digest(ids)) != (
        plan["training_doc"], plan["training_dataset_sha256"], plan["prefix1920_sha256"], plan["full2048_sha256"]
    ):
        raise ValueError("The frozen conditioning text changed")
    tokens = torch.tensor([ids], device=teacher.device)
    start = time.monotonic()
    with olmo_layer_rope(teacher):
        hidden = teacher.model(input_ids=tokens, use_cache=False).last_hidden_state[0, condition-1:-1]
        source_nll = float(F.cross_entropy(teacher.lm_head(hidden).float(), tokens[0, condition:]))
        generated, losses = greedy(teacher, tokens[:, :condition], plan["synthetic_tokens"])
    record = {**provenance, **summarize_generation(generated, losses, source_nll, plan),
              "conditioning_tokens": condition, "generation_forward_calls": len(generated), "reference_forward_calls": 1,
              "generation_input_tokens_processed": condition + len(generated) - 1,
              "same_original_text_target_tokens": len(ids) - condition, "synthetic_generated_loss_nats": losses,
              "backward_steps": 0, "optimizer_steps": 0, "seconds": time.monotonic() - start,
              "plan_sha256": sha256(args.plan), "script_sha256": sha256(__file__)}
    destination.mkdir(parents=True, exist_ok=False)
    dump(destination / "generation.json", record)
    dump(destination / "trajectory_ids.json", generated)
    print("GREEDY", {k: record[k] for k in ("eligible", "generated_tokens", "distinct_fourgrams",
                                            "max_single_token_share", "original_mean_nll", "greedy_mean_nll")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/query_greedy_projection/plan.json"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args())
