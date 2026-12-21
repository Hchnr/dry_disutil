"""Replay logical four-way readout swaps through exact native OLMo forward passes."""

import argparse
import gc
from pathlib import Path

import torch

from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_natural_finalization as study
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, write_json
from scripts.math_code_readiness import read_json


@torch.inference_mode()
def replay(model, contexts, choice_ids, stops):
    states, margins = [], []
    capture = []

    def take_state(_module, args):
        capture.append(args[0][0, -1].detach().cpu())

    hook = model.model.norm.register_forward_pre_hook(take_state)
    try:
        with olmo_layer_rope(model):
            for item in contexts:
                capture.clear()
                ids = torch.tensor([item["prefix_ids"]], device=model.device)
                logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, 0].float()
                if len(capture) != 1:
                    raise ValueError("missing native final normalization input")
                states.append(capture[0])
                if item["stage"] == "correct_midtrace":
                    margin = logits[choice_ids[0]] - logits[choice_ids[1]]
                else:
                    keep = logits.clone()
                    keep[stops] = -torch.inf
                    margin = logits[stops].logsumexp(0) - keep.max()
                margins.append(float(margin))
    finally:
        hook.remove()
    return torch.stack(states), margins


def run(device):
    cfg = read_json(study.PLAN)
    lock = study.freeze(cfg)
    contexts, choices = study.frozen_forward_positions(cfg)
    stops = read_json(study.revision.baseline.GENERATION)["stops"]
    aliases = list(cfg["teachers"])
    results = []
    for alias, other in (aliases, aliases[::-1]):
        model = load_model(study.revision.MODELS / alias, device)
        if sum(p.numel() for p in model.parameters()) != cfg["parameter_count"]:
            raise ValueError("native teacher parameter count changed")
        native_states, own = replay(model, contexts, choices, stops)
        other_source = Weights(study.revision.MODELS / other)
        norm = other_source.tensor("model.norm.weight", device)
        head = other_source.tensor("lm_head.weight", device).clone()
        ids = lock["reserved_readout_rows_from_code"]
        head[ids] = model.lm_head.weight[ids]
        model.model.norm.weight = torch.nn.Parameter(norm, requires_grad=False)
        model.lm_head.weight = torch.nn.Parameter(head, requires_grad=False)
        cross_states, cross = replay(model, contexts, choices, stops)
        if not torch.equal(native_states.view(torch.int16), cross_states.view(torch.int16)):
            raise ValueError(
                f"the readout swap unexpectedly changed the BF16 pre-normalization state for {alias}"
            )
        for context, same, swapped in zip(contexts, own, cross, strict=True):
            results.append(
                {
                    **{k: v for k, v in context.items() if k != "prefix_ids"},
                    "state_model": alias,
                    "cross_readout": other,
                    "prefix_tokens": len(context["prefix_ids"]),
                    "own_margin": same,
                    "cross_margin": swapped,
                }
            )
        print(alias, "native crossover", len(contexts), "identical BF16 states", flush=True)
        del model, other_source, head, norm
        gc.collect()
        torch.cuda.empty_cache()
    write_json(
        study.READOUT,
        {
            "lock_sha256": sha(study.LOCK),
            "trace_sha256": sha(study.TRACE),
            "replay_script_sha256": sha(Path(__file__)),
            "pre_normalization_states_bitwise_identical": True,
            "choices_at_first_distinct_token": choices,
            "participants": aliases,
            "contexts": contexts,
            "results": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:4")
    run(parser.parse_args().device)
