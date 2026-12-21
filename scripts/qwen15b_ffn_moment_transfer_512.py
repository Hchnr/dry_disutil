"""Build matched Qwen FFN controls from one frozen WikiText training batch."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from drydistill.eval_data import read_jsonl, sha256
from drydistill.single_export import Student, clock, common_state, keep_only
from drydistill.single_probe import capture, dump, load
from drydistill.weight_moments import (
    add_attention,
    embedding_gaussian,
    ff_metric_and_residual,
    guarded_priority,
    ordered_keep,
    quadrature,
    squared_contribution,
    swiglu_moments,
)
from report_query_frontier import save


def token_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def training_tokens(split, tokenizer):
    source, manifest = (Path(split[k]) for k in ("source", "source_manifest"))
    if (source.name != "wiki_train.jsonl" or sha256(source) != split["source_sha256"]
        or sha256(manifest) != split["source_manifest_sha256"]
        or json.loads(manifest.read_text())["wiki_train"] != split["manifest_record"]):
        raise ValueError("Changed WikiText training snapshot")
    docs = {row["id"]: row["text"] for row in read_jsonl(source)}
    windows = []
    for item in split["segments"]:
        identifier, offset, length = (item[key] for key in ("doc_id", "offset", "length"))
        if not identifier.startswith("train-"):
            raise ValueError("A calibration segment must come from the training file")
        complete = tokenizer.encode(docs[identifier], add_special_tokens=False).ids
        ids = complete[offset:offset + length]
        if (len(complete) != item["document_tokens"] or len(ids) != length
            or token_sha(ids) != item["token_sha256"]):
            raise ValueError("Changed training document or tokenization")
        windows.append(ids)
    positions = {(item["doc_id"], i) for item in split["segments"]
                 for i in range(item["offset"], item["offset"] + item["length"])}
    unique_ids = len({token for segment in windows for token in segment})
    if (len(positions) != split["independent_positions"] or len(positions) != sum(map(len, windows))
        or unique_ids != split["distinct_token_ids"] or token_sha(windows) != split["ordered_tokens_sha256"]
        or [len(windows), len(windows[0])] != split["batch_shape"]):
        raise ValueError("Changed distinct training positions or frozen batch")
    return windows


def replay_prior(net, previous, width, device):
    """Recover a rank prefix that the finished zero-text checkpoint did not store."""
    state = embedding_gaussian(net.model.embed_tokens.weight)
    grid = quadrature(device)
    scores = []
    for i, layer in enumerate(net.model.layers):
        post_attention = add_attention(state, layer, False, self_mass=0.25)
        gain = post_attention.rms(layer.post_attention_layernorm)
        inputs = post_attention.scale(gain)
        g, u, d = (p.weight.float() for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        moments = swiglu_moments(g, u, inputs, *grid)
        metric, state = ff_metric_and_residual(post_attention, inputs, g, u, d, moments, gain)
        prior = moments.second * metric
        if ordered_keep(prior, width).tolist() != previous["layers_zero_based"][str(i)]["keep"]:
            raise ValueError(f"Could not reproduce the frozen complete-moment mask at layer {i + 1}")
        scores.append(prior)
    return scores


@torch.inference_mode()
def export(path, device):
    plan = json.loads(path.read_text())
    prior_plan = Path(plan["reference_plan"])
    if sha256(prior_plan) != plan["reference_plan_sha256"]:
        raise ValueError("Changed zero-text study")
    reference = json.loads(prior_plan.read_text())
    output, source = (Path(plan[key]) for key in ("checkpoint_root", "teacher"))
    zero = Path(reference["checkpoint_root"])
    for mode, digest in plan["reference_mappings"].items():
        mapping = zero / f"qwen-1.5b_{plan['width']}_{mode}" / "mapping.json"
        if sha256(mapping) != digest:
            raise ValueError(f"Changed frozen zero-text control: {mode}")
    old = json.loads((zero / f"qwen-1.5b_{plan['width']}_depth" / "mapping.json").read_text())
    cfg = {"models": {"teacher": {"path": str(source)}}, "sequence_length": 128}
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision(plan["calibration"]["prior_replay_float32_policy"])
    net, tokenizer = load("teacher", cfg, device)
    width, split = plan["width"], plan["calibration"]
    models = {mode: Student(f"qwen-1.5b_{width}_{mode}512", width, split["batch_shape"][0]) for mode in plan["modes"]}
    if any((output / item.name).exists() for item in models.values()):
        raise ValueError("Use new output locations for the one-shot training controls")
    prior_start = clock(device)
    prior = replay_prior(net, old, width, device)
    prior_seconds = clock(device) - prior_start
    ids = torch.tensor(training_tokens(split, tokenizer), dtype=torch.long, device=device)
    calls, logits_calls = [], []

    def watch_body(_module, args, kwargs):
        x = kwargs["input_ids"]
        calls.append({"shape": list(x.shape), "ordered_tokens_sha256": token_sha(x.cpu().numpy()),
                      "use_cache": kwargs.get("use_cache")})

    def watch_logits(*_args):
        logits_calls.append(True)

    body_handle = net.model.register_forward_pre_hook(watch_body, with_kwargs=True)
    logits_handle = net.lm_head.register_forward_pre_hook(watch_logits)
    begin = clock(device)
    try:
        features = capture(net, list(range(len(net.model.layers))), ids, batch=len(ids))
    finally:
        body_handle.remove()
        logits_handle.remove()
    elapsed = clock(device) - begin
    if (calls != [{"shape": split["batch_shape"], "ordered_tokens_sha256": split["ordered_tokens_sha256"],
                   "use_cache": False}]
        or logits_calls or any(len(h) != split["independent_positions"] for h in features.values())):
        raise ValueError("Unexpected teacher forward count or batch")
    calibration = {"seconds": elapsed, "batches": len(calls), "sha256": split["ordered_tokens_sha256"]}
    diagnostics = []
    for i, layer in enumerate(net.model.layers):
        start = clock(device)
        gate, up, down = (p.weight for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj))
        observed = squared_contribution(features.pop(i).to(device), down.float().square().sum(0))
        protected = prior[i].argsort(descending=True, stable=True)[:split["protected_channels"]]
        activated = ordered_keep(observed, width)
        guarded = ordered_keep(guarded_priority(observed, prior[i], width), width)
        if not torch.isin(protected, guarded).all().item():
            raise ValueError(f"Guarded ranking did not retain every protected channel at layer {i + 1}")
        for mode, keep in (("activation", activated), ("guarded", guarded)):
            models[mode].add(i, keep_only(gate, up, down, keep), {"keep": keep.tolist()}, start)
        diagnostics.append({"layer": i + 1, "width": width, "protected": len(protected),
                            "protected_in_pure_activation": int(torch.isin(protected, activated).sum()),
                            "shared_retained": int(torch.isin(activated, guarded).sum())})
    state = common_state(net)
    for mode, student in models.items():
        result = student.save(output, state, {**cfg, "method": mode, "protected_channels":
                              split["protected_channels"] if mode == "guarded" else 0}, source, calibration)
        if (result["parameters"] != plan["parameters"] or result["calibration_tokens"] != split["independent_positions"]
            or result["forward_passes"] != 1 or result["backward_steps"] != 0):
            raise ValueError("Unexpected physical or calibration budget")
    dump(path.parent / "calibration_audit.json", {"plan_sha256": sha256(path), "body_calls": calls,
         "output_head_calls": len(logits_calls), "unique_source_positions": ids.numel(),
         "distinct_token_ids": split["distinct_token_ids"], "shared_capture_seconds": elapsed,
         "zero_forward_prior_replay_seconds": prior_seconds,
         "prior_replay_float32_policy": torch.get_float32_matmul_precision(),
         "reproduced_all_old_complete_moment_masks": True, "fixed_training_documents": split["segments"]})
    save(path.parent / "guard_diagnostics.csv", diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    export(args.plan, args.device)
