"""Run OSSCAR's verified reference solver on dense SwiGLU FFNs with a matched budget."""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from transformers.masking_utils import create_causal_mask

from drydistill.single_export import Student, clock, common_state, file_hash
from drydistill.single_probe import dump, inputs, load

UPSTREAM = {
    "repo": "https://github.com/mazumder-lab/OSSCAR",
    "revision": "0bd78871ac3730dbd31154620f0a2b759081d76f",
    "sha256": {
        "osscar_prune.py": "8ff7bbec04462f5a73529413686c7c059eaae63900a078f320f35197677e754f",
        "prune_algo.py": "707ae1e1acc31d20c55d7a5cb5d19effbbd80df69a7f13fcc3561553ee3ef625",
    },
}
BENCHMARK = "https://github.com/jmiravet/FFN-Structural-Pruning-Benchmark/blob/955e4a00506dd68128b5e75dd5111128de92dd10/bench/methods/osscar.py"


def official_solver(repo):
    repo = Path(repo).resolve()
    for name, expected in UPSTREAM["sha256"].items():
        if file_hash(repo / name) != expected:
            raise ValueError(f"OSSCAR source file differs from the pinned commit: {name}")
    for name in ("osscar_prune", "prune_algo"):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve().parent != repo:
            raise ValueError(f"{name} was already loaded from a different directory")
    sys.path.insert(0, str(repo))
    try:
        return importlib.import_module("osscar_prune").OSSCAR_prune
    finally:
        sys.path.pop(0)


def widths_for_model(nlayers, maximum, target, profile=None):
    widths = [target] * nlayers if profile is None else profile
    if (
        len(widths) != nlayers
        or any(type(x) is not int or not 0 < x <= maximum for x in widths)
        or sum(widths) != target * nlayers
        or not 0 < target < maximum
    ):
        raise ValueError("Width profile does not obey the target FFN parameter budget")
    return widths


def kept_weights(mlp, width):
    """Materialize the reference solver's support and least-squares down projection."""
    down = mlp.down_proj.weight
    keep = (down.abs().sum(0) > 0).nonzero().flatten()
    if len(keep) != width:
        raise ValueError(f"OSSCAR returned {len(keep)} nonzero columns for a width of {width}")
    triplet = (mlp.gate_proj.weight[keep], mlp.up_proj.weight[keep], down[:, keep])
    if not all(torch.isfinite(w).all().item() for w in triplet):
        raise ValueError("Nonfinite OSSCAR solution")
    return keep, triplet


def install_weights(mlp, triplet):
    """Make the calibration pass use the same physical matrix shapes as deployment."""
    for name, matrix in zip(("gate_proj", "up_proj", "down_proj"), triplet, strict=True):
        previous = getattr(mlp, name)
        if previous.bias is not None:
            raise ValueError("This adapter expects bias-free SwiGLU projections")
        output, inputs = matrix.shape
        new = nn.Linear(inputs, output, bias=False, device="meta")
        new.weight = nn.Parameter(matrix.contiguous(), requires_grad=False)
        setattr(mlp, name, new)
    mlp.intermediate_size = triplet[0].shape[0]


def context(net, tokens):
    """Recreate the official no-padding, no-cache decoder prefill inputs."""
    config = net.config
    if config.model_type not in ("qwen2", "llama"):
        raise ValueError("Current OSSCAR adapter supports Qwen2 and Llama FFNs")
    if any(kind != "full_attention" for kind in (getattr(config, "layer_types", None) or ())):
        raise ValueError("Current OSSCAR adapter expects full causal attention")
    hidden = net.model.embed_tokens(tokens)
    positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
    args = {
        "attention_mask": create_causal_mask(
            config=config,
            inputs_embeds=hidden,
            attention_mask=None,
            past_key_values=None,
            position_ids=positions,
        ),
        "position_ids": positions,
        "position_embeddings": net.model.rotary_emb(hidden, positions),
        "past_key_values": None,
        "use_cache": False,
    }
    return hidden, args


def fit_layer(layer, hidden, layer_args, width, solver, damping, drop_batch, propagate):
    """Collect OSSCAR Gram statistics before pruning and advance with the trimmed block."""
    mlp = layer.mlp
    original_width = mlp.down_proj.in_features
    calibration_forwards = 0
    if original_width > width:
        operation = solver(
            mlp.down_proj,
            "OSSCAR_prune",
            nsamples=len(hidden),
            seqlen=hidden.shape[1],
            update_iter=drop_batch,
            lambda2=damping,
            layername="fc2",
            local_fc=False,
        )

        def record(_module, args, output):
            operation.add_batch(args[0], output)

        hook = mlp.down_proj.register_forward_hook(record)
        try:
            for doc in hidden.split(1):
                layer(doc, **layer_args)
            calibration_forwards += len(hidden)
        finally:
            hook.remove()
        # The original solver converts float sparsity to floor-integer support.
        # Pick a midpoint that realizes width exactly across all model layers.
        sparsity = 1 - (width + 0.5) / original_width
        operation.prune(sp_fc=sparsity, sp_out=0)
        operation.free()
    if original_width > width:
        keep, weight = kept_weights(mlp, width)
        install_weights(mlp, weight)
    else:
        keep = torch.arange(original_width, device=hidden.device)
        weight = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
    if propagate:
        hidden = layer(hidden, **layer_args)
        calibration_forwards += 1
    return hidden, keep, weight, calibration_forwards


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    solver = official_solver(args.upstream)
    config = json.loads(args.config.read_text())
    config["segment_seed"] = config["segment_seed"] if args.segment_seed is None else args.segment_seed
    config["models"]["source"] = {"path": str(args.teacher)}
    net, tokenizer = load("source", config, args.device)
    tokens, _ = inputs(config, tokenizer, "train", args.device)
    tokens = tokens[:4]
    digest = hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest()
    if len(tokens) != 4 or tokens.shape[1] != 512:
        raise ValueError("This matched baseline uses four documents of 512 tokens each")
    layer_count = len(net.model.layers)
    profile = None
    if args.profile:
        meta = json.loads(args.profile.read_text())
        profile = meta["width"]
        if not isinstance(profile, list):
            raise ValueError("Expected explicit per-layer widths in the profile manifest")
        if meta["calibration_raw_sha256"] != digest or meta["source"] != json.loads(
            (args.teacher / "source.json").read_text()
        ):
            raise ValueError("Profile source teacher or calibration data differs")
    widths = widths_for_model(layer_count, net.config.intermediate_size, args.width, profile)
    label = args.teacher.name + ("_osscar_profile" if profile is not None else "_osscar_uniform")
    student = Student(label, args.width if profile is None else widths, len(tokens))
    static = common_state(net)
    operations, trace = 0, []
    torch.cuda.reset_peak_memory_stats(args.device)
    started = clock(args.device)
    hidden, layout = context(net, tokens)
    for layer_id, (layer, width) in enumerate(zip(net.model.layers, widths, strict=True)):
        begin = clock(args.device)
        hidden, keep, triplet, forwards = fit_layer(
            layer, hidden, layout, width, solver, args.damping, args.drop_batch, layer_id + 1 < layer_count
        )
        operations += forwards
        student.add(layer_id, triplet, {"keep": keep.tolist(), "width": width}, begin)
        elapsed = clock(args.device) - begin
        trace.append({"layer": layer_id + 1, "width": width, "block_forwards": forwards, "seconds": elapsed})
        print(f"OSSCAR FFN {layer_id + 1}/{layer_count}: width {width}, {elapsed:.2f}s", flush=True)
    elapsed = clock(args.device) - started
    budget = {
        "batches": operations,
        "seconds": 0.0,
        "sha256": digest,
    }
    config["osscar"] = {
        "source": UPSTREAM,
        "ffn_adaptation_reference": BENCHMARK,
        "lambda_relative_diagonal": args.damping,
        "drop_batch": args.drop_batch,
        "local_swap": False,
        "profile_sha256": file_hash(args.profile) if args.profile else None,
        "budget_unit": "decoder block forward calls; minibatches of 1 for statistics and 4 for propagation",
        "calibration_tokens": tokens.numel(),
        "score_devices": [torch.cuda.get_device_name(args.device)],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "construction_seconds_before_export": elapsed,
    }
    record = student.save(args.output, static, config, args.teacher, budget)
    dump(
        args.output / (label + "_run.json"),
        {
            "configuration": config["osscar"],
            "export": record,
            "trace": trace,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/qwen"))
    parser.add_argument("--config", type=Path, default=Path("configs/single.json"))
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/osscar_reference"))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--segment-seed", type=int)
    parser.add_argument("--damping", type=float, default=0.01)
    parser.add_argument("--drop-batch", type=int, default=10)
    args = parser.parse_args()
    if args.damping <= 0 or args.drop_batch <= 0:
        parser.error("Damping and drop batch must be positive")
    run(args)


if __name__ == "__main__":
    main()
