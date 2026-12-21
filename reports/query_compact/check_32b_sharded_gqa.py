"""Exercise the frozen Q/K overlay and two-device loader on a small 40:8 GQA model."""

import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path

import torch
from transformers import Olmo3Config, Olmo3ForCausalLM


def make_tiny_source(path, zero_removed):
    config = Olmo3Config(
        vocab_size=128, hidden_size=320, intermediate_size=384, num_hidden_layers=4,
        num_attention_heads=40, num_key_value_heads=8, max_position_embeddings=65536,
        sliding_window=16, layer_types=["sliding_attention", "full_attention"] * 2,
        pad_token_id=0, tie_word_embeddings=False,
        rope_parameters={"rope_type": "yarn", "rope_theta": 500000, "factor": 8.0,
                         "beta_fast": 32.0, "beta_slow": 1.0, "original_max_position_embeddings": 8192,
                         "attention_factor": 1.2079441541679836},
    )
    torch.manual_seed(20261218)
    model = Olmo3ForCausalLM(config).to(dtype=torch.bfloat16).eval()
    removed = []
    for layer_id, block in enumerate(model.model.layers):
        for role, count in (("q", 40 + 2 * layer_id), ("k", 20 + 2 * layer_id)):
            attn = block.self_attn
            projection = getattr(attn, f"{role}_proj")
            norm = getattr(attn, f"{role}_norm")
            generator = torch.Generator().manual_seed(1234 + count)
            indices = torch.randperm(projection.out_features, generator=generator)[:count]
            norm.weight[indices] = 0
            if zero_removed:
                projection.weight[indices] = 0
            removed.append((layer_id, role, count))
    model.save_pretrained(path, max_shard_size="700KB")
    (path / "source.json").write_text(json.dumps({"synthetic": True, "zero_removed": zero_removed}))
    return removed


def inspect_run(model, context, teacher_forced, prefill, cached, generation):
    with context(model):
        first = model(prefill, use_cache=True)
        second = model(cached, past_key_values=first.past_key_values, use_cache=True)
        native_shapes = [(list(layer.keys.shape), list(layer.values.shape), str(layer.keys.device))
                         for layer in second.past_key_values.layers]
        greedy = model.generate(generation, attention_mask=torch.ones_like(generation), do_sample=False,
                                use_cache=True, max_new_tokens=6, eos_token_id=None)
        scores = teacher_forced(model, generation[:, :12].tolist())
    return first.logits.cpu(), second.logits.cpu(), greedy.cpu(), native_shapes, scores


def verify_case(source, overlay, devices, zeroed, modules):
    export, load_sharded, layer_rope, teacher_forced = modules
    removed = make_tiny_source(source, zeroed)
    descriptor = export(source, overlay, devices[0])
    expected = [(layer + 1, role, count, 16, (count - 16) * 320) for layer, role, count in removed]
    actual = [(row["layer"], row["projection"], row["removed"], row["rank"], row["saved_parameters"])
              for row in descriptor["records"]]
    if expected != actual:
        raise ValueError("Unexpected Q/K widths or compression parameter counts")

    ids = torch.randint(1, 128, (2, 28), generator=torch.Generator().manual_seed(24)).to(devices[0])
    inputs = ids[:, :21], ids[:, 21:22], ids[:, 2:20]
    # The exact-zero case compares to unmodified dense projections. The nonzero
    # case compares the same serialized compact weights under native one-device placement.
    ref = load_sharded(source, [devices[0]] * 2, 2, None if zeroed else overlay)
    reference = inspect_run(ref, layer_rope, teacher_forced, *inputs)
    before = sum(p.numel() for p in ref.parameters())
    del ref
    gc.collect()
    actual_model = load_sharded(source, devices, 2, overlay)
    observed = inspect_run(actual_model, layer_rope, teacher_forced, *inputs)
    after = sum(p.numel() for p in actual_model.parameters())
    if zeroed and before - after != descriptor["saved_parameters"]:
        raise ValueError("Reloaded model parameter count differs from overlay")
    for a, b in zip(reference[:3], observed[:3], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    if reference[4] != observed[4]:
        raise ValueError("Fused teacher-forced scoring changed")
    for expected_device, (keys, values, device) in zip([devices[0]] * 2 + [devices[1]] * 2, observed[3], strict=True):
        if keys != values or keys[:2] != [2, 8] or keys[-1] != 8 or device != expected_device:
            raise ValueError("Native GQA cache changed")
    return {"deleted_rows_exact_zero": zeroed, "replaced_tensor_count": len(descriptor["replacement_index"]),
            "projection_checks": descriptor["records"], "total_parameters_saved": descriptor["saved_parameters"],
            "prefill_logits_max_abs": 0.0, "cached_logits_max_abs": 0.0,
            "greedy_generated_per_prompt": observed[2].shape[-1] - inputs[2].shape[-1],
            "greedy_exact": True, "native_cache_shapes": observed[3], "fused_teacher_forced_scores": observed[4]}


@torch.inference_mode()
def run(args):
    sys.path.insert(0, str((args.workspace / "src").resolve()))
    sys.path.insert(0, str((args.workspace / "scripts").resolve()))
    from drydistill.eval_score import batches, score_task, wiki_windows
    from score_sharded_olmo_qk import export, load_sharded, olmo_layer_rope, sha256

    def teacher_forced(model, ids):
        rows = [row for i, tokens in enumerate(ids) for row in wiki_windows(str(i), tokens, context=12)]
        return score_task(model, list(batches(rows, max_tokens=24)), chunk=16, fused=True)

    with tempfile.TemporaryDirectory(prefix="drydistill-gqa-") as temporary:
        folder = Path(temporary)
        results = [verify_case(folder / f"source-{i}", folder / f"overlay-{i}", args.devices, zeroed,
                               (export, load_sharded, olmo_layer_rope, teacher_forced))
                   for i, zeroed in enumerate((True, False))]
    body = {"kind": "synthetic 40-query / 8-KV two-device export/load and generation control",
            "source_config": {"layers": 4, "head_dim": 8, "query_heads": 40, "kv_heads": 8},
            "devices": args.devices, "frozen_scorer_sha256": sha256(args.workspace / "scripts/score_sharded_olmo_qk.py"),
            "cases": results}
    args.output.write_text(json.dumps(body, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", nargs=2, default=("cuda:0", "cuda:1"))
    run(parser.parse_args())
