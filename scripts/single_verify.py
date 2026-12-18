"""Verify exported M2-S checkpoints and reproduce the diagnostic trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer

from drydistill.single_export import file_hash
from drydistill.single_probe import dump, inputs


@torch.inference_mode()
def check(args):
    cfg = json.loads(args.config.read_text())
    folder = args.artifacts
    model_dir = Path(cfg["models"]["qwen"]["path"])
    src = json.loads((model_dir / "config.json").read_text())
    m, d, n = src["intermediate_size"], src["hidden_size"], src["num_hidden_layers"]
    source_params = 0
    from safetensors import safe_open

    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        for key in f.keys():
            source_params += int(np.prod(f.get_slice(key).get_shape()))
    summary = json.loads((args.results / "export-all.json").read_text())
    valid = {}
    for tag, info in summary["students"].items():
        path = folder / tag
        manifest = json.loads((path / "mapping.json").read_text())
        assert manifest["model_sha256"] == info["model_sha256"]
        assert file_hash(path / "model.safetensors") == info["model_sha256"]
        width = manifest["width"]
        assert info["parameters"] == source_params - n * 3 * d * (m - width)
        assert len(manifest["layers_zero_based"]) == n
        for layer in manifest["layers_zero_based"].values():
            if "keep" in layer:
                keep = layer["keep"]
                assert len(keep) == len(set(keep)) == width
                assert min(keep) >= 0 and max(keep) < m
                if "src" in layer:
                    remove, dest = layer["src"], layer["dst"]
                    assert set(remove) == set(range(m)).difference(keep)
                    assert set(dest).issubset(keep)
                    assert len(remove) == len(set(dest)) == len(dest) == len(layer["coeff"]) == m - width
                    assert np.isfinite(layer["coeff"]).all()
            else:
                assert len(layer["clusters"]) == m and set(layer["clusters"]) == set(range(width))
        valid[tag] = {"parameters": info["parameters"], "hash_verified": True}
    # The full student should duplicate exactly the depth experiment's all-layer case.
    path = folder / f'{cfg["main_width"]}_weight_weight'
    net = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .to(args.device)
    )
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    ids, digest = inputs(cfg, tok, "validation", args.device)
    assert digest == summary["validation_sha256"]
    nll = []
    for x in ids.split(2):
        logits = net.model(input_ids=x, use_cache=False).last_hidden_state
        scores = net.lm_head(logits[:, :-1])
        ce = torch.nn.functional.cross_entropy(
            scores.transpose(1, 2).float(), x[:, 1:], reduction="none"
        )
        nll.extend(ce.mean(1).tolist())
    ref = np.array(summary["depth"]["all"]["doc_nll"])
    np.testing.assert_allclose(nll, ref, atol=1e-5, rtol=1e-5)
    print("verified", len(valid), "checkpoints; full depth PPL", np.exp(np.mean(nll)))
    dump(
        args.results / "verify.json",
        {
            "source_parameters": source_params,
            "students": valid,
            "full_depth_max_nll_error": float(abs(nll - ref).max()),
            "full_depth_ppl": float(np.exp(np.mean(nll))),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/s"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/s"))
    parser.add_argument("--config", type=Path, default=Path("configs/single.json"))
    parser.add_argument("--device", default="cuda")
    check(parser.parse_args())
