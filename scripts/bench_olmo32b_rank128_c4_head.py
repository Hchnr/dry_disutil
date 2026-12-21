import fcntl
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from olmo32b_rare_output_witnesses import stored_head

ROOT = Path("/tmp/dry_disutil_20261218")
BASE = ROOT / "olmo32b/quartet_ffn_protection/vocab_branch_metric/context_metric_refit/rare_output_mass/anchored_logits"
MODELS = {"rank256_risk": BASE / "rank256_context_risk/rank256_risk",
          "rank128_stratified_c4_tail": BASE / "rank128_c4_train_tail/rank128_stratified_c4_tail"}
OUTPUT = ROOT / "rank128_c4_isolated_head_benchmark_gpu0.json"
SEED = 20261220
PAIRS = 64
WARMUP = 20


@torch.inference_mode()
def main():
    with (ROOT / "cuda0.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        device = torch.device("cuda:0")
        heads = {name: stored_head(path, device) for name, path in MODELS.items()}
        before, after = list(heads)
        assert heads[before].basis.shape == (256, 5120)
        assert heads[after].basis.shape == (128, 5120)
        assert heads[before].logical_rows.equal(heads[after].logical_rows)
        assert heads[before].weight.equal(heads[after].weight)
        assert heads[before].anchor_gains.equal(heads[after].anchor_gains)
        assert heads[before].ancestors.equal(heads[after].ancestors)
        rng = torch.Generator(device="cpu").manual_seed(SEED)
        resample = np.random.default_rng(SEED).integers(0, PAIRS, size=(10000, PAIRS))
        result = {
            "scope": "Isolated eager native AnchoredReadout. Both sealed physical heads simultaneously GPU resident. "
                     "Synthetic deterministic BF16 values shared by both arms. Timed range is GPU events around repeated "
                     "head calls, excluding all input creation, loads, warm-up, finite checks and post-processing. "
                     "No body per call, device-to-host logits, argmax, sampling or end-to-end inference included.",
            "gpu": torch.cuda.get_device_name(device), "gpu_index": device.index,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "warmup_pairs": WARMUP, "timed_pairs": PAIRS, "seed": SEED, "models": {}, "measurements": {},
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        }
        for name, head in heads.items():
            manifest = MODELS[name] / "vocab_branch.json"
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            meta = json.loads(manifest.read_text())
            shard = json.loads((MODELS[name] / "model.safetensors.index.json").read_text())["weight_map"]["lm_head.weight"]
            result["models"][name] = {
                "directory": str(MODELS[name]), "manifest_sha256": digest,
                "verified_head_sha256": meta["files"][shard],
                "verified_layout_sha256": meta["files"]["output_layout.safetensors"],
                "head_parameters": sum(p.numel() for p in head.parameters()),
                "physical_parameters": meta["physical_parameters"], "basis": list(head.basis.shape),
                "stored_head_shard_bytes": (MODELS[name] / shard).stat().st_size,
                "device_parameter_bytes": sum(p.numel() * p.element_size() for p in head.parameters()),
                "device_buffer_bytes": sum(b.numel() * b.element_size() for b in head.buffers()),
            }
        for batch, tokens, repeats in ((1,1,8), (4,1,8), (1,128,6), (4,128,4)):
            hidden = torch.randn(batch, tokens, 5120, generator=rng).to(torch.bfloat16).to(device)
            for head in heads.values():
                value = head(hidden)
                assert tuple(value.shape) == (batch, tokens, 100278)
                assert value.dtype == torch.bfloat16
                assert value.isfinite().all()
                del value
            for i in range(WARMUP):
                order = (before,after) if i % 2 == 0 else (after,before)
                for name in order:
                    heads[name](hidden)
            torch.cuda.synchronize()
            start, finish = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            by_role = dict.fromkeys(heads, None)
            for name in by_role:
                by_role[name] = []
            for i in range(PAIRS):
                order = (before,after) if i % 2 == 0 else (after,before)
                for name in order:
                    start.record()
                    for _ in range(repeats):
                        heads[name](hidden)
                    finish.record()
                    finish.synchronize()
                    by_role[name].append(1000 * start.elapsed_time(finish) / repeats)
            first, second = [np.asarray(by_role[name]) for name in (before,after)]
            differences = 100 * (second / first - 1)
            paired = np.median(differences[resample], axis=1)
            summary = {
                "layout": list(hidden.stride()), "output_shape": [batch,tokens,100278],
                "finite_bf16_both": True, "calls_per_timing": repeats,
                "arm_median_us": {name: statistics.median(v) for name,v in by_role.items()},
                "arm_p10_p90_us": {name: np.percentile(v,[10,90]).tolist() for name,v in by_role.items()},
                "rank128_vs_rank256_paired_median_pct": float(np.median(differences)),
                "paired_median_95_percent_interval_pct": np.percentile(paired,[2.5,97.5]).tolist(),
                "raw_us_per_call_by_pair": by_role
            }
            key = f"batch{batch}_positions{tokens}"
            result["measurements"][key] = summary
            print(key, {k:v for k,v in summary.items() if k != "raw_us_per_call_by_pair"}, flush=True)
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
