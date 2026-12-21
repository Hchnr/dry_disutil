"""Time the validated legacy fusion and its Code teacher under the same native decoder."""

import argparse
from pathlib import Path

import numpy as np
import torch
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import bench_fused_qk_ffn_native as native
from scripts import eval_native_fusion_trajectories as study
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = study.REPORT / "native_runtime"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "paired.json"
TEACHER = Path("data/models/olmo-code")
MODELS = {"teacher": TEACHER, "student": study.MODELS["lift_legacy"]}
ROUNDS = 12


def freeze():
    preregistered, prompts = native.freeze()
    receipt = study.REPORT / "lift_legacy.json"
    manifest = TEACHER / "source.json"
    legacy = study.WORK / "lift_legacy"
    before = read_json(receipt)
    hashes = {
        "teacher": {x["path"]: x["lfs"]["oid"] for x in read_json(manifest)["entries"]
                    if x["path"].endswith(".safetensors")},
        "student": {"model.safetensors": before["weights_sha256"]},
    }
    files = (Path(__file__), receipt, manifest, native.LOCK, Path(native.__file__), legacy / "formal.done.json")
    verify(legacy / "formal.jsonl", read_json(legacy / "formal.done.json")["sha256"])
    verify(study.LOCK, before["protocol_sha256"])
    for role, model in MODELS.items():
        hashes[role] |= {name: sha(model / name) for name in ("config.json", "tokenizer.json")}
    if hashes["teacher"]["tokenizer.json"] != hashes["student"]["tokenizer.json"]:
        raise ValueError("The stock fusion benchmark requires the same tokenizer")
    plan = {"sources": {str(p): sha(p) for p in files}, "prefixes": preregistered["prefixes"],
            "models": {k: str(v) for k, v in MODELS.items()}, "checkpoints": hashes, "cache": preregistered["cache"],
            "parameters": study.PARAMETERS, "rounds": ROUNDS, "steps": native.STEPS, "batch": 1,
            "execution": "Both stock-sized checkpoints share the same stock BF16 Flash decoder and CUDA graph. "
                         "Both resident during interleaved paired timing; load and capture are outside wall time. "
                         "Reuse the frozen C4 and PG19 text continuations verbatim. Different learned weights may "
                         "yield different logits between models; independent repeatability within each is checked."}
    return native.seal(LOCK, plan), prompts


def summarize(values):
    rng = np.random.default_rng(20261219)
    idx = rng.integers(len(values), size=(10_000, len(values)))
    metrics = {}
    for key in ("first_token_ms", "decode_wall_ms_per_step", "request_ms", "request_cuda_ms", "peak_allocated_bytes"):
        teacher, student = [np.array([a[role][key] for a in values]) for role in MODELS]
        median = np.median
        samples = 100 * (median(student[idx], axis=1) / median(teacher[idx], axis=1) - 1)
        metrics[key] = {"teacher": float(median(teacher)), "student": float(median(student)),
                        "change_percent": float(100 * (median(student) / median(teacher) - 1)),
                        "paired_95_percent": np.quantile(samples, [.025, .975]).tolist()}
    return metrics


@torch.inference_mode()
def run(device):
    device = torch.device(device)
    plan, prompts = freeze()
    if OUT.exists():
        verify(LOCK, read_json(OUT)["protocol_sha256"])
        return
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    nets, dec, memory, validity = {}, {}, {}, {}
    initial = gpu_snapshot(device)
    with decoder_layer_rope():
        for role, model in MODELS.items():
            for name, digest in plan["checkpoints"][role].items():
                verify(model / name, digest)
            before = torch.cuda.memory_allocated(device)
            nets[role] = load_checkpoint(model, device)
            params = sum(p.numel() for p in nets[role].parameters())
            if params != plan["parameters"] or nets[role].dtype != torch.bfloat16:
                raise ValueError("Stock-size persisted BF16 model did not load")
            resident = torch.cuda.memory_allocated(device) - before
            dec[role] = Decoder(nets[role], batch=1, context=plan["cache"])
            memory[role] = {"model_allocated_bytes": resident,
                            "decoder_allocated_bytes": torch.cuda.memory_allocated(device) - before - resident,
                            "weight_file_bytes": sum((model / n).stat().st_size for n in plan["checkpoints"][role]
                                                     if n.endswith(".safetensors"))}
            validity[role] = {}
            for name, (prefix, suffix) in prompts.items():
                first, free = native.audit(dec[role], prefix, suffix)
                again, repeats = native.audit(dec[role], prefix, suffix)
                if not torch.equal(first, again) or free != repeats:
                    raise ValueError("Native stock decoder failed repeated exactness")
                validity[role][name] = {"forced_logit_vectors": first.shape[0], "free_ids": len(free)}
        traces = {name: [] for name in prompts}
        for turn in range(ROUNDS):
            order = list(MODELS) if turn % 2 == 0 else list(reversed(MODELS))
            for name, (prefix, suffix) in prompts.items():
                traces[name].append({role: native.measure(dec[role], prefix, suffix) for role in order})
        summary = {name: summarize(records) for name, records in traces.items()}
    write_json(OUT, {"protocol_sha256": sha(LOCK), "warm_path_repeatability": validity, "models": memory,
                         "gpu_before": initial, "gpu_after": gpu_snapshot(device), "rounds": traces, "summary": summary})
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6")
    run(parser.parse_args().device)
