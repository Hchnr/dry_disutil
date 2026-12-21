"""Measure the independently registered mask-only checkpoint through native decoding."""

import argparse
import hashlib
import statistics
from contextlib import ExitStack
from pathlib import Path

import torch
from bench_olmo_bpe_native import gpu_snapshot, measure
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import normalized_inputs, source_plan
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

ROOT = Path("reports/query_compact/olmo3_bpe_vocab_body_channel_swaps/wiki40b_mask_only")
ARMS = ("teacher", "ascii")


@torch.inference_mode()
def run(device_name):
    path = ROOT / "plan.json"
    protocol = source_plan(path)
    out = ROOT / "native_device_pairs.json"
    if out.exists():
        raise FileExistsError(out)
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    resident, models, tokenizers = {}, {}, {}
    initial = gpu_snapshot(device)
    for name in ARMS:
        spec = protocol["models"][name]
        directory = Path(spec["path"])
        if any(file_hash(directory / f) != digest for f, digest in spec["files"].items()):
            raise ValueError(f"The registered benchmark checkpoint changed: {name}")
        before = torch.cuda.memory_allocated(device)
        models[name] = load_checkpoint(directory, device)
        torch.cuda.synchronize(device)
        resident[name] = torch.cuda.memory_allocated(device) - before
        if sum(weight.numel() for weight in models[name].parameters()) != spec["parameters"]:
            raise ValueError("Physical parameters differ from the registered model")
        if name == "ascii":
            tokenizers[name] = VisibleBPE.from_pretrained(directory)
        else:
            tokenizers[name] = Tokenizer.from_file(str(directory / "tokenizer.json"))
    matches = []
    with ExitStack() as stack:
        for model in models.values():
            stack.enter_context(olmo_layer_rope(model, enabled=True))
        for step, locale in enumerate(("en", "ar", "ja", "zh")):
            doc, text = next((key, value) for key, value in
                             normalized_inputs(Path(protocol["corpora"][locale]["path"]), 2048).items()
                             if len(value.encode()) >= 1024)
            ids = {name: tok.encode(text, add_special_tokens=False).ids for name, tok in tokenizers.items()}
            if any(tok.decode(ids[name], skip_special_tokens=False) != text for name, tok in tokenizers.items()):
                raise ValueError("The two models did not accept the same original prompt bytes")
            rows = []
            for repeat in range(5):
                order = ARMS if (repeat + step) % 2 == 0 else ARMS[::-1]
                sample = {name: measure(models[name], tokenizers[name], text, ids[name], device) for name in order}
                if repeat:
                    rows.append(sample | {"order": order})
            matches.append({"locale": locale, "document": doc, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                            "prompt_tokens": {name: len(seq) for name, seq in ids.items()}, "pairs": rows})
    metrics = ("first_token_request_wall_ms", "decode_wall_ms_per_step", "scratch_peak_bytes")
    flat = [pair for group in matches for pair in group["pairs"]]
    summary = {name: {k: statistics.median(pair[name][k] for pair in flat) for k in metrics} for name in ARMS}
    paired = {k: statistics.median(100 * (sample["ascii"][k] / sample["teacher"][k] - 1) for sample in flat)
              for k in metrics}
    dump(out, {"plan_sha256": file_hash(path), "native_measure_source_sha256": file_hash(Path("scripts/bench_olmo_bpe_native.py")),
               "device": device_name, "initial_gpu": initial, "final_gpu": gpu_snapshot(device),
               "resident_allocated_bytes": resident, "median": summary, "paired_relative_percent": paired,
               "audit_only_native_fixed_decode": {"batch": 1, "measured_pairs": len(flat), "warmups_per_prompt": 1},
               "records": matches})
    print(summary, paired, resident, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args().device)
