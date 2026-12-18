"""Compare full-prefix and cached execution on a fixed set of diagnostic prompts."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
import torch
from transformers import AutoModelForCausalLM

from drydistill.generation import load_rows, prompt, source_path
from drydistill.olmo_decode import Decoder


def compare(a, b):
    return {
        "relative": float((a - b).norm() / a.norm()),
        "top1": bool(a.argmax() == b.argmax()),
        "argmax_a": int(a.argmax()),
        "argmax_b": int(b.argmax()),
    }


@torch.inference_mode()
def run(name, device):
    torch.cuda.set_device(device)
    torch.set_num_threads(6)
    cfg = json.loads(Path("configs/generation.json").read_text())
    tok = Tokenizer.from_file(cfg["tokenizer"])
    model = (
        AutoModelForCausalLM.from_pretrained(
            source_path(name), local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .to(device)
    )
    decoder = Decoder(model, batch=1, context=cfg["cache_length"], graph=False)
    prompts = [
        (r["id"], tok.encode(prompt(r, cfg)[0], add_special_tokens=False).ids)
        for task in ["gsm_diag", "mbpp_diag"]
        for r in load_rows(task)[:8]
    ]
    prompts.insert(0, ("common_prefix", prompts[0][1][:40]))
    details = []
    for rid, seq in prompts:
        ids = torch.tensor([seq], device=device)
        a = model(ids, use_cache=True, logits_to_keep=1)
        b = decoder.prefill([seq], [0])[0].float()
        step = b.argmax().reshape(1, 1)
        full = torch.cat([ids, step], dim=1)
        c = model(full, use_cache=False, logits_to_keep=1).logits[0, 0].float()
        e = (
            model(step, past_key_values=a.past_key_values, use_cache=True, logits_to_keep=1)
            .logits[0, 0]
            .float()
        )
        offset = torch.tensor([len(seq)], device=device, dtype=torch.int32)
        d = decoder.forward(step, decoder.slots[:1], offset)[0].float()
        fast_full = decoder.prefill([full[0].tolist()], [0])[0].float()
        row = dict(
            id=rid,
            prefill=compare(a.logits[0, 0].float(), b),
            full_vs_fast=compare(c, d),
            full_vs_sdpa_cached=compare(c, e),
            sdpa_cached_vs_fast=compare(e, d),
            fast_full_vs_fast=compare(fast_full, d),
            full_vs_fast_full=compare(c, fast_full),
        )
        details.append(row)
        print(
            name,
            rid,
            *(
                f"{key}={info['relative']:.4f}/{int(info['top1'])}"
                for key, info in row.items()
                if key != "id"
            ),
            flush=True,
        )
    folder = Path("reports/f/decode")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    for name in args.names:
        run(name, args.device)
