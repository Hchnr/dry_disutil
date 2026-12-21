"""Run a self-contained OLMo checkpoint with a model-visible BPE vocabulary."""

import argparse
from pathlib import Path

import torch
from compression_nll import load_checkpoint

from drydistill.bpe_visibility import VisibleBPE
from drydistill.olmo_rope import olmo_layer_rope


@torch.inference_mode()
def run(path, prompt, count, device):
    tokenizer = VisibleBPE.from_pretrained(path)
    model = load_checkpoint(path, device)
    config = model.config
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("The visible BPE vocabulary and model output vocabulary disagree")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not prompt_ids or count <= 0 or len(prompt_ids) + count > config.max_position_embeddings:
        raise ValueError("Supply a nonempty prompt and a positive continuation length that fits the model")
    ids = torch.tensor([prompt_ids], device=device)
    with olmo_layer_rope(model):
        generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=count,
                                   do_sample=False, eos_token_id=config.eos_token_id, pad_token_id=config.pad_token_id)
    return tokenizer.decode(generated[0, ids.shape[-1]:].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(run(args.checkpoint, args.prompt, args.max_new_tokens, args.device))
