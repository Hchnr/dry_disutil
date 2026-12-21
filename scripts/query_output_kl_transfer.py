"""Check if exact calibration loss reductions transfer across training passages and positions."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from query_body_fisher import load_masks
from query_output_kl_swaps import projection_gates
from report_query_frontier import save
from safetensors.torch import load_file
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.olmo_rope import olmo_layer_rope

COHORTS = ((0, 0, 512), (1, 0, 512), (2, 0, 512), (0, 0, 2048), (1, 0, 2048), (0, 1536, 512), (1, 1536, 512))
QUERY_COUNT = 128


def mask_for(checkpoint, base):
    config = json.loads((checkpoint / "config.json").read_text())
    dense = load_masks(config, base)
    planes = (dense & ~base).any(dim=(1, 3))
    if not torch.equal(dense, base | planes[:, None, :, None, :]):
        raise ValueError("Checkpoint mask is incompatible with the dense gate intervention")
    return planes


@torch.inference_mode()
def run(args):
    corpus = args.calibration / "wiki_train.jsonl"
    manifest = json.loads((args.calibration / "manifest.json").read_text())
    if sha256(corpus) != manifest["wiki_train"]["sha256"]:
        raise ValueError("Frozen training corpus changed")
    base = load_file(args.gain_scores)["base"]
    names = ("anchor", "guard")
    checkpoints = (args.anchor, args.guard)
    masks = [mask_for(checkpoint, base) for checkpoint in checkpoints]
    costs = (~base).sum(dim=(1, 3))
    if (masks[0] * costs).sum() != (masks[1] * costs).sum():
        raise ValueError("The two checkpoints must retain the same row budget")
    model = load_checkpoint(args.teacher, args.device)
    if model.dtype != torch.bfloat16:
        raise ValueError("Expected BF16")
    tokenizer = Tokenizer.from_file(str(args.teacher / "tokenizer.json"))
    docs = list(islice(read_jsonl(corpus), 3))
    ids = [tokenizer.encode(doc["text"], add_special_tokens=False).ids for doc in docs]
    gates = (~torch.stack(masks)).float().to(model.device)
    rows = []
    with olmo_layer_rope(model):
        for index, start, length in COHORTS:
            sequence = ids[index][start:start+length+1]
            if len(sequence) != length+1:
                raise ValueError("Diagnostic cohort has fewer tokens than expected")
            tokens = torch.tensor([sequence[:-1]], device=model.device)
            positions = torch.arange(start, start+length, device=model.device)[None]
            labels = torch.tensor(sequence[-QUERY_COUNT:], device=model.device)
            target = model(tokens, position_ids=positions, use_cache=False,
                           logits_to_keep=QUERY_COUNT).logits.float().log_softmax(-1)
            with projection_gates(model, base, gates):
                logits = model(tokens.expand(len(names), -1), position_ids=positions, use_cache=False,
                               logits_to_keep=QUERY_COUNT).logits
            log_probability = logits.float().log_softmax(-1)
            differences = target - log_probability
            losses = (target.exp() * differences).sum(-1).cpu()
            nll_difference = differences.gather(-1, labels[None, :, None].expand(len(names), -1, -1)).squeeze(-1).cpu()
            scoring_ids = hashlib.sha256(json.dumps(sequence[-QUERY_COUNT-1:], separators=(",", ":")).encode())
            for name, checkpoint, kl, nll in zip(names, checkpoints, losses, nll_difference, strict=True):
                rows.append({
                    "document": docs[index]["id"], "start_token": start, "input_tokens": length,
                    "scored_queries": QUERY_COUNT, "scoring_tokens_sha256": scoring_ids.hexdigest(),
                    "scoring_slice_used_for_fit": index == 0 and start == 0 and length == 512, "candidate": name,
                    "checkpoint_mapping_sha256": sha256(checkpoint / "mapping.json"),
                    "mean_kl": float(kl.mean()), "worst_quartile_mean_kl": float(kl.topk(QUERY_COUNT // 4).values.mean()),
                    "mean_nll_increase": float(nll.mean()), "corpus_sha256": manifest["wiki_train"]["sha256"],
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("data/models/olmo-base"))
    parser.add_argument("--calibration", type=Path, default=Path("data/eval"))
    parser.add_argument("--gain-scores", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--guard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:3")
    run(parser.parse_args())
