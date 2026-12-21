"""Compare native BF16 prefill and cached decode on fixed synthetic token IDs."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from olmo2_plane_validation import load_checkpoint

from drydistill.eval_data import sha256
from drydistill.single_probe import dump


@torch.inference_mode()
def timed(model, prompt, suffix):
    start, filled, decoded = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    start.record()
    output = model(prompt, use_cache=True, logits_to_keep=1)
    filled.record()
    for token in suffix.split(1, dim=1):
        output = model(token, use_cache=True, past_key_values=output.past_key_values, logits_to_keep=1)
    decoded.record()
    decoded.synchronize()
    return {"prefill_ms": start.elapsed_time(filled), "decode_ms_per_token": filled.elapsed_time(decoded) / suffix.shape[1]}


def run(args):
    plan = json.loads(args.plan.read_text())
    profile = plan["profiling"]
    checkpoints = {label: Path(plan[key]) for label, key in (("product_rank16", "base"), ("bounded_axes", "candidate"))}
    models = {label: load_checkpoint(path, args.device) for label, path in checkpoints.items()}
    vocab = models["product_rank16"].config.vocab_size
    if any(model.config.vocab_size != vocab for model in models.values()):
        raise ValueError("Models do not share a vocabulary")
    generator = torch.Generator().manual_seed(profile["seed"])
    seq = torch.randint(vocab, (profile["batch"], profile["context"] + profile["decode_steps"]), generator=generator)
    prompt, suffix = seq.to(args.device).split((profile["context"], profile["decode_steps"]), dim=1)
    observations = {name: [] for name in models}
    with torch.cuda.device(args.device):
        for i in range(profile["warmups"] + profile["repeats"]):
            order = list(models) if i % 2 == 0 else list(reversed(models))
            for name in order:
                torch.cuda.synchronize()
                result = timed(models[name], prompt, suffix)
                if i >= profile["warmups"]:
                    observations[name].append(result)
    medians = {label: {name: statistics.median(row[name] for row in values) for name in values[0]}
               for label, values in observations.items()}
    dump(args.output, {**profile, "device": torch.cuda.get_device_name(args.device), "dtype": "bfloat16",
         "input": "synthetic seeded uniform token IDs, fixed continuations", "plan_sha256": sha256(args.plan),
         "checkpoints": {name: sha256(path / "mapping.json") for name, path in checkpoints.items()},
         "measurements": observations, "medians": medians})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo2_bounded_axes/plan.json"))
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
