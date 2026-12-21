"""Check the published readout's cached-replay logits by BF16 bit pattern."""

import argparse
import time
from pathlib import Path

import torch

from scripts import olmo3_native_margin_fit as repair
from scripts import olmo3_trajectory_consolidation as prior
from scripts.ifeval_run import sha, write_json


def audit(device, output):
    protocol = prior.pinned(repair.VERIFIED)
    if not protocol["reload_b4_pass"]:
        raise ValueError("The physical checkpoint is missing its full-model margin check")
    older = prior.freeze()
    receipt = repair.REPORT / f"{repair.ROLE}.json"
    model = prior.model(older | {"models": {repair.ROLE: prior.READ(receipt)}}, repair.ROLE, device)[0]
    ids = torch.tensor(older["edited"], device=device)
    since = time.monotonic()
    steps, _, _, used = repair.capture(model, older, ids)
    capture_seconds = time.monotonic() - since
    counts = []
    with torch.inference_mode():
        start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for step in steps:
            current = model.lm_head(step.hidden)
            reference = step.loaded_logits
            counts.append(((current.view(torch.int16) != reference.view(torch.int16)).sum(),
                           (current != reference).sum()))
        finish.record()
        finish.synchronize()
        differences = torch.stack([torch.stack(pair) for pair in counts]).cpu()
    sources = (Path(__file__), repair.VERIFIED, receipt, prior.LOCK)
    data = {"pins": {str(path): sha(path) for path in sources}, "gpu": device.index,
            "calls": len(steps), "logit_bits_compared_as_bf16_words": sum(step.loaded_logits.numel() for step in steps),
            "different_words": int(differences[:, 0].sum()), "different_values": int(differences[:, 1].sum()),
            "calls_with_different_words": int((differences[:, 0] != 0).sum()),
            "full_model_capture_wall_seconds": capture_seconds, "cached_readout_and_compare_cuda_ms": start.elapsed_time(finish),
            "full_model_forward_calls": sum(batch["forward_calls"] for batch in used)}
    write_json(output, data)
    print(data, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=3)
    args = parser.parse_args()
    result = repair.REPORT / "native_head_bit_parity.json"
    if result.exists():
        print(prior.pinned(result), flush=True)
    else:
        with prior.gpu_lease(args.gpu) as device:
            audit(device, result)
