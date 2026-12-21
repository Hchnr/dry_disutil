"""Audit a near-tied cross-backend first-token canary before native rollouts."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.olmo_decode import Decoder
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_answer_boundary as trial
from scripts.ifeval_run import sha, verify, write_json

LOCK = trial.REPORT / "preflight_recovery.json"


def freeze():
    plan = trial.freeze()
    if LOCK.exists():
        p = trial.read(LOCK)
        for filename, digest in p["sources"].items():
            verify(Path(filename), digest)
        return plan, p
    p = {
        "sources": {str(path): sha(path) for path in (Path(__file__), trial.LOCK)},
        "trigger": "Fixed fusion independent run exited before generation when SDPA and native Flash "
                   "differed on greedy choice at the arbitrary 48-token canary. Retain the original "
                   "native generation and enforce both Flash/SDPA error and tight, measured logit ties "
                   "on disagreeing decisions, then require exact top-1 on a common fitting canary.",
        "maximum_cross_winner_gap": 0.125,
        "prefix": plan["splits"]["fit"][0]["input"][:48],
    }
    write_json(LOCK, p)
    return plan, p


@torch.inference_mode()
def disagreement(decoder, prefix):
    ids = torch.tensor([prefix], device=decoder.device)
    with olmo_layer_rope(decoder.model, enabled=decoder.layer_rope):
        a = decoder.model(ids, use_cache=False, logits_to_keep=1).logits[0, 0].float()
        b = decoder.prefill([prefix], [0])[0].float()
        chosen = int(b.argmax())
        c = decoder.model(torch.cat((ids, ids.new_tensor([[chosen]])), dim=1),
                          use_cache=False, logits_to_keep=1).logits[0, 0].float()
        d = decoder.forward(ids.new_tensor([[chosen]]), decoder.slots[:1],
                            torch.tensor([len(prefix)], device=decoder.device, dtype=torch.int32))[0].float()
    details = []
    for left, right in ((a, b), (c, d)):
        old, new = int(left.argmax()), int(right.argmax())
        details.append({"sdpa_token": old, "flash_token": new, "sdpa_gap": float(left[old] - left[new]),
                        "flash_gap": float(right[new] - right[old])})
    return details


def run(role, device):
    _, plan = freeze()

    class RecheckedDecoder(Decoder):
        def verify(self, example):
            result = super().verify(example)
            if all(result["top1"]):
                return result
            gaps = disagreement(self, example)
            print(role, "mismatched canary", result, gaps, flush=True)
            if any(max(x["sdpa_gap"], x["flash_gap"]) > plan["maximum_cross_winner_gap"] for x in gaps):
                raise ValueError("The backend divergence extends beyond the locked near-tie band")
            control = super().verify(plan["prefix"])
            if not all(control["top1"]):
                raise ValueError("Common fitting canary did not agree")
            return control | {"original_canary": result, "original_canary_logit_gaps": gaps,
                              "preflight_recovery_sha256": sha(LOCK)}

    with patch.object(trial, "Decoder", RecheckedDecoder):
        trial.run(role, "independent", device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=trial.BASELINES + trial.VARIANTS)
    cli.add_argument("device")
    args = cli.parse_args()
    run(args.role, args.device)
