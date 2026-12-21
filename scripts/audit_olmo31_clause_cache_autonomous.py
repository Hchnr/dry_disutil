"""Replay a matched prefill cache without forcing any output tokens."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_clause_cache_factor as factor
from scripts.ifeval_run import sha, verify, write_json

REPORT = factor.REPORT / "unseeded_cache"
WORK = factor.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
READ = factor.READ
ARMS = ("original", "neutral", "all", "changed_words")


def freeze():
    p, q = factor.freeze()
    docs = (Path(__file__), factor.LOCK, factor.shared.ROWS)
    plan = {"pins": {str(f): sha(f) for f in docs}, "prefix_tokens": q["prefix_tokens"], "shape": q["shape"],
            "arms": list(ARMS),
            "scope": "All arms compute the last real prompt token with the same native one-token graph. "
                     "K/V are exchanged before this token, using the exact preceding input coordinates. "
                     "No generated token is supplied or forced. Whole-cache exchange must reproduce "
                     "the neutral prompt's generated token list."}
    if LOCK.exists():
        if READ(LOCK) != plan:
            raise ValueError("The autonomous context comparison was already frozen")
    else:
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return p, plan


class AutonomousPromptCache(factor.PromptCacheSplice):
    def __init__(self, model, rows, prefix_tokens, **kwargs):
        shortened = [
            q | {"case": q["case"] | {"input_ids": q["case"]["input_ids"][:-1]},
                 "neutral": q["neutral"] | {"input_ids": q["neutral"]["input_ids"][:-1]}}
            for q in rows
        ]
        if any(q["case"]["input_ids"][-1] != q["neutral"]["input_ids"][-1] for q in rows):
            raise ValueError("Arms must execute the same native last input token")
        super().__init__(model, shortened, prefix_tokens, low_layers=16, **kwargs)

    def prefill(self, seq, slots):
        super().prefill([q[:-1] for q in seq], slots)
        tokens, positions = [0]*self.batch, [0]*self.batch
        for q, slot in zip(seq, slots, strict=True):
            tokens[slot], positions[slot] = q[-1], len(q)-1
        FixedShapeDecoder.step(self, tokens, positions)
        return self.decode_logits[slots].clone()


@torch.inference_mode()
def run(parent, p, cohorts, device):
    spec = parent["fixed"][factor.shared.state.ROLE]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    model = factor.shared.state.ladder.ORACLE.BASE.common.load_model(root, device)
    rows = READ(factor.shared.ROWS)
    batch = parent["batch"]
    for cohort in cohorts:
        receipt = REPORT / f"{cohort}.json"
        if receipt.exists():
            saved = READ(receipt)
            verify(LOCK, saved["protocol_sha256"])
            for item in saved["arms"].values():
                verify(item["raw"], item["raw_sha256"])
            continue
        s = p["shape"][cohort]
        config = {"batch": batch, "stops": parent["stops"], "limits": {"code_closed": s["cap"]}}
        outcomes = {}
        with decoder_layer_rope():
            native = AutonomousPromptCache(model, rows[cohort], p["prefix_tokens"], batch=batch,
                                           physical_batch=batch, context=s["context"], max_prompt=s["prompt_width"])
            for arm in p["arms"]:
                native.arm = arm
                native.energy.zero_()
                native.changed_values = 0
                replay = factor.shared.state.ladder.PAIR.REPLAY
                with patch.object(replay, "make_splice", lambda *_: Splice()):
                    raw = replay.release(native, tok, rows[cohort], "code_closed", config)
                if any(r["applied"] for r in raw.values()):
                    raise ValueError("Autonomous replay contained forced output tokens")
                path = WORK / f"{cohort}_{arm}.json"
                factor.shared.state.ladder.PAIR.SAVE(path, raw)
                outcomes[arm] = {"raw": str(path), "raw_sha256": sha(path),
                                 "changed_cache_values": native.changed_values,
                                 "executed": sum(q["correct"] for q in raw.values()),
                                 "strict": sum(q["strict"] for q in raw.values())}
                print(cohort, arm, outcomes[arm]["executed"], outcomes[arm]["strict"], len(raw), flush=True)
        neutral, all_cache = (READ(outcomes[a]["raw"]) for a in ("neutral", "all"))
        if set(neutral) != set(all_cache) or any(
            any(neutral[k][f] != all_cache[k][f] for f in ("tokens", "correct", "finish")) for k in neutral
        ):
            raise ValueError("Autonomous whole-cache replay failed exact qualification")
        write_json(receipt, {"protocol_sha256": sha(LOCK), "arms": outcomes,
                             "whole_cache_reproduces_native_ids": len(neutral)})


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cohort", nargs="+", choices=(factor.shared.DEVELOPMENT, factor.shared.HELD))
    arg.add_argument("--gpu", type=int, required=True)
    args = arg.parse_args()
    parent, protocol = freeze()
    graph_lease = factor.shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
    with graph_lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(parent, protocol, args.cohort, device)
