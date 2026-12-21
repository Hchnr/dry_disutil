"""Factor the native prompt effect into changed-word and shared-context K/V."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_shared_clause_residual as shared
from scripts.ifeval_run import sha, verify, write_json

REPORT = shared.REPORT / "prefill_cache"
WORK = shared.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ARMS = ("original", "neutral", "all", "changed_words", "shared_suffix", "early_layers", "late_layers")
READ = shared.READ


def freeze():
    parent, prior = shared.freeze()
    files = (Path(__file__), shared.LOCK, shared.ROWS, shared.state.clause.LOCK)
    p = {"pins": {str(f): sha(f) for f in files}, "arm_order": list(ARMS), "low_layers": 16,
         "prefix_tokens": READ(shared.state.clause.LOCK)["prefix_tokens"], "shape": prior["shape"],
         "scope": "Keep the recipient prompt and exact forced declaration. Swap K/V only after the prefill "
                  "had produced the first forced output. For each arm use either the whole neutral-context "
                  "cache or its declared position/layer block. Unselected valid entries come from the original "
                  "prefill. Direct neutral prefill and whole-cache replay must agree on every emitted token."}
    if LOCK.exists() and READ(LOCK) != p:
        raise ValueError("The K/V factorization changed after locking")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, p)
    return parent, p


class PromptCacheSplice(SpliceDecoder):
    """Replay a chosen natural prefill K/V block on the same native graph."""

    def __init__(self, model, rows, prefix_tokens, low_layers, **kwargs):
        super().__init__(model, **kwargs)
        self.donors = {tuple(q["case"]["input_ids"]): q["neutral"]["input_ids"] for q in rows}
        self.prefix_tokens = prefix_tokens
        self.low_layers = low_layers
        self.arm = "original"
        self.energy = torch.zeros((len(self.cache), 2), dtype=torch.float64, device=self.device)
        self.changed_values = 0

    def select(self, depth, length):
        k = self.prefix_tokens
        return {
            "all": (0, length),
            "changed_words": (0, k),
            "shared_suffix": (k, length),
            "early_layers": (0, length) if depth < self.low_layers else (0, 0),
            "late_layers": (0, length) if depth >= self.low_layers else (0, 0),
        }[self.arm]

    def prefill(self, seq, slots):
        if self.arm == "neutral":
            return super().prefill([self.donors[tuple(q)] for q in seq], slots)
        scores = super().prefill(seq, slots)
        if self.arm == "original":
            return scores

        width = max(map(len, seq))
        where = torch.tensor(slots, dtype=torch.long, device=self.device)
        before = [kv[:, :, :width].index_select(1, where) for kv in self.cache]
        FixedShapeDecoder.prefill(self, [self.donors[tuple(q)] for q in seq], slots)
        for layer, (old, live) in enumerate(zip(before, self.cache, strict=True)):
            for j, (q, slot) in enumerate(zip(seq, slots, strict=True)):
                length = len(q)
                start, stop = self.select(layer, length)
                current = live[:, slot]
                source = old[:, j]
                if stop > start:
                    touched = current[:, start:stop]
                    difference = touched.float() - source[:, start:stop].float()
                    self.energy[layer] += difference.square().sum((1, 2, 3), dtype=torch.float64)
                    self.changed_values += int((difference != 0).sum())
                current[:, :start].copy_(source[:, :start])
                current[:, stop:length].copy_(source[:, stop:length])
        return scores


@torch.inference_mode()
def run(parent, p, cohorts, device):
    spec = parent["fixed"][shared.state.ROLE]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    model = shared.state.ladder.ORACLE.BASE.common.load_model(root, device)
    rows = READ(shared.ROWS)
    batch = parent["batch"]
    for cohort in cohorts:
        receipt = REPORT / f"{cohort}.json"
        if receipt.exists():
            data = READ(receipt)
            verify(LOCK, data["protocol_sha256"])
            for arm in data["arms"].values():
                verify(arm["raw"], arm["raw_sha256"])
            continue
        s = p["shape"][cohort]
        config = {"batch": batch, "stops": parent["stops"], "limits": {"code_closed": s["cap"]}}
        arms = {}
        with decoder_layer_rope():
            native = PromptCacheSplice(model, rows[cohort], p["prefix_tokens"], p["low_layers"], batch=batch,
                                       physical_batch=batch, context=s["context"], max_prompt=s["prompt_width"])
            for arm in p["arm_order"]:
                native.arm = arm
                native.energy.zero_()
                native.changed_values = 0
                raw, outcomes = shared.apply(native, tok, rows[cohort], None, config)
                path = WORK / f"{cohort}_{arm}.json"
                shared.state.ladder.PAIR.SAVE(path, raw)
                arms[arm] = {"raw": str(path), "raw_sha256": sha(path), "outcomes": outcomes,
                             "changed_cache_values": native.changed_values,
                             "per_layer_key_value_energy": native.energy.cpu().tolist()}
                print(cohort, arm, sum(q["correct"] for q in outcomes.values()), len(outcomes), flush=True)
        neutral, positive = (READ(arms[a]["raw"]) for a in ("neutral", "all"))
        if set(neutral) != set(positive) or any(
            any(neutral[k][f] != positive[k][f] for f in ("tokens", "correct", "finish")) for k in neutral
        ):
            raise ValueError("The whole-cache control did not reproduce the genuine neutral rollout")
        write_json(receipt, {"protocol_sha256": sha(LOCK), "arms": arms,
                             "all_cache_reproduces_tokens_count": len(neutral)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", nargs="+", choices=(shared.DEVELOPMENT, shared.HELD))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    parent, plan = freeze()
    with (shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(parent, plan, args.cohort, device)
