"""Isolate Think's completion format from the anchor's code synthesis."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder
from scripts import eval_olmo3_think_closed_code_prompt as closed
from scripts import eval_olmo3_think_complementarity as panel
from scripts import eval_olmo3_think_panel_students as reference

io, trial, native = reference.io, reference.trial, reference.native
REPORT = panel.REPORT / "code_entry_counterfactual"
WORK = panel.WORK / "code_entry_counterfactual"
LOCK = REPORT / "protocol.json"
FORMATS = {"native": "", "marker_only": "</think>\n", "fence_only": "```python\n",
           "marker_and_fence": "</think>\n```python\n", "marker_fence_and_signature": "</think>\n```python\n{heading}\n"}


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    primary = panel.freeze()
    code = closed.freeze(primary)
    fixed = reference.freeze()["roles"]["anchor"]
    tok_path = Path(fixed["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    texts = {}
    for mode, pattern in FORMATS.items():
        texts[mode] = {q["id"]: tok.encode(pattern.format(heading=q["heading"]), add_special_tokens=False).ids
                       for q in code["rows"]}
    pins = (Path(__file__), reference.LOCK, panel.LOCK, closed.LOCK, tok_path,
            reference.WORK / "anchor_code.json", panel.WORK / "think_closed_code.json")
    plan = {"pins": {str(p): io.sha(p) for p in pins}, "model": fixed, "tokens": texts,
            "scope": "On all 16 already exposed closed-code prompts, force only code framing and, if "
            "specified, the exact signature already supplied in the input. No implementation token is "
            "supplied. Release the entire remainder, use unmodified native BF16 cache and actual EOS, "
            "require the native no-intervention trajectory to match existing outputs exactly. Record "
            "forced-token rank and deficit and full function behavior under the same grader."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


class PrefixDecoder(Decoder):
    def __init__(self, model, batch, context, proposals):
        self.proposals = proposals
        self.profile = {}
        super().__init__(model, batch=batch, context=context)

    @staticmethod
    def observation(z, token):
        vals = z.float()
        score = vals[token]
        return {"id": token, "top": int(vals.argmax()), "rank": int((vals > score).sum()) + 1,
                "deficit": float(vals.max() - score)}

    def generate(self, items, *args):
        self.lookup = {tuple(ids): (q["id"], len(ids), self.proposals[q["id"]]) for q, ids, _ in items}
        self.pending = {}
        yield from super().generate(items, *args)

    def prefill(self, seq, slots):
        logits = super().prefill(seq, slots)
        for i, slot in enumerate(slots):
            key, start, prefix = self.lookup[tuple(seq[i])]
            self.pending.pop(slot, None)
            if prefix:
                self.pending[slot] = (key, start, prefix)
                self.profile[key] = [self.observation(logits[i], prefix[0])]
                logits[i].fill_(-torch.inf)
                logits[i, prefix[0]] = 0
        return logits

    def _step(self):
        z = self.forward(self.token, self.slots, self.position)
        return z.argmax(dim=-1), z

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        decision, logits = self.output
        natural = decision.tolist()
        for slot, (key, start, prefix) in self.pending.items():
            index = lengths[slot] - start + 1
            if 0 < index < len(prefix):
                natural[slot] = prefix[index]
                self.profile[key].append(self.observation(logits[slot], prefix[index]))
        return natural


@torch.inference_mode()
def run(plan, device):
    primary = panel.freeze()
    p = closed.freeze(primary)
    native_raw = trial.read(reference.WORK / "anchor_code.json")["rows"]
    original = {r["id"]: r for r in native_raw}
    config = primary | {"rows": {"code": p["rows"]}, "caps": {"code": p["cap"]}}
    model, _ = native.load_model(plan["model"], device)
    tok = Tokenizer.from_file(str(Path(plan["model"]["path"]) / "tokenizer.json"))
    summary = {}
    for mode, prefixes in plan["tokens"].items():
        observed = []

        def decoder_factory(*args, **kwargs):
            instance = PrefixDecoder(*args, **kwargs, proposals=prefixes)
            observed.append(instance)
            return instance

        with patch.object(panel, "Decoder", decoder_factory):
            raw = panel.generate(model, tok, config, mode, "code", "shared")
        decoder, = observed
        if set(original) != {r["id"] for r in raw}:
            raise ValueError("Prompt or item ordering changed")
        for row in raw:
            key, supplied = row["id"], prefixes[row["id"]]
            if row["tokens"][:len(supplied)] != supplied:
                raise ValueError(f"The forced format changed at {key}/{mode}")
            if mode == "native" and (row["tokens"] != original[key]["tokens"] or row["finish"] != original[key]["finish"]):
                raise ValueError(f"Native no-op parity failed for {key}")
            if len(decoder.profile.get(key, ())) != len(supplied):
                raise ValueError(f"Not every format token was observed at {key}/{mode}")
        path = WORK / f"{mode}.json"
        io.write_json(path, {"protocol_sha256": io.sha(LOCK), "rows": raw, "observations": decoder.profile})
        score = {"correct": sum(r["correct"] for r in raw), "strict": sum(r["strict"] for r in raw),
                 "eos": sum(r["finish"] == "eos" for r in raw), "min_supplied": min(map(len, prefixes.values())),
                 "max_supplied": max(map(len, prefixes.values())), "raw_sha256": io.sha(path),
                 "strict_ids": [r["id"] for r in raw if r["strict"]]}
        summary[mode] = score
        io.write_json(REPORT / "scores.json", {"protocol_sha256": io.sha(LOCK), "arms": summary})
        print(mode, score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    p = freeze()
    print("frozen same-cache framing diagnostic", io.sha(LOCK), flush=True)
    with (panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        run(p, device)
