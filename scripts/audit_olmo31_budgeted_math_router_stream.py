"""Check which route the physical model used during exact real native incremental generation."""

import argparse
from pathlib import Path

import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_budgeted_math_router as exp

LOCK = exp.REPORT / "stream_protocol.json"
DEPTH = 64


def freeze():
    if LOCK.exists():
        record = exp.trial.read(LOCK)
        for p, sha in record["pins"].items():
            exp.io.verify(Path(p), sha)
        return record
    paths = (Path(__file__), Path(exp.__file__), exp.LOCK, exp.REPORT / "physical.json")
    plan = {
        "pins": {str(p): exp.io.sha(p) for p in paths},
        "domain_labeled_for_report_only": True,
        "maximum_generated_actions": DEPTH,
        "design": (
            "Use original frozen B8 and unmodified full context, exact same physical router, same original"
            " author validation inputs and real native Flash KV. Capture the four already-used route"
            " probabilities in the CUDA graph output. Compare all true greedy token prefixes with archived"
            " routed author mode, including EOS for any originally completed under the cap. No intervention,"
            " no teacher forcing, no scores used to select weight or candidate."
        ),
    }
    exp.io.write_json(LOCK, plan)
    return plan


class RouteWitnessDecoder(Decoder):
    def __init__(self, model, context, batch):
        self.layers = [model.model.layers[i].self_attn.o_proj for i in exp.LAYERS]
        self.steps = []
        super().__init__(model, batch=batch, context=context)

    def _step(self):
        for layer in self.layers:
            layer.audit = []
        try:
            logits = self.forward(self.token, self.slots, self.position)
            route = torch.stack([layer.audit[0][:, 0] for layer in self.layers], dim=-1)
        finally:
            for layer in self.layers:
                layer.audit = None
        return logits.argmax(-1), route

    def step(self, ids, lengths):
        self.token[:, 0].copy_(torch.as_tensor(ids, dtype=torch.long))
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.graph.replay()
        token, route = self.output
        chosen = token.tolist()
        self.steps.append((lengths.copy(), route.tolist()))
        return chosen


@torch.inference_mode()
def run(plan, device):
    freeze()
    receipt = exp.trial.read(exp.REPORT / "physical.json")
    original_file = exp.WORK / "routed_author_raw.json"
    source = exp.trial.read(original_file)
    exp.io.verify(exp.LOCK, source["protocol_sha256"])
    model, tok = exp.load_artifact(receipt, device)
    reference = source["validation"]
    fold = exp.base.native
    data, summaries = {}, {}
    with decoder_layer_rope():
        for domain, queue in plan["author_check"].items():
            cap = fold.CAPS[domain]
            context = ((max(len(r["input_ids"]) for r in queue) + cap + 127) // 128) * 128
            decoder = RouteWitnessDecoder(model, context, fold.BATCH)
            checked, results = {}, {}
            for offset in range(0, len(queue), fold.BATCH):
                block = queue[offset:offset + fold.BATCH]
                witness = fold.external.WitnessTokenizer(tok)
                decoder.steps.clear()
                cases = [(q, q["input_ids"], DEPTH) for q in block]
                for q, _, n, finish in decoder.generate(cases, plan["stops"], witness, lambda *_: False):
                    original = reference[domain][q["id"]]
                    expected = original["tokens"][:DEPTH]
                    expected_stop = original["finish"] if len(original["tokens"]) < DEPTH else "length"
                    if n != len(expected) or list(witness.ids) != expected or finish != expected_stop:
                        raise ValueError(f"Exact live routed output differs from the sealed author run: {q['id']}")
                    checked[q["id"]] = n
                for slot, q in enumerate(block):
                    positions = [(p[slot] - len(q["input_ids"]), v[slot]) for p, v in decoder.steps if p[slot] > 0]
                    results[q["id"]] = positions
            stack = torch.tensor([v for positions in results.values() for _, v in positions])
            summaries[domain] = {
                "verified_prompt_count": len(checked), "verified_generated_ids": sum(checked.values()),
                "incremental_route_positions": len(stack),
                "layers": {
                    str(i): {
                        "math_mean": float(stack[:, j].mean()),
                        "math_above_half": float((stack[:, j] > 0.5).float().mean()),
                        "math_p05_p95": torch.quantile(stack[:, j], torch.tensor([.05, .95])).tolist(),
                    }
                    for j, i in enumerate(exp.LAYERS)
                },
            }
            data[domain] = {"tested_prefix_length": checked, "route_rows": results}
            print(domain, summaries[domain], flush=True)
    raw = exp.WORK / "stream_route_raw.json"
    exp.io.write_json(raw, {"protocol_sha256": exp.io.sha(LOCK), "rows": data})
    exp.io.write_json(exp.REPORT / "stream_route.json", {
        "protocol_sha256": exp.io.sha(LOCK), "checked_author_raw_sha256": exp.io.sha(original_file),
        "raw_sha256": exp.io.sha(raw), "domains": summaries,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    config = exp.freeze()
    freeze()
    print("frozen exact streaming route audit", exp.io.sha(LOCK), flush=True)
    if args.action == "run":
        run(config, args.device)
