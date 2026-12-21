"""Check whether the observed BF16 tie is stable across batch sizes."""

import argparse
import fcntl
from pathlib import Path

import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_prompt_invariant_channel_map as exp

io, trial, native = exp.io, exp.trial, exp.native
REPORT, WORK = exp.REPORT, exp.WORK
LOCK = REPORT / "batch_stability_protocol.json"


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    p = exp.freeze()
    hybrid_result, hybrid_plan = (REPORT / f for f in ("hybrid_fork.json", "hybrid_protocol.json"))
    arms = trial.read(hybrid_result)["arms"]
    key, = (k for k, r in arms["prompt_invariant"].items() if r["primary"] and not arms["relocated"][k]["primary"])
    point, = (r for r in trial.read(hybrid_plan)["cases"] if r["id"] == key)
    rows = p["evaluation_variants"][point["domain"]]
    at = next(i for i, row in enumerate(rows) if row["id"] == key)
    start = at - at % native.BATCH
    closest = sorted(rows[start:start + native.BATCH], key=lambda r: abs(rows.index(r) - at))
    groups = [{"batch": n, "rows": sorted(closest[:n], key=rows.index)} for n in (1, 2, 4, 8)]
    pins = (Path(__file__), exp.LOCK, hybrid_result, hybrid_plan, REPORT / "prompt_invariant.json")
    plan = {"pins": {str(p): io.sha(p) for p in pins}, "point": point, "groups": groups,
            "max_prompt": max(len(r["input_ids"]) for r in rows), "rule": "Run B1/B2/B4/B8 native free "
            "decoding of the exposed prompt. Keep the original context and nearest original batch neighbors. "
            "Record actual first-divergence logits and strict answer. Require original B8 path parity."}
    io.write_json(LOCK, plan)
    return plan


class DecisionReadout(Decoder):
    def __init__(self, model, batch, context, slot, pos):
        self.observed, self.decision = slot, pos
        self.readout = None
        super().__init__(model, batch=batch, context=context)

    def _step(self):
        z = self.forward(self.token, self.slots, self.position)
        return z.argmax(dim=-1), z

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        winners, z = self.output
        if lengths[self.observed] == self.decision:
            self.readout = z[self.observed].clone()
        return winners.tolist()


@torch.inference_mode()
def run(plan, device):
    p = exp.freeze()
    point = plan["point"]
    if point["index"] < 1:
        raise ValueError("This probe observes a native step after prefill")
    cap = native.CAPS[point["domain"]]
    context = ((plan["max_prompt"] + cap + 127) // 128) * 128
    models = {"relocated": p["retained_checkpoints"]["relocated"],
              "prompt_invariant": trial.read(REPORT / "prompt_invariant.json")["model"]}
    output = {}
    for arm, shard in models.items():
        model, tok = native.load_model(shard, device)
        archived = trial.read(WORK / f"{arm}_raw.json")["rows"][point["id"]]
        output[arm] = []
        for group in plan["groups"]:
            rows = group["rows"]
            slot = next(i for i, row in enumerate(rows) if row["id"] == point["id"])
            pos = len(rows[slot]["input_ids"]) + point["index"] - 1
            with decoder_layer_rope():
                decoder = DecisionReadout(model, group["batch"], context, slot, pos)
                witness = native.external.WitnessTokenizer(tok)
                reqs = [(r, r["input_ids"], cap) for r in rows]
                for q, text, _, finish in decoder.generate(reqs, p["stops"], witness, lambda *_: False):
                    if q["id"] != point["id"]:
                        continue
                    raw = {"tokens": list(witness.ids), "finish": finish}
                    if group["batch"] == 8 and not exp.reach.equal_path(raw, archived):
                        raise ValueError("The unchanged original B8 path differs")
                    z = decoder.readout
                    if z is None:
                        raise ValueError("The observed state was not reached")
                    grade = exp.family.evaluate_text(point["domain"], q, text, finish)
                    output[arm].append({"batch": group["batch"], "slot": slot, "winner": int(z.argmax()),
                                        "old_score": float(z[point["old"]]), "new_score": float(z[point["new"]]),
                                        "finish": finish, **grade})
        print(arm, output[arm], flush=True)
        del decoder, model
        torch.cuda.empty_cache()
    io.write_json(REPORT / "batch_stability.json", {"protocol_sha256": io.sha(LOCK), "arms": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        run(plan, device)
