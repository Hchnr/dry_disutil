"""Run both teacher ensembles directly on the disjoint exposed monitor cases."""

import argparse
import fcntl
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import fit_olmo3_prefix_posterior_readout as transfer
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts.ifeval_run import sha, verify, write_json

LOCK = exp.REPORT / "online_monitor_protocol.json"
OUT = exp.REPORT / "online_monitor_results.json"
MODES = ("static", "posterior")
EXPERTS = ("anchor", "think")


class LogitDecoder(Decoder):
    def _step(self):
        return self.forward(self.token, self.slots, self.position)

    def next_logits(self, tokens, lengths):
        self.token[:, 0].copy_(tokens)
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.graph.replay()
        return self.output


def freeze():
    source = exp.freeze()
    transfer.freeze()
    base_protocol = exp.prior.read(exp.prior.LOCK)
    closed_protocol = exp.prior.read(exp.CLOSED)
    if LOCK.exists():
        p = exp.prior.read(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    pins = [Path(__file__), exp.LOCK, transfer.LOCK, exp.prior.LOCK, exp.CLOSED, Path("src/drydistill/olmo_decode.py")]
    available = {"math": base_protocol["rows"]["math"], "code": closed_protocol["rows"]}
    p = {"pins": {str(f): sha(f) for f in pins},
         "ids": {d: [q["id"] for q in available[d] if source["split"][d].get(q["id"]) == "monitor"]
                 for d in exp.DOMAIN_NAMES},
         "caps": {"math": base_protocol["caps"]["math"], "code": closed_protocol["cap"]},
         "stops": base_protocol["stops"], "priors": exp.PRIORS, "modes": list(MODES),
         "scope": "Optional paired monitor reference with two full models present at inference. "
                  "True greedy search on the posterior of the whole-path teacher mixture or on "
                  "a fixed per-domain teacher mixture. The approximate single-model transfer does "
                  "not read these online oracle sequences or outcomes during construction."}
    write_json(LOCK, p)
    return p


def run_mode(decoders, items, role, domain, plan, invalid, tokenizer):
    device = decoders[0].device
    lengths = [len(q["input_ids"]) for q in items]
    initial = [q["input_ids"] for q in items]
    batch = len(items)
    logits = [d.prefill(initial, list(range(batch))) for d in decoders]
    weights = lengths.copy()
    ongoing = [True] * batch
    finish = ["length"] * batch
    histories = [[] for _ in items]
    prior = plan["priors"][domain]
    odds0 = math.log(prior / (1 - prior))
    odds = torch.full((batch, 1), odds0, dtype=torch.float32, device=device)
    fixed = odds.clone()
    for step in range(plan["caps"][domain]):
        logp, logq = (transfer.log_probabilities(x, invalid) for x in logits)
        evidence = odds if role == "posterior" else fixed
        log_a = -torch.nn.functional.softplus(-evidence)
        log_t = -torch.nn.functional.softplus(evidence)
        best = exp.mix(logp, logq, log_a, log_t).argmax(1)
        # Finished slots retain their own isolated cache row.
        token = best.tolist()
        odds = odds + logp.gather(1, best[:, None]) - logq.gather(1, best[:, None])
        for i, value in enumerate(token):
            if not ongoing[i]:
                continue
            if value in plan["stops"]:
                ongoing[i] = False
                finish[i] = "eos"
            else:
                histories[i].append(value)
        if not any(ongoing) or step + 1 == plan["caps"][domain]:
            break
        logits = [d.next_logits(best, weights) for d in decoders]
        weights = [max(lengths[i], weights[i] + int(active)) for i, active in enumerate(ongoing)]
    result = []
    for item, seq, stopped in zip(items, histories, finish, strict=True):
        output = tokenizer.decode(seq, skip_special_tokens=False)
        correct, _ = exp.prior.score(domain, item, output)
        result.append({"id": item["id"], "tokens": seq, "n": len(seq), "correct": correct,
                       "finish": stopped, "strict": correct and stopped == "eos"})
    return result


@torch.inference_mode()
def run(gpu):
    plan = freeze()
    src = exp.freeze()
    f = transfer.freeze()
    tables = (exp.prior.read(exp.prior.LOCK)["rows"]["math"], exp.prior.read(exp.CLOSED)["rows"])
    cases = {d: [q for q in rows if q["id"] in plan["ids"][d]]
             for d, rows in zip(exp.DOMAIN_NAMES, tables, strict=True)}
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    tok = Tokenizer.from_file(str(Path(src["sources"]["mixed"]["path"]) / "tokenizer.json"))
    invalid = torch.tensor(f["unsupported_alias_ids"], dtype=torch.long, device=device)
    outputs, summary = {}, {}
    with (exp.WORK.parent.parent / f"cuda{gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        models = []
        for role in EXPERTS:
            spec = src["sources"][role]
            path = Path(spec["path"])
            for shard, hash_value in spec["shards"].items():
                verify(path / shard, hash_value)
            source_tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
            for rows in cases.values():
                if any(source_tokenizer.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]
                       for q in rows):
                    raise ValueError("The monitor prompt or tokenizer diverged between endpoints")
            models.append(exp.prior.common.load_model(path, device))
        for d in exp.DOMAIN_NAMES:
            batch = cases[d]
            length = max(len(q["input_ids"]) + plan["caps"][d] for q in batch)
            context = ((length + 127) // 128) * 128
            with decoder_layer_rope():
                decoders = [LogitDecoder(m, batch=len(batch), context=context) for m in models]
            output, scores = {}, {}
            for mode in MODES:
                print("two-teacher monitor", d, mode, len(batch), flush=True)
                rows = run_mode(decoders, batch, mode, d, plan, invalid, tok)
                output[mode] = rows
                scores[mode] = {"strict": sum(r["strict"] for r in rows), "raw_correct": sum(r["correct"] for r in rows),
                                "natural_eos": sum(r["finish"] == "eos" for r in rows),
                                "new_tokens": sum(r["n"] for r in rows), "n": len(rows)}
            outputs[d], summary[d] = output, scores
            del decoders

    private = exp.WORK / "online_monitor_continuations.json"
    exp.reserved.write_private(private, outputs)
    write_json(OUT, {"protocol_sha256": sha(LOCK), "scores": summary,
                     "sealed_output_path": str(private), "sealed_output_sha256": sha(private)})
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, type=int)
    opts = parser.parse_args()
    run(opts.gpu)
