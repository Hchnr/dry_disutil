"""Post-hoc single-token swaps in native replays of held-out score changes."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder
from scripts import eval_olmo3_masked_probability_qk as cold
from scripts import fit_olmo3_prefix_posterior_readout as fit
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts.ifeval_run import sha, verify, write_json

LOCK = exp.REPORT / "prospective_first_fork_protocol.json"
OUT = exp.REPORT / "prospective_first_fork_results.json"
ROLES = ("mixed", "prefix_posterior")


def first_fork(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)


def held_rows(role, domain):
    receipt_path = cold.REPORT / f"{role}_{domain}_completion.json"
    receipt = exp.prior.read(receipt_path)
    verify(cold.LOCK, receipt["protocol_sha256"])
    path = Path(receipt["raw_path"])
    verify(path, receipt["raw_sha256"])
    return receipt, {r["id"]: r for r in exp.prior.read(path)["rows"]}


def freeze():
    cold.get_panel()
    if LOCK.exists():
        p = exp.prior.read(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    candidates, sources, docs = [], {}, [Path(__file__), cold.LOCK, cold.REVIEW, fit.OUT]
    for d in exp.DOMAIN_NAMES:
        arms = []
        for role in ROLES:
            proof, outputs = held_rows(role, d)
            docs.append(cold.REPORT / f"{role}_{d}_completion.json")
            sources[role] = proof["model"]
            arms.append(outputs)
        a, b = arms
        if a.keys() != b.keys():
            raise ValueError("Frozen held coverage differs")
        positive = []
        for i in sorted(a):
            if a[i]["strict"] or not b[i]["strict"]:
                continue
            diff = first_fork(a[i]["tokens"], b[i]["tokens"])
            if diff is None:
                continue
            positive.append({"domain": d, "id": i, "offset_zero_based": diff,
                             "tokens": {role: arm[i]["tokens"][diff] for role, arm in zip(ROLES, arms, strict=True)}})
        candidates.extend(positive[:2])
    p = {"pins": {str(f): sha(f) for f in docs}, "sources": sources, "candidates": candidates,
         "scope": "Post-hoc evidence on at most two sorted strict gains per domain. Recapture both "
                  "complete greedy runs in a fixed B1 shape. Compare their natural strict outcomes, "
                  "shared prefix and chosen token to the frozen B8 archive. Only when both replay "
                  "runs match this causal fork, force exactly the other model's single action in each "
                  "model, leave the rest free, and score precision and execution in the original protocol."}
    write_json(LOCK, p)
    return p


def generate(model, tok, p, row, domain, index, actions, replacement=None):
    witness = []

    class ForkDecoder(Decoder):
        def _step(self):
            return self.forward(self.token, self.slots, self.position)

        def observe(self, logits, offset):
            if offset != index:
                return
            ids = list(actions.values())
            witness.append({"raw_greedy": int(logits.argmax()), "candidate_logits": {
                r: float(logits[t]) for r, t in actions.items()}})
            if replacement is not None:
                logits[replacement] = torch.inf

        def prefill(self, seq, slots):
            logits = super().prefill(seq, slots)
            self.observe(logits[0], 0)
            return logits

        def step(self, token, n):
            self.position.copy_(torch.as_tensor(n, dtype=torch.int32))
            self.token[:, 0].copy_(torch.as_tensor(token, dtype=torch.long))
            self.graph.replay()
            offset = n[0] - len(row["input_ids"]) + 1
            self.observe(self.output[0], offset)
            return self.output.argmax(-1).tolist()

    spec = p | {"rows": {domain: [row]}, "batch": 1}
    with patch.object(exp.prior, "Decoder", ForkDecoder):
        result = exp.prior.generate(model, tok, spec, "causal_fork", domain, "shared")[0]
    if len(witness) > 1:
        raise ValueError("A native isolated fork was visited repeatedly")
    return result, witness[0] if witness else None


@torch.inference_mode()
def run(gpu):
    plan, p = freeze(), cold.get_panel()
    inputs = {d: {q["id"]: q for q in rows} for d, rows in exp.prior.read(cold.CASES).items()}
    archived = {(role, d): held_rows(role, d)[1] for role in ROLES for d in exp.DOMAIN_NAMES}
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    checks, private = [], {}
    with (exp.WORK.parent.parent / f"cuda{gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        models = {}
        for role, info in plan["sources"].items():
            root = Path(info["path"])
            for file, digest in info["shards"].items():
                verify(root / file, digest)
            model = exp.prior.common.load_model(root, device)
            tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
            models[role] = model, tokenizer
        for item in plan["candidates"]:
            d, name, offset = item["domain"], item["id"], item["offset_zero_based"]
            row = inputs[d][name]
            actions = item["tokens"]
            baselines, witnesses = {}, {}
            for role in ROLES:
                m, tok = models[role]
                baselines[role], witnesses[role] = generate(m, tok, p, row, d, offset, actions)
            same_fork_and_results = all(
                baselines[role]["strict"] == archived[role, d][name]["strict"]
                and baselines[role]["tokens"][:offset + 1] == archived[role, d][name]["tokens"][:offset + 1]
                and witnesses[role] is not None for role in ROLES
            )
            trials = {}
            if same_fork_and_results:
                for left, right in (ROLES, ROLES[::-1]):
                    m, tok = models[left]
                    result, captured = generate(m, tok, p, row, d, offset, actions, actions[right])
                    if captured != witnesses[left] or result["tokens"][:offset] != baselines[left]["tokens"][:offset]:
                        raise ValueError("The counterfactual differs at the fork before intervention")
                    if len(result["tokens"]) <= offset or result["tokens"][offset] != actions[right]:
                        raise ValueError("The isolated first-action intervention did not take effect")
                    trials[left] = result
            private[name] = {"native_isolated": baselines, "first_token_swap": trials}
            check = item | {"same_outcome_and_fork_in_b1": same_fork_and_results,
                            "b1_natural": {r: x["strict"] for r, x in baselines.items()},
                            "native_first_fork_logits": witnesses,
                            "b1_with_only_first_action_swapped": {r: x["strict"] for r, x in trials.items()}}
            checks.append(check)
            print(d, name, check["same_outcome_and_fork_in_b1"], check["b1_with_only_first_action_swapped"], flush=True)
    raw = exp.WORK / "prospective_first_fork_private.json"
    exp.reserved.write_private(raw, private)
    write_json(OUT, {"protocol_sha256": sha(LOCK), "checks": checks, "sealed_output_sha256": sha(raw)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    run(args.gpu)
