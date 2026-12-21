"""Verify every preserved token with genuinely free, cold native inference."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo3_trajectory_guarded_covariance as fit
from scripts import olmo3_trajectory_nullspace_capture as oracle
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = fit.REPORT, fit.WORK
probe, prior = oracle.probe, oracle.previous
RECEIPT = REPORT / "construction.json"
ROLES = ("fitted", "reverse", "mixed")


def construction():
    d = probe.fit_read(RECEIPT)
    verify(fit.LOCK, d["protocol_sha256"])
    if not d["artifact_ready"]:
        raise ValueError("A physically edited artifact did not pass the frozen development gate")
    return d


@torch.inference_mode()
def free_sample(net, tokenizer, row, plan):
    example = row["case"]
    cap = plan["caps"][row["domain"]]
    context = ((len(example["input_ids"]) + cap + 127) // 128) * 128
    with decoder_layer_rope():
        decoder = probe.ForcedFirstActions(net, context, row, 0)
        witness = probe.BASE.common.WitnessTokenizer(tokenizer)
        jobs = [(example, example["input_ids"], cap)]
        (_, response, count, finish), = decoder.generate(jobs, plan["stops"], witness, lambda *_: False)
    tokens = list(witness.ids)
    if len(tokens) != count or tokens != decoder.path[:count] or decoder.executed:
        raise ValueError("Free decode witness changed the actual native choices")
    end = decoder.path[-1] if finish == "eos" else None
    correct, score = probe.BASE.score(row["domain"], example, response)
    return {"tokens": tokens, "finish": finish, "eos": end, "score": score,
            "correct": correct, "strict": correct and end in plan["stops"]}


def run(role, device):
    d = construction()
    p, rows = oracle.witnesses()
    models = d["models"] | {"mixed": p["model"]}
    tokenizer = Tokenizer.from_file(str(Path(models[role]["path"]) / "tokenizer.json"))
    any_net = prior.load(models[role], device)
    if sum(v.numel() for v in any_net.parameters()) != probe.BASE.PARAMETERS:
        raise ValueError("The native checkpoint has a different number of parameters")
    out, raw = [], {}
    for row in rows:
        key = row["case"]["id"]
        fresh = free_sample(any_net, tokenizer, row, p)
        known, tokens = row["path"], fresh["tokens"]
        common = next((i for i, (a, b) in enumerate(zip(known, tokens)) if a != b), min(len(known), len(tokens)))
        same_eos = fresh["eos"] == d["tapes"][key]["eos"]
        item = {"id": key, "retained_prefix": common, "reference_length": len(known), "actual_length": len(tokens),
                "teacher_actions": common >= row["pivot"] + row["n"],
                "strict": fresh["strict"], "same_native_eos": same_eos,
                "same_full_oracle": fresh["strict"] and same_eos and known == tokens,
                "finish": fresh["finish"], "correct": fresh["correct"]}
        print(role, item, flush=True)
        out.append(item)
        raw[key] = fresh
    file = WORK / f"{role}_free_generation.json"
    probe.safety.reserved.write_private(file, {"rows": raw})
    write_json(REPORT / f"{role}_free_generation.json",
               {"pins": {str(k): sha(k) for k in (Path(__file__), RECEIPT, oracle.LOCK, fit.LOCK)},
                "model": models[role], "private": str(file), "private_sha256": sha(file),
                "complete": sum(x["same_full_oracle"] for x in out), "cases": out})


def verify_gate():
    constructed = construction()
    data = {}
    for role in ("fitted", "reverse"):
        receipt = probe.fit_read(REPORT / f"{role}_free_generation.json")
        for path, digest in receipt["pins"].items():
            verify(path, digest)
        verify(receipt["private"], receipt["private_sha256"])
        if receipt["model"] != constructed["models"][role]:
            raise ValueError("A native trial used the wrong source artifact")
        data[role] = receipt
    if (data["fitted"]["complete"] < 2 or data["fitted"]["complete"] <= data["reverse"]["complete"]):
        raise ValueError("Native cold free generation did not retain two full fitted oracle paths above the reverse")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("--device", default="cuda:0")
    opts = cli.parse_args()
    run(opts.role, opts.device)
