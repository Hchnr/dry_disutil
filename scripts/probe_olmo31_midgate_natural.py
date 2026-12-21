"""Run the native short causal check on author examples, without external scoring."""

import argparse
import fcntl
import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_midgate_adjoint as fit
from scripts.ifeval_run import sha, verify, write_json

LOCK = fit.REPORT / "author_natural_protocol.json"


def freeze():
    plan, rules = fit.freeze()
    if LOCK.exists():
        lock = fit.read(LOCK)
        for file, digest in lock["pins"].items():
            verify(Path(file), digest)
        return lock
    math = fit.prior.case_map(fit.read(fit.MATH_LOCK)["cases"])
    code_data = fit.prior.extension.DATA
    code = fit.prior.case_map(fit.read(code_data)["fit"])
    old = Path(rules["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(old))
    math_cases = [{"id": r["id"], "gold": math[r["id"]]["gold"], "prompt": math[r["id"]]["prompt"],
                  "input_ids": r["prompt"]} for r in rules["math"]["shadow"][:4]]
    code_cases = [code[q["id"]] | {"input_ids": q["context"]} for q in rules["code_fit"]]
    for row in math_cases + code_cases:
        if row["input_ids"] != tok.encode(row["prompt"], add_special_tokens=False).ids:
            raise ValueError("Author diagnostic prompt tokens changed")
    lock = {"pins": {str(p): sha(p) for p in (Path(__file__), fit.LOCK, fit.MATH_LOCK, code_data, old,
                                             fit.prior.external.LOCK, Path("src/drydistill/olmo_decode.py"))},
            "batch": 4, "limits": {"math": 1024, "code": 384}, "stops": plan["stops"], "anchor": rules["anchor"],
            "cases": {"math": math_cases, "code": code_cases},
            "scope": "Four preset math-shadow author questions and three original causal-fit author programs, all from the bare prompt with no forced tokens. Descriptive, no promotion; never open the external screen as a result of this check."}
    write_json(LOCK, lock)
    print("native author diagnostic frozen", sha(LOCK), flush=True)
    return lock


@torch.inference_mode()
def run(lock):
    results = {}
    plan, _ = fit.freeze()
    for role in ("anchor", *fit.ROLES):
        spec = lock["anchor"] if role == "anchor" else fit.read(fit.REPORT / f"{role}.json")["model"]
        model = fit.get_model(spec)
        if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
            raise ValueError("Author diagnostic uses another physical parameter count")
        token = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        results[role] = {}
        for domain, rows in lock["cases"].items():
            budget = lock["limits"][domain]
            context = ((max(len(r["input_ids"]) for r in rows) + budget + 127) // 128) * 128
            with decoder_layer_rope():
                decoder = Decoder(model, batch=lock["batch"], context=context)
                smoke = fit.prior.external.merge.native_probe(decoder, plan["smoke"], role)
                witness = fit.prior.external.WitnessTokenizer(token)
                items = [(r, r["input_ids"], budget) for r in rows]
                evidence = []
                for row, text, n, end in decoder.generate(items, lock["stops"], witness, lambda *_: False):
                    ids = list(witness.ids)
                    if len(ids) != n or token.decode(ids, skip_special_tokens=False) != text:
                        raise ValueError("The native trace changed from the released Decoder")
                    correct, value = fit.prior.external.correct(domain, row, text)
                    evidence.append({"id": row["id"], "tokens": ids, "finish": end,
                                     "correct": correct, "answer_or_verdict": value})
            del decoder
            gc.collect()
            torch.cuda.empty_cache()
            results[role][domain] = {"rows": evidence, "context": context, "canary": smoke,
                                     "primary": sum(r["correct"] and (domain == "code" or r["finish"] == "eos") for r in evidence),
                                     "real_eos": sum(r["finish"] == "eos" for r in evidence),
                                     "model": spec}
            write_json(fit.REPORT / "author_natural_results.json", {"protocol_sha256": sha(LOCK), "results": results})
            print("native author", role, domain, results[role][domain]["primary"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    args = cli.parse_args()
    lock = freeze()
    if args.action == "run":
        with fit.prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(fit.prior.GPU)
            torch.set_num_threads(4)
            run(lock)
