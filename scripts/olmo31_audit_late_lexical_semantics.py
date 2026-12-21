"""Separate restored function entry from the later Unicode predicate."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import olmo31_prompt_invariant_channel_map as exp

io, trial, native, reach = exp.io, exp.trial, exp.native, exp.reach
REPORT, WORK = exp.REPORT, exp.WORK
LOCK = REPORT / "late_semantics_protocol.json"
KEY = "apps-train-03750/unfitted_wrapper_1"


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    e = exp.freeze()
    raw = WORK / "prompt_invariant_raw.json"
    io.verify(raw, trial.read(REPORT / "prompt_invariant_outcomes.json")["raw_sha256"])
    known = trial.read(raw)["rows"][KEY]
    if known["text"].count(".isdigit()") != 1:
        raise ValueError("The archived program does not have the documented predicate")
    tokfile = Path(e["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokfile))
    replacement = tok.encode(known["text"].replace(".isdigit()", ".isnumeric()"), add_special_tokens=False).ids
    actual = known["tokens"]
    index = next(i for i, (a, b) in enumerate(zip(actual, replacement)) if a != b)
    old, new = actual[index:-2], replacement[index:-2]
    if len(old) != 1 or len(new) != 2 or actual[-2:] != replacement[-2:]:
        raise ValueError("The two-token correction is not isolated")
    pins = (Path(__file__), exp.LOCK, REPORT / "prompt_invariant.json", REPORT / "additional_semantic_checks.json", raw, tokfile)
    plan = {"pins": {str(p): io.sha(p) for p in pins}, "position": index, "prefix": actual[:index], "old": old, "new": new,
            "criterion": "On the exposed same-cache code, compare the unchanged predicate, first replacement BPE "
            "token only and both replacement tokens. Score fresh reference-based ASCII and Unicode checks. "
            "Report native ranks and freely completed text; teacher transfer credit is excluded for the supplied correction."}
    io.write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan, device):
    e = exp.freeze()
    ref = trial.read(REPORT / "prompt_invariant.json")["model"]
    model, tok = native.load_model(ref, device)
    queue = e["evaluation_variants"]["code"]
    query = next(r for r in queue if r["id"] == KEY)
    previous = trial.read(WORK / "prompt_invariant_raw.json")["rows"]
    tests = trial.read(REPORT / "additional_semantic_checks.json")["rows"]
    results, raw = {}, {}
    index = plan["position"]
    for role, words in (("original", plan["old"]), ("first_only", plan["new"][:1]), ("both_tokens", plan["new"])):
        watch = {KEY: {index: plan["new"][0], index + 1: plan["new"][1]}}
        rows, frames = reach.trace(model, tok, e, "code", queue, watches=watch, forced={KEY: plan["prefix"] + words})
        untouched = set(rows) - ({KEY} if role != "original" else set())
        if any(not reach.equal_path(rows[k], previous[k]) for k in untouched):
            raise ValueError("The unchanged same-action or another untouched request differs")
        result = rows[KEY]
        passing = {}
        for name, group in tests.items():
            if name.startswith(KEY + "/"):
                test_results = [native.external.correct("code", query | {"tests": [t]}, result["text"])[0]
                                for t in group["assertions"]]
                passing[name.rsplit("/", 1)[-1]] = sum(test_results)
        results[role] = {"finish": result["finish"], "tokens": len(result["tokens"]),
                         "native_logits": frames[KEY], "pass_counts": passing}
        raw[role] = result
        print(role, results[role], flush=True)
    path = WORK / "late_semantics_raw.json"
    io.write_json(path, raw)
    io.write_json(REPORT / "late_semantics_replay.json", {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(path), "arms": results})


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
