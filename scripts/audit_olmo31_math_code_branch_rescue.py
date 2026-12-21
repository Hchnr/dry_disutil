"""Find Math 3.1 code forks in fitting problems that Code and fusion both failed."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import fit_olmo31_fusion_branch_transport as prior
from scripts.audit_olmo31_compact_code_forks import first_difference
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

REPORT = trial.REPORT / "math_teacher_code_rescue"
LOCK, OUT, RESCUES = (REPORT / name for name in ("protocol.json", "math_raw.json", "rescues.json"))
SPLIT = "fit"
read = trial.previous.read


def token_remap(anchor_path, donor_path):
    anchor_spec, donor_spec = (read(path) for path in (anchor_path, donor_path))
    for field in ("normalizer", "pre_tokenizer", "decoder", "post_processor"):
        if anchor_spec[field] != donor_spec[field]:
            raise ValueError(f"Tokenizer conversion differs in {field}")
    if anchor_spec["model"]["merges"] != donor_spec["model"]["merges"]:
        raise ValueError("Tokenizer merge graphs differ")
    a, b = (Tokenizer.from_file(str(path)) for path in (anchor_path, donor_path))
    av, bv = a.get_vocab(), b.get_vocab()
    if len(av) != len(set(av.values())) or len(bv) != len(set(bv.values())):
        raise ValueError("Expected unique native token IDs")
    return a, b, {value: av[token] for token, value in bv.items() if token in av}


def freeze():
    if LOCK.exists():
        return checked()
    plan = trial.checked()
    checkpoint = trial.REPORT.parent / "hard_math_holdout" / "protocol.json"
    model = read(checkpoint)["models"]["math31"]
    anchor_path, donor_path = Path(plan["tokenizer"]), Path(model["path"]) / "tokenizer.json"
    anchor_tokenizer, donor_tokenizer, remap = token_remap(anchor_path, donor_path)
    inverse = {anchor_id: donor_id for donor_id, anchor_id in remap.items()}
    main, code = (trial.results(plan, SPLIT, role) for role in trial.ROLES[:2])
    ids = [key for key in trial.split_plan(SPLIT)["id"]
           if main[key]["verdict"] != "pass" and code[key]["verdict"] != "pass"]
    files = (Path(__file__), Path(prior.__file__), checkpoint, anchor_path, donor_path, trial.LOCK, trial.split_lock(SPLIT),
             trial.log_path(SPLIT, "fusion"), trial.log_path(SPLIT, "code"))
    result = {"files": {str(path): sha(path) for path in files}, "ids": ids, "model": model,
              "different_ids": {key: value for key, value in remap.items() if key != value},
              "math_only_ids": {key: token for token, key in donor_tokenizer.get_vocab().items() if key not in remap},
              "fusion_only_ids": {key: token for token, key in anchor_tokenizer.get_vocab().items() if key not in inverse},
              "native_math_stops": [inverse[token] for token in plan["stops"]],
              "scope": "Only original fitting cases failed by both fusion and Code. Test whether the Math "
                       "teacher solves them and whether its first divergent token alone can lead original "
                       "fusion to an independently executable continuation. No variant selection or fitting."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, result)
    return result


def checked():
    protocol = read(LOCK)
    for path, digest in protocol["files"].items():
        verify(Path(path), digest)
    return protocol


@torch.inference_mode()
def generate(device):
    plan, config = trial.checked(), checked()
    if OUT.exists():
        raise FileExistsError(OUT)
    teacher = config["model"]
    path = Path(teacher["path"])
    for filename, digest in teacher["shards"].items():
        verify(path / filename, digest)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    model = load_checkpoint(path, device)
    if sum(parameter.numel() for parameter in model.parameters()) != trial.PARAMETERS:
        raise ValueError("Incorrect source teacher parameter count")
    tokenizer, donor, remap = token_remap(Path(plan["tokenizer"]), path / "tokenizer.json")
    ids = set(config["ids"])
    cases = [value for value in trial.items(plan, SPLIT, tokenizer) if value[0]["id"] in ids]
    native = [(case, donor.encode(case["prompt"], add_special_tokens=False).ids, limit)
              for case, _, limit in cases]
    if any(tokens != [remap[token] for token in other]
           for (_, tokens, _), (_, other, _) in zip(cases, native, strict=True)):
        raise ValueError("The fitting prompts differ after native token-ID translation")
    donor_plan = plan | {"stops": config["native_math_stops"]}
    rows = trial.previous.generate(model, donor_plan, donor, native, "math donor on code")
    if Counter(row["id"] for row in rows) != Counter(config["ids"]):
        raise ValueError("Incomplete Math donor native generation")
    for row in rows:
        row["math_tokens"] = row["tokens"]
        first_unshared = next((i for i, token in enumerate(row["math_tokens"]) if token not in remap), None)
        shared_prefix = row["math_tokens"][:first_unshared]
        row["first_unshared_token"] = first_unshared
        row["tokens"] = [remap[token] for token in shared_prefix]
        if tokenizer.decode(row["tokens"], skip_special_tokens=False) != donor.decode(
            shared_prefix, skip_special_tokens=False
        ):
            raise ValueError("A native continuation changed text under the token-ID permutation")
    result = {"protocol_sha256": sha(LOCK), "model_shards": teacher["shards"], "rows": rows,
              "prompt_tokens": sum(len(prompt) for _, prompt, _ in cases),
              "new_tokens": sum(len(row["math_tokens"]) for row in rows),
              "rows_with_unshared_suffix": sum(row["first_unshared_token"] is not None for row in rows)}
    write_json(OUT, result)
    print("Math donor", Counter(row["verdict"] for row in rows), flush=True)


@torch.inference_mode()
def replay(device):
    plan, config = trial.checked(), checked()
    if RESCUES.exists():
        raise FileExistsError(RESCUES)
    math = read(OUT)
    verify(LOCK, math["protocol_sha256"])
    if math["model_shards"] != config["model"]["shards"]:
        raise ValueError("Wrong donor output archive")
    donors = {row["id"]: row for row in math["rows"] if row["verdict"] == "pass"}
    baseline = trial.results(plan, SPLIT, "fusion")
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    branches = []
    for case, prompt, _ in trial.items(plan, SPLIT, tokenizer):
        key = case["id"]
        if key not in donors:
            continue
        old, new = baseline[key]["tokens"], donors[key]["tokens"]
        first = first_difference(old, new)
        if first is not None and first < plan["design"]["first_difference_limit"]:
            branches.append({"case": case, "prompt": prompt, "fusion": old[:first + 1],
                             "math": new[:first + 1]})
    rows = []
    if branches:
        model = trial.model_for(plan, "fusion", device)
        with decoder_layer_rope():
            decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
            baseline_branch = prior.continuation(decoder, plan, tokenizer, branches, "fusion")
            switched = prior.continuation(decoder, plan, tokenizer, branches, "math")
        for task in branches:
            key = task["case"]["id"]
            a, b = baseline_branch[key], switched[key]
            native = baseline[key]
            exact = all(a[field] == native[field] for field in ("tokens", "finish", "verdict"))
            rows.append({"id": key, "zero_based_position": len(task["math"]) - 1,
                         "fusion_token": task["fusion"][-1], "math_token": task["math"][-1],
                         "own_reproduction_exact": exact, "math_forced": b["verdict"],
                         "math_prefix_only": b["prefix_verdict"],
                         "causal": exact and b["verdict"] == "pass" and b["prefix_verdict"] != "pass"})
    result = {"protocol_sha256": sha(LOCK), "math_raw_sha256": sha(OUT), "n": len(config["ids"]),
              "math_unique_solved": len(donors), "first_fork_eligible": len(branches),
              "causal": sum(row["causal"] for row in rows), "rows": rows}
    write_json(RESCUES, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("freeze")
    for stage in ("generate", "replay"):
        actions.add_parser(stage).add_argument("device")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "generate":
        generate(args.device)
    else:
        replay(args.device)
