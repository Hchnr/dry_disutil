"""Freeze and evaluate source teachers and a fixed-width OLMo student on closed programs."""

import argparse
import fcntl
from pathlib import Path

from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_think_complementarity as teachers
from scripts import olmo3_execution_panel as prior
from scripts import olmo3_execution_prefix_oracle as oracle
from scripts.ifeval_run import sha, verify, write_json


REPORT = prior.REPORT.with_name("reciprocal_teacher_execution")
WORK = prior.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
BASE = "student"
DONORS = ("math31", "code31", "think")
ROLES = (BASE, *DONORS)
GPU_BY_ROLE = {BASE: 0, "math31": 2, "code31": 4, "think": 2}
JOINT = "joint_teacher_readout"
BATCH = 4
CAP = 768
ROWS_PER_DONOR = 4
DOSES = (1, 2, 4, 8, 16, 32)


def freeze():
    if LOCK.exists():
        plan = prior.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    from scripts import olmo3_reciprocal_teacher_programs as fixture

    previous = prior.freeze()
    source = prior.READ(teachers.LOCK)
    base_receipt = prior.REPORT / f"{prior.RELEASE}.json"
    base = prior.READ(base_receipt)
    if base["parameters"] != 6_933_386_752 or source["params"] != 7_298_011_136:
        raise ValueError("Unexpected fixed student or source teacher parameter count")
    if source["stops"] != previous["stops"]:
        raise ValueError("The frozen shared generation ends differ")
    tokenizer = Tokenizer.from_file(str(Path(base["path"]) / "tokenizer.json"))
    cases = {}
    for split, raw, n in (("adapt", fixture.ADAPT, 20), ("check", fixture.CHECK, 12)):
        cases[split] = []
        for row in raw:
            prompt = prior.code_prompt(row)
            item = {k: row[k] for k in ("id", "question", "function", "tests", "domain")}
            passed, result = prior.CORE.panel.program_score(item, row["reference"])
            if not passed:
                raise ValueError(f"The frozen reference failed for {item['id']}: {result}")
            cases[split].append(item | {"prompt": prompt, "input_ids": tokenizer.encode(
                prompt, add_special_tokens=False).ids})
        if len({i["id"] for i in cases[split]}) != n or any(
            sum(i["domain"] == d for i in cases[split]) != n // 2 for d in ("arithmetic", "records")
        ):
            raise ValueError(f"Incomplete or unbalanced authored split: {split}")
    spec = {k: source["models"][k] | {"parameters": source["params"]} for k in DONORS}
    spec[BASE] = base
    alias_ids = {}
    for role in DONORS:
        path = Path(spec[role]["path"]) / "tokenizer.json"
        source_tok = Tokenizer.from_file(str(path))
        for case in cases["adapt"] + cases["check"]:
            if source_tok.encode(case["prompt"], add_special_tokens=False).ids != case["input_ids"]:
                raise ValueError(f"Token IDs are not shared for {role}/{case['id']}")
        alias_ids[role] = [i for i in range(tokenizer.get_vocab_size())
                           if source_tok.id_to_token(i) != tokenizer.id_to_token(i)]
        spec[role]["tokenizer_sha256"] = sha(path)
    paths = (Path(__file__), Path(fixture.__file__), base_receipt, prior.LOCK, teachers.LOCK,
             Path(oracle.__file__), Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/code_test.py"))
    plan = {"pins": {str(p): sha(p) for p in paths}, "models": spec, "baseline": base,
            "cases": cases, "old_repaired": previous["old_repaired"], "alias_ids": alias_ids,
            "batch": BATCH, "cap": CAP, "stops": previous["stops"], "doses": DOSES,
            "max_witness_per_donor": ROWS_PER_DONOR, "score_threshold": "all assertions and natural EOS",
            "discovery": "Only ADAPT. No student samples or reference programs. Check distinct frozen teacher "
                         "succeeded program prefixes and exact single-row native-cache release before fitting.",
            "holdout": "Open student and teacher CHECK outcomes after candidate and control weights are fixed."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def open_role(plan, role, device):
    spec = plan["models"][role] if role in ROLES else prior.READ(REPORT / f"{role}.json")
    path = Path(spec["path"])
    if role in DONORS:
        verify(path / "tokenizer.json", spec["tokenizer_sha256"])
        for name, digest in spec["shards"].items():
            verify(path / name, digest)
        net = teachers.common.load_model(path, device).requires_grad_(False)
    else:
        net = oracle.parent.open_model(spec, device)
    if (net.dtype != torch.bfloat16 or net.config._attn_implementation != "sdpa" or
        sum(x.numel() for x in net.parameters()) != spec["parameters"]):
        raise ValueError(f"Unexpected native settings for {role}")
    return net, Tokenizer.from_file(str(path / "tokenizer.json"))


def score(case, tokenizer, unpadded_ids, suffix, stops):
    stop = next((i for i, t in enumerate(suffix) if t in stops), None)
    result = oracle.score_program(case, tokenizer, torch.tensor([unpadded_ids + suffix]), stops)[0]
    return {"id": case["id"], **result, "terminal": None if stop is None else suffix[stop]}


@torch.inference_mode()
def generate(net, tokenizer, cases, plan):
    pad = net.config.pad_token_id
    stops = set(plan["stops"])
    settings = GenerationConfig(max_new_tokens=plan["cap"], do_sample=False, pad_token_id=pad,
                                eos_token_id=sorted(stops), use_cache=True)
    rows = []
    with olmo_layer_rope(net):
        for start in range(0, len(cases), plan["batch"]):
            part = cases[start:start + plan["batch"]]
            prompts = [q["input_ids"] for q in part]
            width = max(map(len, prompts))
            padded = [[pad] * (width-len(ids)) + ids for ids in prompts]
            masks = [[0] * (width-len(ids)) + [1]*len(ids) for ids in prompts]
            if any(tokenizer.encode(q["prompt"], add_special_tokens=False).ids != ids
                   for q, ids in zip(part, prompts, strict=True)):
                raise ValueError("Frozen input IDs changed during generation")
            result = net.generate(input_ids=torch.tensor(padded, device=net.device),
                                  attention_mask=torch.tensor(masks, device=net.device),
                                  generation_config=settings).tolist()
            for q, p, ids, tokens in zip(part, padded, prompts, result, strict=True):
                if tokens[:width] != p:
                    raise ValueError(f"Native generation changed prompt for {q['id']}")
                rows.append(score(q, tokenizer, ids, tokens[width:], stops))
            print(f"finished {len(rows)}/{len(cases)} on {net.device}", flush=True)
    return rows


def cases_for(plan, split):
    return plan["old_repaired"] if split == "old_repaired" else plan["cases"][split]


def output_path(role, split, suffix=""):
    return WORK / f"{role}_{split}{suffix}.json"


def evaluate(plan, role, split, gpu, suffix=""):
    path = output_path(role, split, suffix)
    receipt = REPORT / path.name
    cases = cases_for(plan, split)
    if receipt.exists():
        verify(path, prior.READ(receipt)["raw_sha256"])
        seen = prior.READ(path)
        verify(LOCK, seen["protocol_sha256"])
        if seen["role"] != role or seen["gpu"] != gpu or [r["id"] for r in seen["rows"]] != [q["id"] for q in cases]:
            raise ValueError(f"Frozen evaluation mismatch for {path}")
        return seen["rows"]
    net, tokenizer = open_role(plan, role, torch.device(f"cuda:{gpu}"))
    rows = generate(net, tokenizer, cases, plan)
    private = {"protocol_sha256": sha(LOCK), "role": role, "split": split, "gpu": gpu, "rows": rows}
    write_json(path, private)
    counts = {k: sum(bool(row[k]) for row in rows) for k in ("correct", "strict")}
    counts["eos"] = sum(row["finish"] == "eos" for row in rows)
    write_json(receipt, {k: v for k, v in private.items() if k != "rows"} |
               {"n": len(rows), "counts": counts, "raw_sha256": sha(path)})
    print(role, split, counts, flush=True)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *ROLES, JOINT))
    cli.add_argument("--split", choices=("adapt", "check", "old_repaired"), default="adapt")
    cli.add_argument("--gpu", type=int)
    cli.add_argument("--suffix", default="")
    args = cli.parse_args()
    plan = freeze()
    if args.role != "freeze":
        if args.split != "adapt" and not (REPORT / f"{JOINT}.json").exists():
            raise ValueError("Evaluation is sealed until the candidate is physically frozen")
        gpu = args.gpu if args.gpu is not None else GPU_BY_ROLE.get(args.role, 0)
        with (prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            evaluate(plan, args.role, args.split, gpu, args.suffix)
