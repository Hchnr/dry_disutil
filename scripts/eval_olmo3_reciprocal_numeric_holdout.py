"""Freeze disjoint verified arithmetic and pair fixed OLMo checkpoints on it."""

import argparse
from collections import Counter
import fcntl
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_math_code_external as asdiv
from scripts import eval_olmo31_fusion_independent_domains as archive
from scripts import eval_olmo31_fusion_hard_math as parsing
from scripts import eval_olmo31_gsm_train_blind128 as gsm
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts.ifeval_run import sha, verify, write_json


ROOT = panel.REPORT / "conditioned_body_transfer"
REPORT = ROOT / "numeric_retention"
WORK = panel.WORK / "conditioned_body_transfer" / REPORT.name
LOCK = REPORT / "protocol.json"
JOINT = ROOT / "joint_teacher_readout.json"
MATH = REPORT / "math_release.json"
SALT = "drydistill/physical-reciprocal/arithmetic-retention-v1"
STOPS = [100257, 100265]
CAP = 768
BATCH = 12
ROLES = ("baseline", "joint", "native_math", "math_release")
TRAIN = Path("data/diagnostics/gsm8k_author_train.jsonl")
MIRROR = Path("data/diagnostics/math.parquet")
TRAIN_SHA = gsm.rate.older.seed.TRAIN_SHA
PARAMETERS = 6_933_386_752
PROMPT = ("Solve the following math problem step by step. Give the exact final value on a separate "
          "line headed Answer:.\n\n")


def read(path):
    return json.loads(Path(path).read_text())


def history():
    sources = archive.history()
    sources = {path: values for path, values in sources.items() if REPORT not in path.parents}
    for path in (asdiv.ASDIV, TRAIN, MIRROR):
        sources.pop(path, None)
    keys = {gsm.rate.diag.words(q) for values in sources.values() for q in values if q}
    shapes = {gsm.template(q) for q in keys}
    grams = set().union(*(gsm.rate.diag.grams(q) for q in keys))
    return {str(p): sha(p) for p in sorted(sources)}, keys, shapes, grams


def select(rows, quotas, group, keys, shapes, grams, salt):
    selected, counts, rejected = [], Counter(), Counter()
    for row in sorted(rows, key=lambda r: sha256(f"{SALT}/{salt}/{r['id']}".encode()).digest()):
        kind = row[group]
        if counts[kind] >= quotas[kind]:
            continue
        key = gsm.rate.diag.words(row["question"])
        shape, pieces = gsm.template(key), gsm.rate.diag.grams(key)
        if key in keys or shape in shapes or pieces & grams:
            rejected[kind] += 1
            continue
        selected.append(row)
        counts[kind] += 1
        keys.add(key)
        shapes.add(shape)
        grams.update(pieces)
        if counts == quotas:
            return selected, dict(rejected)
    raise ValueError(f"Disjoint {salt} quotas were not met: {dict(counts)} vs {quotas}")


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan

    previous = panel.freeze()
    baseline, joint, teacher = previous["baseline"], read(JOINT), previous["models"]["math31"]
    if baseline["parameters"] != PARAMETERS or joint["parameters"] != PARAMETERS:
        raise ValueError("The fixed checkpoints must have the same native parameter count")
    if previous["stops"] != STOPS:
        raise ValueError("Unexpected native stop set")
    verify(asdiv.ASDIV, asdiv.ASDIV_SHA256)
    verify(TRAIN, TRAIN_SHA)
    pins, keys, shapes, grams = history()
    asdiv_cases, drop_asdiv = select(list(asdiv.math_pool([])), {"3": 9, "4": 5, "5": 2, "6": 4}, "grade",
                                     keys, shapes, grams, "asdiv")
    for row in asdiv_cases:
        row.update(id="ASDiv-"+row["id"], source="ASDiv", grade="ASDiv-"+row["grade"])
    source_cases = []
    for subject, digest in parsing.SOURCES.items():
        path = parsing.DATA / f"{subject}.parquet"
        verify(path, digest)
        pins[str(path)] = digest
        for i, row in enumerate(pq.read_table(path, columns=["problem", "solution", "level"]).to_pylist()):
            level = row["level"]
            if level not in {"Level 3", "Level 4", "Level 5"} or "[asy]" in row["problem"]:
                continue
            answer = parsing.gold(row["solution"])
            if answer is not None:
                source_cases.append({"id": f"MATH-{subject}-{i}", "question": row["problem"],
                                     "answer": str(answer), "grade": f"MATH-{level[-1]}",
                                     "source": "MATH", "subject": subject})
    math_cases, drop_math = select(source_cases, {f"MATH-{i}": 24 for i in (3,4,5)}, "grade",
                                   keys, shapes, grams, "math")
    holdout = asdiv_cases + math_cases

    sources = gsm.author_train()
    candidate = []
    for i, item in enumerate(sources):
        answer = item["answer"].rpartition("####")[2].strip()
        equations = gsm.verified_steps(item["answer"])
        if len(equations) < 3 or not answer:
            continue
        try:
            value = str(Fraction(answer.replace(",", "")))
        except (ValueError, ZeroDivisionError):
            continue
        candidate.append({"id": f"gsm-author-train-{i}", "question": item["question"], "answer": value,
                          "steps": len(equations), "step_stratum": "3" if len(equations) == 3 else "4+"})
    support, drop_support = select(candidate, {"3": 8, "4+": 8}, "step_stratum", keys, shapes, grams, "support")
    tok = Tokenizer.from_file(str(Path(baseline["path"]) / "tokenizer.json"))
    other = Tokenizer.from_file(str(Path(teacher["path"]) / "tokenizer.json"))
    aliases = set(previous["alias_ids"]["math31"])
    for row in holdout+support:
        row["prompt"] = PROMPT + row["question"].strip() + "\n"
        row["input_ids"] = tok.encode(row["prompt"], add_special_tokens=False).ids
        row["gold"] = str(Fraction(row["answer"]))
        if aliases.intersection(row["input_ids"]) or row["input_ids"] != other.encode(row["prompt"],
                                                                                     add_special_tokens=False).ids:
            raise ValueError(f"Tokenizer coordinate mismatch at {row['id']}")
    paths = (Path(__file__), asdiv.ASDIV, TRAIN, JOINT, panel.LOCK, Path(asdiv.__file__), Path(gsm.__file__),
             Path(parsing.__file__), Path("src/drydistill/olmo_rope.py"))
    pins.update({str(p): sha(p) for p in paths})
    models = {"baseline": baseline, "joint": joint, "native_math": teacher}
    protocol = {"pins": pins, "upstream": {"asdiv_revision": asdiv.ASDIV_REVISION, "train_sha256": TRAIN_SHA},
                "models": models, "holdout": holdout, "support": support,
                "filtered_before_stratum_filled": {"ASDiv": drop_asdiv, "MATH": drop_math, "support": drop_support},
                "batch": BATCH, "cap": CAP, "stops": STOPS, "devices": [3,4], "strata": "source and grade/level",
                "primary": "Unforced exact rational and natural EOS within fixed BF16 768 tokens; paired question "
                           "bootstrap stratified by grade. Same checkpoint with different device is never contrasted "
                           "against a different checkpoint. No reference answers are part of the model input.",
                "exposure": "Exclude normalized exact prompts, number-masked templates, and any normalized 8-gram "
                            "shared with recovered project prompts or inside the selected cohorts. Official author "
                            "datasets may still have been seen in model pretraining. Freeze before any inference."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, protocol)
    print("frozen", len(holdout), len(support), len(pins), sha(LOCK), flush=True)
    return protocol


def spec_for(plan, role):
    return read(MATH) if role == "math_release" else plan["models"][role]


def open_model(plan, role, device):
    spec = spec_for(plan, role)
    if role == "native_math":
        return panel.open_role({"models": {"math31": spec}}, "math31", device)
    net = panel.oracle.parent.open_model(spec, device)
    if net.dtype != torch.bfloat16 or sum(p.numel() for p in net.parameters()) != PARAMETERS:
        raise ValueError("Wrong fixed physical model loaded")
    return net, Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))


def score(tok, q, suffix):
    index = next((j for j, k in enumerate(suffix) if k in STOPS), None)
    tokens = suffix[:index]
    answer = parsing.final_rational(tok.decode(tokens, skip_special_tokens=False).rsplit("</think>", 1)[-1])
    correct = answer is not None and str(answer) == q["gold"]
    eos = None if index is None else suffix[index]
    return {"id": q["id"], "tokens": tokens, "terminal": eos, "correct": correct,
            "strict": correct and eos is not None, "answer": None if answer is None else str(answer)}


def run_batch(net, tok, cases, device):
    cap = CAP
    pad = net.config.pad_token_id
    config = GenerationConfig(max_new_tokens=cap, do_sample=False, pad_token_id=pad,
                              eos_token_id=STOPS, use_cache=True)
    widths = max(len(q["input_ids"]) for q in cases)
    prefix = [[pad]*(widths-len(q["input_ids"]))+q["input_ids"] for q in cases]
    mask = [[0]*(widths-len(q["input_ids"]))+[1]*len(q["input_ids"]) for q in cases]
    native = net.generate(input_ids=torch.tensor(prefix, device=device),
                          attention_mask=torch.tensor(mask, device=device), generation_config=config).tolist()
    if any(x[:widths] != p for x,p in zip(native, prefix, strict=True)):
        raise ValueError("Frozen prompt altered by native generation")
    return [score(tok, q, out[widths:]) for q,out in zip(cases, native, strict=True)]


def cases_on(plan, split, gpu):
    return plan[split][gpu-3::2] if split == "holdout" else plan[split]


def raw_path(role, split, gpu):
    return WORK / f"{role}_{split}_gpu{gpu}.json"


@torch.inference_mode()
def evaluate(plan, role, split, gpu):
    destination = raw_path(role, split, gpu)
    if destination.exists():
        checked(plan, role, split, gpu)
        return
    if role == "native_math" and split == "holdout":
        raise ValueError("The teacher's only registered use is support")
    cases = cases_on(plan, split, gpu)
    device = torch.device(f"cuda:{gpu}")
    net, tok = open_model(plan, role, device)
    results = []
    with olmo_layer_rope(net):
        for offset in range(0, len(cases), BATCH):
            results.extend(run_batch(net, tok, cases[offset:offset+BATCH], device))
            print(role, split, gpu, len(results), len(cases), flush=True)
    write_json(destination, {"protocol_sha256": sha(LOCK), "spec_sha256": object_hash(spec_for(plan, role)),
                             "role": role, "split": split, "gpu": gpu, "rows": results})
    print("finished", role, split, gpu, sha(destination), flush=True)


def object_hash(item):
    return sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked(plan, role, split, gpu):
    item = read(raw_path(role, split, gpu))
    rows = item["rows"]
    cases = cases_on(plan, split, gpu)
    if ((item["role"], item["split"], item["gpu"], item["protocol_sha256"], item["spec_sha256"]) !=
            (role, split, gpu, sha(LOCK), object_hash(spec_for(plan, role))) or
            [x["id"] for x in rows] != [x["id"] for x in cases]):
        raise ValueError("Raw evaluation does not match its frozen model/cases/device")
    for row in rows:
        if (row["strict"] != (row["correct"] and row["terminal"] is not None) or
                (row["terminal"] is None and len(row["tokens"]) != CAP) or
                (row["terminal"] is not None and (row["terminal"] not in STOPS or len(row["tokens"]) >= CAP))):
            raise ValueError(f"Bad natural score or terminal in {row['id']}")
    return rows


def compare(plan):
    roles = ["baseline", "joint"]
    if MATH.exists() and all(raw_path("math_release", "holdout", g).exists() for g in (3,4)):
        roles.append("math_release")
    cards, paired = {}, {}
    for role in roles:
        cards[role] = {x["id"]: x for gpu in (3,4) for x in checked(plan, role, "holdout", gpu)}
    for role in roles[1:]:
        source = "baseline" if role == "joint" else "joint"
        metrics = {}
        rng = np.random.default_rng(1717065)
        order = {grade: [q["id"] for q in plan["holdout"] if q["grade"] == grade]
                 for grade in sorted({q["grade"] for q in plan["holdout"]})}
        for metric in ("strict", "correct", "natural_eos"):
            get = (lambda r: r["terminal"] is not None) if metric == "natural_eos" else (lambda r: r[metric])
            strata = [np.array([int(get(cards[role][i]))-int(get(cards[source][i])) for i in ids])
                      for ids in order.values()]
            delta = np.concatenate(strata)
            samples = np.concatenate([x[rng.integers(len(x), size=(20_000,len(x)))] for x in strata], axis=1)
            metrics[metric] = {"count_before": sum(get(x) for x in cards[source].values()),
                               "count_after": sum(get(x) for x in cards[role].values()),
                               "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
                               "pp": float(100*delta.mean()),
                               "ci95_pp": (100*np.quantile(samples.mean(axis=1), [.025,.975])).tolist()}
        same = [i for i,x in cards[role].items()
                if (x["tokens"],x["terminal"]) == (cards[source][i]["tokens"],cards[source][i]["terminal"])]
        by_source = {subset: {"n": len(ids), "strict_before": sum(cards[source][i]["strict"] for i in ids),
                              "strict_after": sum(cards[role][i]["strict"] for i in ids),
                              "same_generation_with_terminal": len(set(ids)&set(same))}
                     for subset in ("MATH", "ASDiv")
                     for ids in [[q["id"] for q in plan["holdout"] if q["source"] == subset]]}
        paired[f"{role}_vs_{source}"] = metrics | {"by_source": by_source, "same_generation_with_terminal": len(same),
                                                   "different_ids": sorted(cards[role].keys()-set(same))}
    receipts = {f"{r}_gpu{g}": sha(raw_path(r,"holdout",g)) for r in roles for g in (3,4)}
    result = {"protocol_sha256": sha(LOCK), "n": len(plan["holdout"]), "pairs": paired, "raw_sha256": receipts}
    write_json(REPORT / "paired.json", result)
    print(result, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "holdout", "support", "compare"))
    cli.add_argument("--gpu", choices=(3,4), type=int)
    cli.add_argument("--role", choices=ROLES+ ("fixed_pair",))
    args = cli.parse_args()
    plan = freeze()
    if args.phase == "freeze":
        return
    if args.phase == "compare":
        compare(plan)
        return
    if args.gpu is None or args.role is None:
        cli.error("Evaluation requires a specific role and device")
    with (WORK.parents[3] / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.gpu)
        torch.set_float32_matmul_precision("highest")
        for role in (("baseline","joint") if args.role == "fixed_pair" else (args.role,)):
            evaluate(plan, role, args.phase, args.gpu)


if __name__ == "__main__":
    main()
