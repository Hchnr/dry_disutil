"""Learn a bounded math readout edit at cloned native forks, then score disjoint arithmetic."""

import argparse
import ast
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import fcntl
import numpy as np
import pyarrow.parquet as pq
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_reciprocal_numeric_holdout as bench
from scripts import fit_olmo3_reciprocal_teacher_readout as guards
from scripts import olmo3_execution_panel_fit as solver
from scripts.ifeval_run import sha, verify, write_json

REPORT = bench.ROOT / "short_math_action_transfer"
WORK = bench.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
CANDIDATE = REPORT / "candidate.json"
PANEL, GSM, MATH, ASDIV = bench.panel, bench.gsm, bench.parsing, bench.asdiv
ROLES = ("student", "math31", "think", "candidate")
PROMPT = ("Solve the problem with a short calculation. Finish with the exact numeric value in the form "
          "Answer: <number> on the final line, then stop.\n\n")
CAP = 256
BATCH = 8
CONFIG = {"margin": 0.25, "guard": 0.125, "max_rounds": 16, "row_relative_limit": 0.12}
TARGETS = {"max_rank": 8, "max_gap": 4.0, "max_proposals": 6, "max_witnesses": 8}
HEAD = "lm_head.weight"


def asdiv_rows():
    verify(ASDIV.ASDIV, ASDIV.ASDIV_SHA256)
    for case in ASDIV.ElementTree.parse(ASDIV.ASDIV).findall(".//Problem"):
        lhs, equal, rhs = case.findtext("Formula", "").partition("=")
        answer = ASDIV.DECIMAL.fullmatch(case.findtext("Answer", "").strip().replace(",", ""))
        if not equal or not answer or "=" in rhs or case.get("Grade") not in {"2", "3", "4", "5", "6"}:
            continue
        try:
            value, operations = ASDIV.expression(ast.parse(lhs.strip(), mode="eval").body)
            if operations == 0 or value != Fraction(rhs.strip()) or value != Fraction(answer[1]):
                continue
        except (ValueError, SyntaxError, ZeroDivisionError):
            continue
        question = f"{case.findtext('Body').strip()} {case.findtext('Question').strip()}"
        yield {"id": f"ASDiv-{case.attrib['ID']}", "source": "ASDiv", "question": question,
               "gold": str(value), "stratum": f"ASDiv-{min(operations, 2)}", "operations": operations}


def freeze():
    if LOCK.exists():
        plan = bench.read(LOCK)
        for item, digest in plan["pins"].items():
            verify(Path(item), digest)
        return plan
    panel = PANEL.freeze()
    sources = GSM.author_train()
    old_files, keys, shapes, grams = bench.history()
    files = {Path(name) for name in old_files if REPORT not in Path(name).parents}
    old = bench.freeze()
    for case in old["support"] + old["holdout"]:
        normalized = GSM.rate.diag.words(case["question"])
        keys.add(normalized)
        shapes.add(GSM.template(normalized))
        grams.update(GSM.rate.diag.grams(normalized))
    originals = []
    for index, row in enumerate(sources):
        count = len(GSM.verified_steps(row["answer"]))
        if count < 2:
            continue
        try:
            value = Fraction(row["answer"].rpartition("####")[2].strip().replace(",", ""))
        except (ValueError, ZeroDivisionError):
            continue
        originals.append({"id": f"gsm-author-train-{index}", "question": row["question"],
                          "gold": str(value), "source": "GSM8K author-train", "stratum": min(count, 3),
                          "verified_equations": count})
    support, support_drops = bench.select(originals, {2: 12, 3: 12}, "stratum", keys, shapes, grams,
                                           "short-math-action-v1-support")
    elementary, elementary_drops = bench.select(list(asdiv_rows()), {"ASDiv-1": 16, "ASDiv-2": 8},
                                                "stratum", keys, shapes, grams, "short-math-action-v1-asdiv")
    hard = []
    for subject, digest in MATH.SOURCES.items():
        path = MATH.DATA / f"{subject}.parquet"
        verify(path, digest)
        files.add(path)
        for index, row in enumerate(pq.read_table(path, columns=["problem", "solution", "level"]).to_pylist()):
            level = row["level"]
            if level not in {"Level 1", "Level 2"} or "[asy]" in row["problem"]:
                continue
            value = MATH.gold(row["solution"])
            if value is not None:
                hard.append({"id": f"MATH-{subject}-{index}", "source": "MATH", "question": row["problem"],
                             "gold": str(value), "stratum": f"MATH-{level[-1]}", "subject": subject})
    graded, hard_drops = bench.select(hard, {"MATH-1": 16, "MATH-2": 16}, "stratum", keys, shapes, grams,
                                      "short-math-action-v1-math")
    holdout = [q for group in zip(elementary, graded[:len(elementary)], strict=True) for q in group]
    holdout.extend(graded[len(elementary):])
    specs = {"student": bench.read(bench.JOINT), **{r: panel["models"][r] for r in ("math31", "think")}}
    if specs["student"]["parameters"] != bench.PARAMETERS:
        raise ValueError("Unexpected student parameter count")
    tokenizers = {role: Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
                  for role, spec in specs.items()}
    for case in support + holdout:
        case["prompt"] = PROMPT + case["question"].strip() + "\n\nSolution:\n"
        encodings = [tok.encode(case["prompt"], add_special_tokens=False).ids for tok in tokenizers.values()]
        if any(ids != encodings[0] for ids in encodings[1:]):
            raise ValueError(f"Tokenizer coordinates differ for {case['id']}")
        case["input_ids"] = encodings[0]
    code_selected = bench.read(bench.ROOT / "fit_protocol.json")["selected_donors"]
    code = guards.old_guards() + [q for q in panel["cases"]["adapt"] if q["id"] in code_selected]
    if len(code) != 6:
        raise ValueError("Unexpected count of already working code guards")
    files.update((Path(__file__), Path(bench.__file__), Path(GSM.__file__), Path(MATH.__file__),
                  Path(ASDIV.__file__), Path(solver.__file__), Path(guards.__file__), Path(PANEL.__file__),
                  Path("src/drydistill/olmo_rope.py"), bench.LOCK, PANEL.LOCK, bench.JOINT,
                  bench.ROOT / "fit_protocol.json", ASDIV.ASDIV))
    protocol = {"pins": {str(p): sha(p) for p in sorted(files)}, "models": specs, "support": support,
                "holdout": holdout, "code_guards": code, "alias_ids": panel["alias_ids"],
                "stops": bench.STOPS, "cap": CAP, "batch": BATCH, "fit_config": CONFIG,
                "selection": TARGETS,
                "before_quota_exclusions": {"support": support_drops, "ASDiv": elementary_drops, "MATH": hard_drops},
                "metric": "Exact rational on the final declaration and true native EOS within the frozen cap. "
                          "Also report parsed accuracy, natural EOS and cost. Official public sources are "
                          "project-disjoint by recovered normalized prompts, templates and 8-grams. Native B1 "
                          "cloned-cache counterfactuals are separate from matched batched artifact scoring.",
                "discovery": "Screen teacher independently solved, student failed support cases only. Rank "
                             "teacher top tokens on student prefix by source concurrence, native gap and offset; "
                             "try at most six distinct (offset, token) alternatives drawn from top eight and up "
                             "to a gap of four. Native and runner-up controls clone the same student cache. "
                             "Save at most eight strict teacher-over-native witness paths. Refit only proposed rows "
                             "and preserve successful math supports and six historical code guards. Run holdout "
                             "only after all candidate parameters or a negative fit outcome are fixed."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, protocol)
    print("frozen", len(support), len(holdout), len(files), sha(LOCK), flush=True)
    return protocol


def spec_for(plan, role):
    return bench.read(CANDIDATE) if role == "candidate" else plan["models"][role]


def open_role(plan, role, device):
    if role in {"math31", "think"}:
        return PANEL.open_role(plan, role, device)
    spec = spec_for(plan, role)
    net = PANEL.oracle.parent.open_model(spec, device)
    if net.dtype != torch.bfloat16 or sum(p.numel() for p in net.parameters()) != bench.PARAMETERS:
        raise ValueError("Wrong fixed physical model loaded")
    return net, Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))


def score(tok, q, suffix):
    index = next((i for i, token in enumerate(suffix) if token in bench.STOPS), None)
    tokens = suffix[:index]
    terminal = None if index is None else int(suffix[index])
    text = tok.decode(tokens, skip_special_tokens=False).rsplit("</think>", 1)[-1]
    answer = MATH.final_rational(text)
    if answer is None:
        answer = MATH.rational(text)
    correct = answer is not None and str(answer) == q["gold"]
    return {"id": q["id"], "strict": correct and terminal is not None, "correct": correct,
            "terminal": terminal, "answer": None if answer is None else str(answer), "tokens": tokens}


def run_batch(net, tok, cases, plan):
    pad = net.config.pad_token_id
    config = GenerationConfig(max_new_tokens=plan["cap"], do_sample=False, pad_token_id=pad,
                              eos_token_id=plan["stops"], use_cache=True)
    width = max(len(q["input_ids"]) for q in cases)
    padded = [[pad] * (width-len(q["input_ids"])) + q["input_ids"] for q in cases]
    masks = [[0] * (width-len(q["input_ids"])) + [1]*len(q["input_ids"]) for q in cases]
    result = net.generate(input_ids=torch.tensor(padded, device=net.device),
                          attention_mask=torch.tensor(masks, device=net.device), generation_config=config).tolist()
    if any(ids[:width] != expected for ids, expected in zip(result, padded, strict=True)):
        raise ValueError("Native evaluation changed prompt IDs")
    return [score(tok, q, ids[width:]) for q,ids in zip(cases, result, strict=True)]


def path_for(split, role, gpu):
    suffix = f"_gpu{gpu}" if split != "support" else ""
    return WORK / f"{split}_{role}{suffix}.json"


@torch.inference_mode()
def evaluate(plan, role, split, gpu):
    if split == "holdout":
        if not FIT.exists():
            raise ValueError("Seal discovery and physical fit before held-out score")
        verify(LOCK, bench.read(FIT)["protocol_sha256"])
    path = path_for(split, role, gpu)
    if path.exists():
        prior = bench.read(path)
        verify(LOCK, prior["protocol_sha256"])
        if prior["model_sha256"] != bench.object_hash(spec_for(plan, role)):
            raise ValueError("Existing model score has wrong checkpoint")
        return
    cases = plan["support"] if split == "support" else plan["holdout"][gpu-3::2]
    net, tok = open_role(plan, role, torch.device(f"cuda:{gpu}"))
    result = []
    with olmo_layer_rope(net):
        for start in range(0, len(cases), BATCH):
            result.extend(run_batch(net, tok, cases[start:start+BATCH], plan))
            print(split, role, gpu, len(result), "/", len(cases), "strict", sum(x["strict"] for x in result), flush=True)
    write_json(path, {"protocol_sha256": sha(LOCK), "model_sha256": bench.object_hash(spec_for(plan, role)),
                      "gpu": gpu, "role": role, "split": split, "rows": result})


def device_lease(gpu):
    lease = (bench.WORK.parents[3] / f"cuda{gpu}.lease").open("r+")
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.cuda.set_device(gpu)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    return lease


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "support", "discover", "fit", "holdout", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--gpu", type=int, choices=(3,4))
    args = parser.parse_args()
    plan = freeze()
    if args.step == "freeze":
        return
    if args.step == "report":
        from scripts.olmo3_short_math_action_fit import summarize
        summarize(plan)
        return
    if args.gpu is None:
        parser.error("GPU work requires --gpu")
    with device_lease(args.gpu):
        if args.step in {"support", "holdout"}:
            if args.role is None:
                parser.error("Scoring requires --role")
            evaluate(plan, args.role, args.step, args.gpu)
        elif args.step == "discover":
            from scripts.olmo3_short_math_action_fit import discover
            discover(plan, args.gpu)
        else:
            from scripts.olmo3_short_math_action_fit import fit
            fit(plan, args.gpu)


if __name__ == "__main__":
    main()
