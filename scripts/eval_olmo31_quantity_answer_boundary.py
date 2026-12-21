"""Distinguish the emitted count from natural delivery under two fixed answer framings."""

import argparse
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_quantity_retrieval_query as comparison
from scripts import olmo31_quantity_retrieval_cases as design
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_short_math_action_transfer import PROMPT as FIXED_MATH_PREFIX

REPORT = design.REPORT / "answer_boundary"
LOCK = REPORT / "protocol.json"
CASES = REPORT / "case_framing.json"
FIRST_NUMBER = re.compile(r"^\s*([+-]?\d+)(?![\d.]|,\d)")
ORIGINAL_SUFFIX = "\nReply with the requested count alone.\nCount = "


def freeze():
    if LOCK.exists():
        p = comparison.READ(LOCK)
        for key,digest in p["pins"].items():
            verify(Path(key), digest)
        return p
    natural = comparison.freeze()
    original = design.freeze()
    rows = design.load_cases(original, "held")
    vocab = [Path(original["models"][role]["path"]) / "tokenizer.json" for role in design.MODELS]
    tokenizers = [Tokenizer.from_file(str(p)) for p in vocab]
    mirrored = []
    for q in rows:
        if not q["prompt"].endswith(ORIGINAL_SUFFIX):
            raise ValueError("One source prompt lacked the frozen raw completion framing")
        prompt = FIXED_MATH_PREFIX + q["prompt"].removesuffix(ORIGINAL_SUFFIX) + "\n\nSolution:\n"
        ids = tokenizers[0].encode(prompt, add_special_tokens=False).ids
        if any(tok.encode(prompt, add_special_tokens=False).ids != ids for tok in tokenizers[1:]):
            raise ValueError("Current checkpoint tokenizer IDs changed for alternate framing")
        mirrored.append(q | {"prompt": prompt, "input_ids": ids})
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(CASES, mirrored)
    refs = (Path(__file__), comparison.LOCK, design.LOCK, Path(comparison.__file__),
            Path(original["cases"]["held"]["file"]), CASES, *vocab)
    protocol = {"pins": {str(p): sha(p) for p in refs}, "batch": natural["batch"],
                "cap": natural["cap"], "stops": natural["stops"], "models": natural["models"],
                "scope": "Diagnostic registered after the raw frozen baseline and before evaluating the second "
                         "framing. First signed integer scoring on the existing raw tokens is a content-only "
                         "metric, since the raw Count = suffix commonly elicited continued ledgers. Retest the "
                         "same facts and questions with the repository's preexisting Solution prompt using the "
                         "same 64-token cap, same physical checkpoints, and strict numerical answer plus true "
                         "natural EOS. No changes to held case order, content, or prior raw protocol."}
    write_json(LOCK, protocol)
    return protocol


@torch.inference_mode()
def run(role, gpu):
    plan = freeze()
    out = REPORT / f"{role}_solution.json"
    if out.exists():
        verify(LOCK, comparison.READ(out)["protocol_sha256"])
        return
    native = design.previous.BASE.models
    rows = comparison.READ(CASES)
    result = []
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net, tok = native.open_role(plan, role, device)
        with olmo_layer_rope(net):
            for start in range(0, len(rows), plan["batch"]):
                block = rows[start:start + plan["batch"]]
                outputs = design.previous.TRIAL.run_batch(net, tok, block, plan)
                result.extend(comparison.single_record(q, r) for q,r in zip(block, outputs, strict=True))
    write_json(out, {"protocol_sha256": sha(LOCK), "rows": result, "role": role, "gpu": gpu})
    print(role, "solution", sum(q["correct"] for q in result), sum(q["strict"] for q in result),
          sum(q["terminal"] is not None for q in result), flush=True)


def report():
    plan = freeze()
    marks = {}
    raw_files = [design.REPORT / f"{role}_held_cold.json" for role in comparison.ROLES]
    vocab = Path(plan["models"]["fixed_masked"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(vocab))
    refs = {str(LOCK): sha(LOCK), str(vocab): sha(vocab)}
    for role, path in zip(comparison.ROLES, raw_files, strict=True):
        if not path.exists():
            continue
        raw = comparison.READ(path)["rows"]
        refs[str(path)] = sha(path)
        data = {"raw": comparison.count_group(raw), "initial_full_number": {}, "natural_eos": 0}
        for key in design.previous.QUERIES:
            clauses = [q for q in raw if q["role"] == key]
            stated = []
            for q in clauses:
                match = FIRST_NUMBER.match(tok.decode(q["tokens"], skip_special_tokens=False))
                if match and int(match.group(1)) == int(q["gold"]):
                    stated.append(q["id"])
            data["initial_full_number"][key] = stated
            data["natural_eos"] += sum(q["terminal"] is not None for q in clauses)
        primary = REPORT / f"{role}_solution.json"
        if primary.exists():
            cold = comparison.READ(primary)
            verify(LOCK, cold["protocol_sha256"])
            data["solution"] = comparison.count_group(cold["rows"])
            data["solution_natural_eos"] = sum(q["terminal"] is not None for q in cold["rows"])
            refs[str(primary)] = sha(primary)
        marks[role] = data
    write_json(REPORT / "paired.json", {"pins": refs, "arms": marks})
    for role, stats in marks.items():
        print(role, {k: len(v) for k,v in stats["initial_full_number"].items()},
              stats["natural_eos"], stats.get("solution"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","run","report"))
    parser.add_argument("--role", choices=comparison.ROLES)
    parser.add_argument("--gpu", type=int, choices=(3,4))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "report":
        report()
    else:
        if args.role is None or args.gpu is None:
            parser.error("run requires role and GPU")
        run(args.role, args.gpu)
