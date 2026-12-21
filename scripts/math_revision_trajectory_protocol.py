"""Freeze and run disjoint trajectories for revised-anchor weight selection."""

import argparse
import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pyarrow as pa
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt
from scripts import eval_math_delta_code_revision as previous
from scripts import eval_math_delta_gsm1k as gsm1k
from scripts import math_counterfactual_protocol as replay
from scripts.eval_math_code_external import check
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_code_revision_diagnostic import grams, words

FOLDER = REPORTS / "math_revision_trajectory"
WORK = Path("results/ifeval_fusion/math_revision_trajectory")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_revision_trajectory")
LOCK = FOLDER / "protocol.json"
DATA = Path("data/diagnostics")
TRAIN_MATH = DATA / "gsm8k_author_train.jsonl"
MBPP = DATA / "mbpp_author_full.jsonl"
MODELS = {"code": Path("data/models/olmo-code31"), "math": Path("data/models/olmo-math31"),
          "legacy": Path("data/models/olmo-code")}
COUNTS = {"trace": (56, 20), "development": (48, 24), "reserve": (96, 36)}
CODE_RANGES = {"trace": (601, 974), "development": (511, 600), "reserve": (11, 510)}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fields(obj):
    if isinstance(obj, list):
        for child in obj:
            yield from fields(child)
    if isinstance(obj, dict):
        for key, child in obj.items():
            if key in {"question", "problem", "prompt"} and isinstance(child, str):
                yield child
            elif isinstance(child, (dict, list)):
                yield from fields(child)


def normalized(question):
    tokens = words(question)
    return tuple("<number>" if token.isdecimal() else token for token in tokens)


def make_cohort(settings, tokenizer):
    previous_files = sorted(REPORTS.glob("*lock.json"))
    previous_files += [REPORTS / "math_qk_verified_transfer_selection.json", gsm1k.LOCK]
    formal_files = [DATA / f"{name}.jsonl" for name in ("gsm8k", "gsm_diag", "gsmhardv2", "humaneval", "mbpp_diag")]
    previous_texts = [q for path in previous_files for q in fields(read_json(path))]
    previous_texts.extend(q for path in formal_files for q in fields(lines(path)))
    verify(gsm1k.SOURCE, gsm1k.SOURCE_SHA)
    previous_texts.extend(pa.ipc.open_stream(pa.memory_map(str(gsm1k.SOURCE))).read_all()["question"].to_pylist())
    seen = {normalized(q) for q in previous_texts}
    blocked = set().union(*(grams(words(q)) for q in previous_texts))
    arith = []
    for i, sample in enumerate(lines(TRAIN_MATH)):
        explanation, marker, answer = sample["answer"].rpartition("####")
        try:
            number = Decimal(answer.strip().replace(",", ""))
        except InvalidOperation:
            continue
        if marker and number.is_finite():
            arith.append({"id": f"gsm8k-public-train-{i}", "task": "gsm_diag", "question": sample["question"],
                          "answer": str(number), "author_steps": explanation.count("<<")})
    code = [{"id": f"mbpp-author-{item['task_id']}", "task": "mbpp_diag", "question": item["text"].strip(),
             "tests": item["test_list"], "reference": item["code"], "official_id": item["task_id"]}
            for item in lines(MBPP) if not item["test_setup_code"].strip() and len(item["test_list"]) >= 2]

    def sample(pool, stage, count, test_reference=False):
        def rank(row):
            seed = f"drydistill/revision-path-v1/{stage}/{row['id']}"
            return hashlib.sha256(seed.encode()).digest()

        chosen = []
        for row in sorted(pool, key=rank):
            shape, common = normalized(row["question"]), grams(words(row["question"]))
            if not shape or shape in seen or common & blocked:
                continue
            if test_reference and check(row["reference"], row["tests"]) != "pass":
                continue
            row = {k: v for k, v in row.items() if k != "reference"}
            text, limit = prompt(row, settings)
            chosen.append({"row": row, "input": tokenizer.encode(text, add_special_tokens=False).ids, "limit": limit})
            seen.add(shape)
            blocked.update(common)
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError(f"Insufficient deduplicated rows in {stage}: {len(chosen)}/{count}")
        return chosen

    cohorts = {}
    for stage, (nm, nc) in COUNTS.items():
        trace = stage == "trace"
        math_pool = [r for r in arith if not trace or r["author_steps"] >= 3]
        low, high = CODE_RANGES[stage]
        code_pool = [r for r in code if low <= r["official_id"] <= high]
        cohorts[stage] = sample(math_pool, stage, nm) + sample(code_pool, stage, nc, test_reference=True)
    return cohorts, {str(p): sha(p) for p in [*previous_files, *formal_files, gsm1k.SOURCE]}


def freeze():
    if LOCK.exists():
        result = read_json(LOCK)
        for path, digest in result["source_files"].items():
            verify(Path(path), digest)
        for role, digest in result["models"].items():
            verify(MODELS[role] / "source.json", digest)
        return result
    original = read_json(previous.LOCK)
    settings = original["common_settings"]["config"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    cohort, exclusions = make_cohort(settings, tok)
    result = {"source_files": {str(p): sha(p) for p in (Path(__file__), TRAIN_MATH, MBPP, previous.LOCK,
               Path(settings["tokenizer"]), Path(replay.__file__), Path("src/drydistill/generation.py"),
               Path("src/drydistill/code_test.py"), Path("src/drydistill/olmo_decode.py"))},
              "excluded_sources": exclusions, "cohorts": cohort, "settings": settings,
              "models": {r: sha(p / "source.json") for r, p in MODELS.items()},
              "split": "GSM8K author train only. MBPP train for construction, validation for development, test reserve. "
              "Exclude prior prompts and match whole prompts with all numeric tokens masked.",
              "fitting": "Fit only in trace. Use natural correct Math completions opposite true anchor failures; "
              "preserve independent anchor math completions and passing programs in the trace guards.",
              "admission": "Both development and reserve: strictly higher raw or natural math, neither lower, "
              "execution count at least anchor, and raw/execution macro strictly higher than both teachers."}
    FOLDER.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, result)
    return result


def receipt(role):
    return MODELS[role] / "source.json" if role in MODELS else ARTIFACTS / role / "fusion.json"


def records(stage, role, frozen):
    rows = frozen["cohorts"][stage]
    return [r for r in rows if r["row"]["task"] == "gsm_diag"] if stage == "trace" and role == "math" else rows


def checked(stage, role):
    path = WORK / f"{stage}_{role}.json"
    data = read_json(path)
    verify(LOCK, data["protocol_sha256"])
    verify(receipt(role), data["model_sha256"])
    return data


def verify_checkpoint(role, frozen):
    manifest = receipt(role)
    d = read_json(manifest)
    if role in MODELS:
        verify(manifest, frozen["models"][role])
        shards = {v["path"]: v["lfs"]["oid"] for v in d["entries"] if v["path"].endswith(".safetensors")}
    else:
        verify(LOCK, d["lock_sha256"])
        shards = d["shards"] | d["extra_files"]
    for file, digest in shards.items():
        verify(manifest.parent / file, digest)
    return sha(manifest)


@torch.inference_mode()
def run(stage, role, device):
    frozen = freeze()
    path = WORK / f"{stage}_{role}.json"
    if path.exists():
        checked(stage, role)
        return
    identity = verify_checkpoint(role, frozen)
    torch.cuda.set_device(device)
    model = load_model(receipt(role).parent, device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("different physical model budget")
    tokenizer = Tokenizer.from_file(frozen["settings"]["tokenizer"])
    inputs = records(stage, role, frozen)
    rows, preflight = replay.generate(model, inputs, tokenizer, frozen["settings"])
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(path, {"protocol_sha256": sha(LOCK), "model_sha256": identity, "device": device,
                      "preflight": preflight, "input_positions": sum(len(r["input"]) for r in inputs),
                      "generated_positions": sum(r["total_new"] for r in rows), "rows": rows})
    print(stage, role, len(rows), preflight, sha(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", *COUNTS))
    parser.add_argument("role", nargs="?")
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
        print(sha(LOCK), flush=True)
    elif args.role is None:
        parser.error("a model role is required for evaluation")
    else:
        run(args.stage, args.role, args.device)
