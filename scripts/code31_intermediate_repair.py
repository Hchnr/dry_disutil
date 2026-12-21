"""Freeze and score a static Code3.1 intermediate arithmetic repair."""
import argparse
import gc
import json
import re
import time
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import load_rows, prompt
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as counter
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import arithmetic, events

PLAN = Path("configs/code31_intermediate_repair.json")
LOCK = REPORTS / "code31_intermediate_repair_lock.json"
WORK = Path("results/ifeval_fusion/code31_intermediate_repair")
ENTITIES = Path("/tmp/dry_disutil_20261218/code31_intermediate_repair")
TRAIN = Path("data/diagnostics/gsm8k_author_train.jsonl")
TRAIN_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
CODE, MATH = "olmo-code31", "olmo-math31"


def words(text):
    return re.findall(r"\w+", text.casefold())


def grams(text):
    toks = words(text)
    return set(zip(*(toks[offset:] for offset in range(8))))


def questions(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get("question"), str):
            yield obj["question"]
        for val in obj.values():
            yield from questions(val)
    elif isinstance(obj, list):
        for val in obj:
            yield from questions(val)


def certificate(text, answer):
    return any(e["category"] == "explicit_final" for e in events(text, answer))


def whole(record):
    return bool(record["correct"] and record["finish"] != "length")


def strict(record, answer):
    return whole(record) and certificate(record["text"], answer)


def freeze():
    if LOCK.exists():
        locked = read_json(LOCK)
        for file, digest in locked["inputs"].items():
            verify(file, digest)
        return locked
    cfg = read_json(PLAN)
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    native = {name: Tokenizer.from_file(f"data/models/{name}/tokenizer.json") for name in cfg["sources"]}
    for name, digest in cfg["sources"].items():
        verify(Path("data/models") / name / "source.json", digest)
    lock_files = sorted(path for path in REPORTS.glob("*lock.json") if path != LOCK)
    eval_files = [Path("data/diagnostics") / f"{name}.jsonl" for name in ("gsm8k", "gsm_diag", "humaneval", "mbpp_diag")]
    prior = {row["question"] for name in ("gsm8k", "gsm_diag", "humaneval", "mbpp_diag") for row in load_rows(name)}
    for source in lock_files:
        prior.update(questions(read_json(source)))
    svamp = Path("data/diagnostics/svamp.json")
    prior.update(r["Body"] + " " + r["Question"] for r in read_json(svamp))
    prior_exact = {" ".join(words(text)) for text in prior}
    prior_grams = set().union(*(grams(text) for text in prior))

    def pack(row):
        txt, limit = prompt(row, settings)
        ids = tok.encode(txt, add_special_tokens=False).ids
        if any(ids != encoder.encode(txt, add_special_tokens=False).ids for encoder in native.values()):
            raise ValueError(f"Teacher tokenizers differ on {row['id']}")
        return {"row": row, "input": ids, "limit": limit}

    def authored(stage):
        programs = []
        for row in cfg[f"{stage}_code"]:
            question = f'def {row["signature"]}:\n    """{row["description"]}"""\n'
            programs.append(dict(id=row["id"], question=question, tests=row["tests"], task="humaneval"))
        math = [dict(id=i, question=q, answer=str(a), task="gsm_diag")
                for i, q, a in cfg.get(f"{stage}_math", [])]
        return [pack(row) for row in math + programs]

    groups = {stage: authored(stage) for stage in ("guard", "development", "independent")}
    new_texts = [c["row"]["question"] for group in groups.values() for c in group]
    new_ids = [c["row"]["id"] for group in groups.values() for c in group]
    if len(set(new_ids)) != len(new_ids):
        raise ValueError("Duplicate authored ID")
    for txt in new_texts:
        normalized = " ".join(words(txt))
        if normalized in prior_exact or grams(txt) & prior_grams:
            raise ValueError(f"Authored prompt overlaps archived set: {txt}")
        prior_exact.add(normalized)
        prior_grams.update(grams(txt))
    verify(TRAIN, TRAIN_SHA)
    pool = []
    for ix, line in enumerate(TRAIN.read_text().splitlines()):
        case = json.loads(line)
        txt = case["question"]
        if " ".join(words(txt)) in prior_exact or grams(txt) & prior_grams:
            continue
        answer = case["answer"].rsplit("#### ", 1)[-1].strip()
        checked = 0
        for expr, value in re.findall(r"<<([^=<>]+)=([^<>]+)>>", case["answer"]):
            try:
                checked += arithmetic(expr) == arithmetic(value)
            except (ValueError, TypeError, SyntaxError, ZeroDivisionError):
                continue
        if checked < 3 or not re.fullmatch(r"-?\d+(?:,\d{3})*", answer):
            continue
        row = pack(dict(id=f"author-train-{ix}", question=txt, answer=answer, task="gsm_diag"))
        if len(row["input"]) <= 160:
            pool.append(row)
    pool.sort(key=lambda r: sha256(f"code31-intermediate/{cfg['seed']}/{r['row']['id']}".encode()).digest())
    selected = []
    for row in pool:
        row_grams = grams(row["row"]["question"])
        if prior_grams & row_grams:
            continue
        prior_grams.update(row_grams)
        selected.append(row)
        if len(selected) == cfg["pool_math"]:
            break
    if len(selected) != cfg["pool_math"]:
        raise ValueError(f"Too few distinct training rows: {len(selected)}")
    code_files = ["generation.py", "olmo_decode.py", "olmo_rope.py", "code_test.py", "_isolated_python.py"]
    inputs = [
        Path(__file__), PLAN, TRAIN, diagnostic.LOCK, Path(settings["tokenizer"]), svamp,
        *eval_files, *lock_files, *(Path("src/drydistill") / f for f in code_files),
        *(Path("scripts") / f for f in ("math_counterfactual_protocol.py", "math_natural_finalization.py")),
        *(Path("data/models") / n / f for n in cfg["sources"] for f in ("source.json", "tokenizer.json")),
    ]
    locked = {
        "inputs": {str(path): sha(path) for path in inputs},
        "cohort": groups | {"pool": selected}, "settings": settings,
        "discovery_train_source_revision": "3101c7d5072418e28b9008a6636bde82a006892c",
        "candidate_gate": "No lost Code executing program or strict completed math ID in development; one new strict completed math; at most mirror comparison only.",
        "label_preference": "On-policy Code wrong equation first; if fewer than three usable labels, consider teacher-language Math equations at which Code prefers a wrong integer and Math prefers the checked local value. Both exclude final and last 16 tokens.",
        "guard_rule": "Shortest four passing new Code programs and three shortest Code strict completed train mathematic outputs, all their natural causal states. Code and Maths gate separately; no EOS row edit.",
        "control_rule": "Same lexical rows, mirrored closed form mapped to equal actual squared BF16 displacement. Evaluate both regardless of outcomes where physical vectors feasible.",
        "training_question_comparisons": len(prior), "train_pre_dedup_candidates": len(pool),
    }
    write_json(LOCK, locked)
    return locked


def receipt(role):
    return (Path("data/models") / role / "source.json" if role in (CODE, MATH)
            else ENTITIES / role / "fusion.json")


def read_run(stage, role):
    result = read_json(WORK / f"{stage}_{role}.json")
    if (result["lock_sha256"], result["checkpoint_sha256"]) != (sha(LOCK), sha(receipt(role))):
        raise ValueError(f"Run digest mismatch in {stage} {role}")
    return result


@torch.inference_mode()
def run(stage, role, device):
    locked = freeze()
    cfg = read_json(PLAN)
    if stage == "discovery":
        rows = locked["cohort"]["pool"]
        if role == CODE:
            rows = rows + locked["cohort"]["guard"]
        else:
            if role != MATH:
                raise ValueError(role)
            existing = {r["id"]: r for r in read_run(stage, CODE)["rows"]}
            rows = [c for c in rows if not whole(existing[c["row"]["id"]])]
    else:
        rows = locked["cohort"][stage]
    WORK.mkdir(parents=True, exist_ok=True)
    outfile = WORK / f"{stage}_{role}.json"
    if outfile.exists():
        print(stage, role, len(read_run(stage, role)["rows"]), sha(outfile), flush=True)
        return
    if role not in cfg["sources"]:
        manifest = read_json(receipt(role))
        verify(LOCK, manifest["lock_sha256"])
        for filename, digest in manifest["shards"].items():
            verify(receipt(role).parent / filename, digest)
    torch.cuda.set_device(device)
    torch.manual_seed(locked["settings"]["seed"])
    torch.set_num_threads(4)
    print(stage, role, "loading", len(rows), flush=True)
    started = time.monotonic()
    model = load_model(receipt(role).parent, device)
    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != 7_298_011_136:
        raise ValueError("Changed parameter count")
    rows, preflight = counter.generate(model, rows, Tokenizer.from_file(locked["settings"]["tokenizer"]),
                                       locked["settings"])
    verify(__file__, locked["inputs"][__file__ if __file__ in locked["inputs"] else "scripts/code31_intermediate_repair.py"])
    write_json(outfile, {
        "lock_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt(role)),
        "rows": rows, "preflight": preflight, "seconds": time.monotonic() - started, "parameters": parameter_count,
    })
    print(stage, role, len(rows), sha(outfile), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "discovery", "development", "independent"))
    parser.add_argument("role", nargs="?")
    parser.add_argument("--device", default="cuda:4")
    cli = parser.parse_args()
    if cli.stage == "freeze":
        frozen = freeze()
        print(sha(LOCK), {k: len(g) for k, g in frozen["cohort"].items()})
    else:
        run(cli.stage, cli.role, cli.device)
