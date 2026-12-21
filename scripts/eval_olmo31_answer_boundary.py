"""Test a physical EOS-row update on independent short mathematics rollouts."""

import argparse
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fixed_late_merge as original
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import eval_olmo31_fusion_hard_math as rational
from scripts import math_revision_trajectory_protocol as archived
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = trial.REPORT / "answer_boundary"
WORK = trial.WORK / "answer_boundary"
LOCK = REPORT / "protocol.json"
DATA = Path("data/diagnostics")
TRAIN = archived.TRAIN_MATH
SPLITS = {"fit": 48, "shadow": 24, "independent": 64}
BASELINES = ("fusion", "code", "math")
VARIANTS = ("boundary", "control", "uniform")
EOS = 100257
FORMAT = re.compile(
    r"(?:^|\n)[ \t]*(?:\*\*)?(?:final[ \t]+answer|answer)[ \t]*:[ \t]*(?:\*\*)?"
    r"|\bthe[ \t]+(?:final[ \t]+)?answer[ \t]+is\b",
    re.IGNORECASE,
)
read = trial.previous.read


def boundary(text, resolved):
    """Keep an explicit answer at the current prefix end, rather than an earlier calculation."""
    matches = list(FORMAT.finditer(text))
    if not matches:
        return None
    tail = text[matches[-1].end() :]
    trimmed = tail.strip()
    if "\n" in trimmed or (not resolved and not tail.endswith((".", "\n"))):
        return None
    return rational.rational(trimmed)


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for filename, digest in p["sources"].items():
            verify(Path(filename), digest)
        return p
    original_settings = read(original.FORMAL)["settings"]["config"]
    references = trial.old_guard.checked()
    p0 = trial.checked()
    native = rational.independent.checkpoint_sources()
    models = dict(
        fusion=p0["models"]["fusion"],
        code=p0["models"]["code"],
        math=native["math31"] | {"parameters": trial.PARAMETERS},
    )
    toks = {role: Path(x["path"]) / "tokenizer.json" for role, x in models.items()}
    tokenizer = {role: Tokenizer.from_file(str(path)) for role, path in toks.items()}
    if any(x.id_to_token(EOS) != tokenizer["fusion"].id_to_token(EOS) for x in tokenizer.values()):
        raise ValueError("The original EOS label changed between teachers")
    prior = (DATA / "gsm8k.jsonl", DATA / "gsm_diag.jsonl", DATA / "gsmhardv2.jsonl",
             archived.LOCK, Path("reports/delta_geometry/math_delta_path_lock.json"))
    questions = []
    for source in prior:
        payload = archived.lines(source) if source.suffix == ".jsonl" else read(source)
        questions.extend(archived.fields(payload))
    seen = {archived.normalized(question) for question in questions}
    used = set().union(*(archived.grams(archived.words(question)) for question in questions))
    pool, selected = [], {}
    for i, row in enumerate(archived.lines(TRAIN)):
        _, marker, key = row["answer"].rpartition("####")
        if marker and rational.rational(key) is not None:
            pool.append({"id": f"gsm8k-public-train-{i}", "question": row["question"],
                         "answer": key.strip().replace(",", ""), "task": "gsm8k"})
    for split, count in SPLITS.items():
        selected[split] = []
        for row in sorted(pool, key=lambda x: sha256(f"answer-boundary-20261219-v1/{split}/{x['id']}".encode()).digest()):
            shape, grams = archived.normalized(row["question"]), archived.grams(archived.words(row["question"]))
            if shape in seen or grams & used:
                continue
            text, limit = prompt(row, original_settings)
            ids = tokenizer["fusion"].encode(text, add_special_tokens=False).ids
            if not all(ids == t.encode(text, add_special_tokens=False).ids for t in tokenizer.values()):
                continue
            if len(ids) + limit > 704:
                continue
            selected[split].append(row | {"input": ids, "cap": limit})
            seen.add(shape)
            used.update(grams)
            if len(selected[split]) == count:
                break
        if len(selected[split]) != count:
            raise ValueError(f"Only {len(selected[split])} disjoint {split} items")
    if original_settings["stops"] != [EOS, 100265]:
        raise ValueError("Unexpected stop protection")
    source_paths = (
        Path(__file__), original.FORMAL, trial.LOCK, trial.old_guard.LOCK, TRAIN, *prior, *toks.values(),
        Path(rational.__file__), Path("src/drydistill/generation.py"), Path("src/drydistill/olmo_decode.py"),
    )
    p = {
        "sources": {str(path): sha(path) for path in source_paths},
        "models": models, "tokenizers": {key: str(v) for key, v in toks.items()},
        "batch": 12, "context": 704, "stops": original_settings["stops"],
        "splits": selected, "code_reference_counts": dict(Counter(r["subset"] for r in references["cases"]["code"])),
        "metric": "Report original number, explicit ending, natural EOS, and jointly correct EOS, with paired intervals. "
                  "Compare strongest teacher on every paired resample. Training and measurement prompts use "
                  "original GSM8K formatting. Independent author-train items assess unseen-by-project calibration; "
                  "teacher pretraining exposure is unknown.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("answer boundary frozen", sha(LOCK), {s: len(items) for s, items in selected.items()}, flush=True)
    return p


def specification(plan, role, split):
    if role in BASELINES:
        return plan["models"][role], plan["tokenizers"][role]
    admission = read(REPORT / "shadow.json")
    verify(LOCK, admission["protocol_sha256"])
    verify(REPORT / "checkpoints.json", admission["checkpoints_sha256"])
    if not admission["passed"] or split != "independent":
        raise ValueError("No shadow-admitted candidate for independent evaluation")
    checkpoint = read(REPORT / "checkpoints.json")["models"][role]
    return checkpoint, plan["tokenizers"]["fusion"]


def model_for(plan, role, split, device):
    spec, tok = specification(plan, role, split)
    new = dict(models={role: spec}, tokenizer=tok, files={tok: plan["sources"][tok]})
    return trial.model_for(new, role, device), Tokenizer.from_file(tok), spec


def run_path(role, split):
    return WORK / f"{split}_{role}.json"


def records(plan, role, split):
    spec, _ = specification(plan, role, split)
    raw = read(run_path(role, split))
    verify(LOCK, raw["protocol_sha256"])
    if (raw["model"] != spec or raw["split"] != split or raw["role"] != role
            or Counter(r["id"] for r in raw["rows"]) != Counter(r["id"] for r in plan["splits"][split])):
        raise ValueError(f"Wrong native rollout source for {role}/{split}")
    return raw["rows"]


@torch.inference_mode()
def run(role, split, device):
    p = freeze()
    if split != "independent" and role != "fusion":
        raise ValueError("Only the anchor generates fitting and shadow paths")
    out = run_path(role, split)
    if out.exists():
        records(p, role, split)
        return
    started = monotonic()
    model, tok, spec = model_for(p, role, split, device)
    witness = WitnessTokenizer(tok)
    cases = [(item, item["input"], item["cap"]) for item in p["splits"][split]]
    rows = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=p["batch"], context=p["context"])
        preflight = decoder.verify(cases[0][1][:48])
        if not all(preflight["top1"]):
            raise ValueError(f"Native BF16 cache preflight disagrees for {role}")
        for case, text, n, finish in decoder.generate(cases, p["stops"], witness, lambda *_: False):
            ids = list(witness.ids)
            if len(ids) != n or set(ids) & set(p["stops"]) or (finish == "length") != (n == case["cap"]):
                raise ValueError("Missing native token witness")
            correct = bool(score(case, text)["correct"])
            gold = rational.rational(case["answer"])
            rows.append(dict(id=case["id"], tokens=ids, finish=finish, text=text, correct=correct,
                             strict=correct and finish == "eos", explicit=boundary(text, True) == gold))
            if len(rows) % 12 == 0:
                print(split, role, len(rows), len(cases), round(monotonic() - started, 1), flush=True)
    write_json(out, dict(protocol_sha256=sha(LOCK), role=role, split=split, model=spec, preflight=preflight, rows=rows))
    records(p, role, split)
    print(role, split, len(rows), {key: sum(x[key] for x in rows) for key in ("correct", "strict", "explicit")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    job = stages.add_parser("run")
    job.add_argument("role", choices=BASELINES + VARIANTS)
    job.add_argument("split", choices=SPLITS)
    job.add_argument("device")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.role, args.split, args.device)
