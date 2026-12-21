"""Freeze source and independent authors, then score the existing compact pupil."""

import argparse
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer
import torch

from scripts import eval_olmo3_state_control as predecessor
from scripts import eval_olmo3_state_control_validation as validation
from scripts import fit_olmo3_state_control as physical
from scripts import olmo3_fallback_memory_author_blind as blind
from scripts import olmo3_fallback_memory_training as fixtures
from scripts.ifeval_run import sha, verify, write_json


prior, driver = predecessor.prior, predecessor.driver
REPORT = predecessor.REPORT / "fallback_memory"
WORK = predecessor.WORK / "fallback_memory"
LOCK, SOURCE, HELD = REPORT / "protocol.json", WORK / "source.json", WORK / "author_blind.json"
CAP = 256


def receipt(name):
    return REPORT / f"{name}.json"


def saved(name):
    return predecessor.saved(receipt(name))


def store(name, data, deps):
    raw = WORK / f"{name}.raw.json"
    driver.scoring.source.fixed.reserved.write_private(raw, data)
    write_json(receipt(name), {"pins": {str(p): sha(p) for p in deps}, "raw": str(raw), "raw_sha256": sha(raw)})


def freeze():
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(SOURCE, plan["source_sha256"])
        verify(HELD, plan["held_sha256"])
        return plan
    gate = prior.pinned(physical.FREE)
    if not gate["qualified"]:
        raise ValueError("No previously qualified compact physical pupil")
    spec = prior.READ(physical.MODEL)
    vocab = Path(spec["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(vocab))
    known_paths = (predecessor.CAL, predecessor.previous.CAL, predecessor.previous.HOLD,
                   predecessor.parent.SUPPLEMENT, validation.CASES)
    known = [r for path in known_paths for r in prior.READ(path)]
    names = {r["function"] for r in known}
    texts = {driver.normalize(r["question"]) for r in known}

    def prepare(roster):
        rows = []
        scorer = driver.scoring.source.panel.program_score
        fence = predecessor.previous.FENCE
        for entry in roster:
            row = {key: v for key, v in entry.items() if key != "oracle"}
            text = driver.normalize(row["question"])
            reference = f"{fence}python\n{entry['oracle']}\n{fence}"
            if (row["function"] in names or text in texts or len(set(row["tests"])) != 8
                    or not scorer(row, reference)[0]):
                raise ValueError(f"Duplicate or invalid author exercise: {row['id']}")
            texts.add(text)
            prompt = prior.OLD.prior.code_prompt(row)
            rows.append(row | {"prompt": prompt, "input_ids": tok.encode(prompt, add_special_tokens=False).ids})
        names.update(r["function"] for r in rows)
        return rows

    source, held = prepare(fixtures.cases()), prepare(blind.prospective())
    if (len(source) != 20 or len(held) != 8 or len({r["id"] for r in (*source, *held)}) != 28 or not all(
            a["pair"] == b["pair"] and (a["mode"], b["mode"]) == ("related", "inverse")
            for a, b in zip(source[::2], source[1::2], strict=True))):
        raise ValueError("Frozen reciprocal or independent program count changed")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    driver.scoring.source.fixed.reserved.write_private(SOURCE, source)
    driver.scoring.source.fixed.reserved.write_private(HELD, held)
    deps = (Path(__file__), Path(fixtures.__file__), Path(blind.__file__), Path(driver.__file__),
            predecessor.LOCK, physical.MODEL, physical.FREE, validation.LOCK, vocab)
    data = {"pins": {str(p): sha(p) for p in deps}, "model": spec, "stops": predecessor.freeze()["stops"],
            "source_sha256": sha(SOURCE), "held_sha256": sha(HELD), "cap": CAP, "source_count": len(source),
            "held_count": len(held), "source_families": dict(Counter(r["family"] for r in source)),
            "blind_modes": dict(Counter(r["mode"] for r in held)), "gpu": {"student": 4, "think": 3, "code31": 3},
            "scope": "Ten reciprocal author-train pairs plus eight disjoint blind tasks from another author. "
                     "Source and blind rosters locked before source or independent inference; blind cases, "
                     "older prospective cases, scores and generations never enter fitting. Old prospective "
                     "scores may be used only as independently replayed regression checks. "
                     "Real native B1/B4 execution and observed EOS. Fixed compact parameter budget."}
    write_json(LOCK, data)
    return data


@torch.inference_mode()
def natural(role):
    plan = freeze()
    if receipt(role).exists():
        return saved(role)
    cases = prior.READ(SOURCE)
    results = {}
    with prior.gpu_lease(plan["gpu"][role]) as device:
        torch.set_float32_matmul_precision("highest")
        if role == "student":
            model, tok = prior.model({"models": {role: plan["model"]}}, role, device)
        else:
            model, tok = driver.source.open_role(prior.pinned(driver.source.LOCK), role, device)
        for shape in ((4, 1) if role == "student" else (4,)):
            rows = prior.OLD.generate(model, tok, cases, plan | {"batch": shape})
            results[str(shape)] = rows
            print(role, shape, [(r["id"], r["strict"], len(driver.words(r))) for r in rows], flush=True)
    store(role, results, (LOCK,))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "student", "think", "code31"))
    args = p.parse_args()
    if args.stage == "freeze":
        print(freeze()["blind_modes"], flush=True)
    else:
        natural(args.stage)
