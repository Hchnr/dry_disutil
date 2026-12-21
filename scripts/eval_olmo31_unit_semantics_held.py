"""Freeze an author-test arithmetic panel and evaluate the physical unit-transport model."""

import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import probe_olmo31_unit_semantics as source
from scripts.ifeval_run import sha, verify, write_json

BASE = source.original
REPORT, WORK = source.REPORT / "official_test", source.WORK / "official_test"
LOCK, OUT = REPORT / "protocol.json", REPORT / "paired.json"
OFFICIAL = Path("data/diagnostics/gsm8k.jsonl")
OLD_PANEL = (BASE.REPORT / "full_layer_arithmetic_attention_margin" / "official_gsm8k_blind36" / "protocol.json")
ROLES = ("fixed_masked", "math31", "code31", "unit_candidate")
LIMIT = 12


def freeze():
    if LOCK.exists():
        plan = source.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    settings = source.freeze()
    tokenizer = {role: Tokenizer.from_file(str(Path(asset["path"]) / "tokenizer.json"))
                 for role, asset in settings["models"].items()}
    test = [json.loads(line) for line in OFFICIAL.read_text().splitlines()]
    seen = {BASE.author.template(tuple(BASE.norm(q["question"]).split())) for q in source.read_author()}
    excluded_ids = {q["id"] for q in source.read(OLD_PANEL)["cases"]}
    old_shapes = {BASE.author.template(tuple(BASE.norm(q["question"]).split())) for q in source.read(OLD_PANEL)["cases"]}
    rejected = Counter()
    cases, found = [], Counter()
    for q in sorted(test, key=lambda x: sha256(f"unit-semantics-author-test-v1/{x['id']}".encode()).digest()):
        family = next((f for f, rule in source.FAMILIES.items() if re.search(rule, q["question"], re.IGNORECASE)), None)
        if family is None or found[family] == LIMIT:
            continue
        template = BASE.author.template(tuple(BASE.norm(q["question"]).split()))
        if q["id"] in excluded_ids or template in seen or template in old_shapes:
            rejected["train_or_immediately_previous_overlap"] += 1
            continue
        try:
            gold = str(Fraction(q["answer"].rsplit("####", 1)[-1].strip().replace(",", "")))
        except ValueError:
            continue
        text = BASE.PREFIX + q["question"].strip() + "\n\nSolution:\n"
        ids = tokenizer["fixed_masked"].encode(text, add_special_tokens=False).ids
        if len(ids) > 220 or any(t.encode(text, add_special_tokens=False).ids != ids for t in tokenizer.values()):
            rejected["prompt_length_or_ids"] += 1
            continue
        cases.append({"id": q["id"], "question": q["question"], "gold": gold, "input_ids": ids, "family": family})
        seen.add(template)
        found[family] += 1
    if len(cases) != len(source.FAMILIES) * LIMIT:
        raise ValueError(f"Missing independent strata: {found}")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    plan = {"pins": {str(p): sha(p) for p in (Path(__file__), source.LOCK, OFFICIAL, BASE.SOURCE, OLD_PANEL)},
            "cases": cases, "models": settings["models"], "cap": settings["cap"], "batch": settings["batch"],
            "stops": settings["stops"], "strata": found, "rejected": rejected,
            "scope": "Choose three lexical strata of official author test via fixed hash, without any outcomes. "
                     "Exclude normalized forms matching global official author train and the immediately prior "
                     "36-case registered panel. Earlier project protocols broadly enumerate the official test "
                     "split, so independence is from this fit and cohort, not from historical registration."}
    write_json(LOCK, plan)
    print("held input-only lock", found, sha(LOCK), flush=True)
    return plan


@torch.inference_mode()
def evaluate(plan, role, gpu):
    from scripts.fit_olmo31_unit_attention import MODEL, QUALIFICATION

    if not QUALIFICATION.is_file() or not source.read(QUALIFICATION)["cold_source_preserved"]:
        raise ValueError("A physical source-qualified checkpoint must exist before any held scoring")
    candidate = source.read(MODEL)
    verify(MODEL, source.read(QUALIFICATION)["model_sha256"])
    models = plan["models"] | {"unit_candidate": candidate}
    path = REPORT / f"{role}.json"
    if path.exists():
        report = source.read(path)
        verify(LOCK, report["protocol_sha256"])
        verify(MODEL, report["candidate_sha256"])
        return report
    rows = []
    with BASE.models.leases.gpu_lease(gpu) as device:
        model, tok = BASE.models.open_role(plan | {"models": models}, role, device)
        with olmo_layer_rope(model):
            for i in range(0, len(plan["cases"]), plan["batch"]):
                rows.extend(BASE.prior.TRIAL.run_batch(model, tok, plan["cases"][i:i + plan["batch"]], plan))
                print(role, len(rows), flush=True)
    report = {"protocol_sha256": sha(LOCK), "candidate_sha256": sha(MODEL), "role": role, "gpu": gpu, "rows": rows}
    write_json(path, report)
    return report


def summary(plan):
    by_role = {}
    for role in ROLES:
        path = REPORT / f"{role}.json"
        if not path.exists():
            continue
        report = source.read(path)
        verify(LOCK, report["protocol_sha256"])
        if [r["id"] for r in report["rows"]] != [q["id"] for q in plan["cases"]]:
            raise ValueError("Independent roles are not paired")
        by_role[role] = report["rows"]
    if "unit_candidate" not in by_role or "fixed_masked" not in by_role:
        raise ValueError("The intended baseline and candidate have not completed")
    candidate = by_role["unit_candidate"]
    rng = np.random.default_rng(201204)
    comparisons = {}
    for role, control in by_role.items():
        wins = [a["id"] for a, b in zip(candidate, control, strict=True) if a["strict"] and not b["strict"]]
        losses = [a["id"] for a, b in zip(candidate, control, strict=True) if b["strict"] and not a["strict"]]
        delta = np.array([int(a["strict"]) - int(b["strict"]) for a, b in zip(candidate, control, strict=True)])
        samples = rng.integers(0, len(delta), size=(20_000, len(delta)))
        comparisons[role] = {"wins": wins, "losses": losses,
                             "paired_interval_pp": (100 * np.quantile(delta[samples].mean(1), [.025, .975])).tolist()}
    result = {"protocol_sha256": sha(LOCK), "pins": {name: sha(REPORT / f"{name}.json") for name in by_role},
              "n": len(candidate), "strict": {name: sum(q["strict"] for q in data) for name, data in by_role.items()},
              "comparisons": comparisons}
    write_json(OUT, result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "summary"))
    cli.add_argument("--role", choices=ROLES, default="fixed_masked")
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "run":
        evaluate(plan, args.role, args.gpu)
    if args.stage == "summary":
        summary(plan)
