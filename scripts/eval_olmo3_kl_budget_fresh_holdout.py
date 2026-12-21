"""Independent paired panel for the already exported 4.99622% KL package."""

import argparse
from collections import Counter
import fcntl
import hashlib
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from scripts import eval_olmo3_qk_restore_holdout as held
from scripts import olmo3_kl_budget_holdout_programs as author
from scripts.ifeval_run import sha, verify, write_json


base, reserved, apps = held.base, held.reserved, held.apps
REPORT = base.REPORT / "physical_compression_transfer_kl_budget_fresh_holdout"
WORK = base.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
SOURCE = base.REPORT / "physical_compression_transfer_readout_budget"
SOURCE_LOCK = SOURCE / "protocol.json"
RECEIPT = SOURCE / "kl_budget.json"
SUBJECTS = ("number_theory", "intermediate_algebra", "prealgebra", "counting_and_probability")
FAMILIES = {"arithmetic", "sequences", "grids", "parsing", "graphs", "optimization"}
SIZES = {"math": 64, "code": 36}
ROLES = ("kl_budget", "interp75")
GPUS = {"kl_budget": 4, "interp75": 7}
PARAMETERS = {"kl_budget": 6_933_386_752, "interp75": 7_298_011_136}
SEED = 202612204920
DRAWS = 20_000
MARGIN_PP = -8.0


def order(kind, item):
    return hashlib.sha256(f"kl-budget-fresh-panel-v1/{kind}/{item}".encode()).digest()


def quarantine(tok, source):
    with patch.object(held, "SUBJECTS", SUBJECTS):
        seen, shapes, grams, old_ids, history, direct = held.quarantine()
    previous = base.read(held.LOCK)
    verify(held.CASES, previous["case_sha256"])
    old = base.read(held.CASES)
    direct["qk_restoration_and_kl_shared_76"] = {
        "path": str(held.CASES), "sha256": sha(held.CASES),
        "counts": {d: len(v) for d, v in old.items()},
    }
    for queue in old.values():
        for case in queue:
            old_ids.add(case["id"])
            base.remember(case["question"], seen, shapes, grams)
    source_archive = []
    for trace in source["histories"]:
        old_ids.add(trace["id"])
        ids = trace["input_ids"][:trace["prompt_tokens"]]
        prompt = tok.decode(ids, skip_special_tokens=False)
        # Only source prompts enter the new input quarantine.
        base.remember(prompt, seen, shapes, grams)
        following = prompt.split("\n\n", 1)[-1].split("\n\nRequired function signature:", 1)[0]
        base.remember(following, seen, shapes, grams)
        source_archive.append({"id": trace["id"], "prompt_sha256": apps.serial_hash(ids)})
    return seen, shapes, grams, old_ids, history, direct, source_archive


def select_math(tok, seen, shapes, grams, old_ids):
    rows, files = [], {}
    for subject in SUBJECTS:
        source = base.scoring.DATA / f"{subject}.parquet"
        verify(source, base.scoring.SOURCES[subject])
        files[str(source)] = sha(source)
        examples = pq.read_table(source, columns=["problem", "solution", "level"]).to_pylist()
        ranked = sorted(enumerate(examples), key=lambda item: order("math", f"{subject}/{item[0]:04d}"))
        for lvl in (3, 4):
            picked = []
            for i, ex in ranked:
                id_ = f"{subject}/{i:04d}"
                question = ex["problem"]
                if (id_ in old_ids or ex["level"] != f"Level {lvl}" or "[asy]" in question or
                        re.search(r"\b(?:figure|diagram|pictured|shown)\b", question, flags=re.I) or
                        reserved.OUT_OF_SCOPE.search(question) or len(tok.encode(question, add_special_tokens=False).ids) > 180 or
                        base.overlaps(question, seen, shapes, grams, 1)):
                    continue
                answer = base.scoring.gold(ex["solution"])
                if answer is None:
                    continue
                prompt = ("Solve the following math problem step by step. Give the exact final value on a separate "
                          "line headed Answer:.\n\n" + question + "\n")
                picked.append({"id": id_, "question": question, "prompt": prompt, "gold": str(answer),
                               "subject": subject, "level": lvl, "source": str(source), "source_index": i})
                base.remember(question, seen, shapes, grams)
                if len(picked) == 8:
                    break
            if len(picked) != 8:
                raise ValueError(f"Insufficient independent rational-answer MATH in {subject}/level {lvl}")
            rows.extend(picked)
    return rows, files


def select_code(seen, shapes, grams, old_ids):
    authored = list(author.cases())
    references = {q["id"]: q["reference"] for q in authored}
    rows = []
    for family in sorted(FAMILIES):
        subset = [x for x in authored if x["family"] == family]
        # Existing scorer freezes full prompted functions and isolated test assertions.
        with patch.multiple(held.previous, key=order, author=SimpleNamespace(cases=lambda: subset), TARGET={"code": 6}):
            selected = held.previous.pick_code(seen, shapes, grams, old_ids)
        for q in selected:
            answer = "```python\n" + references[q["id"]] + "\n```"
            correct, diagnostic = base.program_score(q, answer)
            if not correct:
                raise ValueError(f"The exact code evaluator cannot score the intended reference for {q['id']}: {diagnostic}")
        rows.extend(selected)
    return rows


def freeze():
    if LOCK.exists():
        plan = base.read(LOCK)
        verify(CASES, plan["case_sha256"])
        for f, digest in plan["pins"].items():
            verify(Path(f), digest)
        return plan
    old_plan = held.freeze()
    if old_plan["batch"] != 8 or old_plan["caps"] != {"math": 2048, "code": 1536} or old_plan["graph"]:
        raise ValueError("Unexpected reference decoder protocol")
    candidate, source = (base.read(p) for p in (RECEIPT, SOURCE_LOCK))
    verify(SOURCE_LOCK, candidate["protocol_sha256"])
    masks = SOURCE / "masks_frozen_before_check.json"
    check = SOURCE / "probe_check.json"
    verify(masks, candidate["selected_masks_sha256"])
    verify(check, candidate["same_state_check_sha256"])
    parent = old_plan["models"]["interp75"]
    if source["dense"] != {k: parent[k] for k in ("path", "shards")} or candidate["selection_statistic"] != "kl_budget":
        raise ValueError("The fixed archived package is not the KL-selected weight package of this interpolated parent")
    if source["dense_parameters"] != PARAMETERS["interp75"] or candidate["parameters"] != PARAMETERS["kl_budget"]:
        raise ValueError("Unexpected checkpoint parameter receipts")
    path, parent_path = Path(candidate["path"]), Path(parent["path"])
    models = {
        "kl_budget": {"path": str(path), "receipt": str(RECEIPT),
                      "shards": {n: h for n, h in candidate["files"].items() if n.endswith(".safetensors")}},
        "interp75": parent,
    }
    if {r: held.physical_parameters(m, r == "kl_budget") for r, m in models.items()} != PARAMETERS:
        raise ValueError("Physical BF16 weights do not match the expected model volume")
    for name, digest in candidate["files"].items():
        if not name.endswith(".safetensors"):
            verify(path / name, digest)
    verify(path / "tokenizer.json", sha(parent_path / "tokenizer.json"))
    tok = Tokenizer.from_file(str(parent_path / "tokenizer.json"))
    seen, shapes, grams, old_ids, historical, direct, fit_input = quarantine(tok, source)
    previous_aliases = len(seen)
    math, source_files = select_math(tok, seen, shapes, grams, old_ids)
    code = select_code(seen, shapes, grams, old_ids)
    cases = {"math": math, "code": code}
    aliases = set(base.freeze()["vocabulary_differences_from_math31"]["code31"])
    for d, q in cases.items():
        q.sort(key=lambda v: order(f"runtime/{d}", v["id"]))
        for item in q:
            ids = tok.encode(item["prompt"], add_special_tokens=False).ids
            if aliases.intersection(ids):
                raise ValueError(f"Unexpected original alias token in {item['id']}")
            item["input_ids"] = ids
    if len({tuple(q["input_ids"]) for rows in cases.values() for q in rows}) != sum(SIZES.values()):
        raise ValueError("Duplicate tokens or an incomplete fresh cohort")
    direct_paths = {Path(d["path"]) for d in direct.values()}
    dependencies = {
        Path(__file__), Path(author.__file__), Path(held.__file__), Path(held.previous.__file__), Path(base.__file__),
        Path(base.scoring.__file__), Path(reserved.__file__), Path(held.original_loader.native.__file__),
        Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/code_test.py"),
        Path("src/drydistill/_isolated_python.py"), Path("src/drydistill/olmo_vocab_paired_parent.py"),
        Path("src/drydistill/olmo_vocab_tail.py"), Path("src/drydistill/olmo_vocab_parent.py"),
        SOURCE_LOCK, RECEIPT, masks, check, held.LOCK, held.CASES, held.previous.LOCK, held.framing.LOCK, reserved.LOCK,
        Path(parent["receipt"]), parent_path / "model.safetensors.index.json",
        path / "config.json", parent_path / "config.json", path / "mapping.json",
        path / "tokenizer.json", parent_path / "tokenizer.json", *direct_paths, *(Path(f) for f in source_files),
    }
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    if CASES.exists():
        raise FileExistsError("Unregistered case file already exists")
    reserved.write_private(CASES, cases)
    plan = {
        "pins": {str(f): sha(f) for f in sorted(dependencies)}, "case_sha256": sha(CASES),
        "models": models, "parameters": PARAMETERS, "removed_parameters": PARAMETERS["interp75"] - PARAMETERS["kl_budget"],
        "safetensors_bytes": {r: sum((Path(m["path"]) / s).stat().st_size for s in m["shards"]) for r, m in models.items()},
        "calibration_history_input_only_exclusions": fit_input,
        "sizes": SIZES, "gpus": GPUS, "batch": old_plan["batch"], "stops": old_plan["stops"], "caps": old_plan["caps"],
        "graph": False, "decoder": "Identical native Decoder(graph=False), BF16, split RoPE, existing ragged batch-8 generation",
        "context": {d: ((old_plan["caps"][d] + max(len(q["input_ids"]) for q in v) + 127) // 128) * 128
                    for d, v in cases.items()},
        "public_revision": base.scoring.REVISION, "math_sources": source_files,
        "math_strata": dict(Counter(f"{q['subject']}/{q['level']}" for q in math)),
        "code_families": dict(Counter(q["family"] for q in code)), "program_assertions": sum(len(q["tests"]) for q in code),
        "public_protocols_scanned": len(historical), "historical_input_aliases": previous_aliases,
        "history_metadata_sha256": apps.serial_hash(historical), "direct_exclusions": direct,
        "ids_sha256": {d: apps.serial_hash([q["id"] for q in v]) for d, v in cases.items()},
        "input_ids_sha256": {d: apps.serial_hash([q["input_ids"] for q in v]) for d, v in cases.items()},
        "selection": "New independent project panel. Exact ID, normalized and digit-masked text, and any common normalized eight-gram excluded. "
                     "The six form families are balanced. Old scores are never used for choosing examples; no changes to existing weights.",
        "primary": "Exact declared rational or native isolated execution, plus true EOS. Report paired strict math and code and their equal-domain macro.",
        "inference": {"seed": SEED, "draws": DRAWS,
                      "interval": "two-sided percentile 95%, matched item sampling independently within domains",
                      "exploratory_subgroups": "paired strict per predeclared math subject and program family without multiplicity correction",
                      "subgroup_seed": SEED + 1},
        "exploratory_noninferiority": {"macro_margin_pp": MARGIN_PP, "requires": "two-sided paired 95% lower endpoint strictly above the margin",
                                      "scope": "This smaller study's exploratory combined threshold, separate from project acceptance criteria."},
    }
    write_json(LOCK, plan)
    return plan


def run(plan, role):
    gpu = GPUS[role]
    loader = held.original_loader.native.load_model

    def load(model, device):
        if role == "kl_budget":
            return held.load_paired_parent_vocab(Path(model["path"]), device), None
        return loader(model, device)

    with (base.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(held, REPORT=REPORT, WORK=WORK, CASES=CASES, LOCK=LOCK, GPUS=GPUS):
            with patch.object(held.original_loader.native, "load_model", load):
                held.evaluate(plan, role)


def summarize(plan):
    with patch.multiple(held, REPORT=REPORT, WORK=WORK, CASES=CASES, LOCK=LOCK, ROLES=ROLES, SEED=SEED, DRAWS=DRAWS):
        held.summarize(plan)
    paired = REPORT / "paired.json"
    archive = base.read(paired)
    macro = archive["strict_macro_vs_parent"]
    lo, hi = macro["paired_95ci_pp"]
    margin = plan["exploratory_noninferiority"]["macro_margin_pp"]
    verdict = "meets_exploratory_margin" if lo > margin else "below_exploratory_margin" if hi < margin else "inconclusive"
    write_json(REPORT / "exploratory_gate.json", {"protocol_sha256": sha(LOCK), "paired_sha256": sha(paired),
                                                "macro_margin_pp": margin, "verdict": verdict, "paired_macro": macro})
    rng = np.random.default_rng(plan["inference"]["subgroup_seed"])
    subgroups = {}
    for domain, cases in base.read(CASES).items():
        key = "subject" if domain == "math" else "family"
        rows = {role: {item["id"]: item for item in base.read(Path(archive["raw_receipts"][f"{role}/{domain}"]["raw_path"]))["rows"]}
                for role in ROLES}
        subgroups[domain] = {}
        for group in sorted({q[key] for q in cases}):
            ids = [q["id"] for q in cases if q[key] == group]
            flags = {role: np.array([rows[role][q]["strict"] for q in ids], dtype=np.int8) for role in ROLES}
            delta = flags[ROLES[0]] - flags[ROLES[1]]
            draws = rng.integers(0, len(ids), (DRAWS, len(ids)))
            subgroups[domain][group] = {"n": len(ids), "strict": {r: int(v.sum()) for r, v in flags.items()},
                                        "candidate_wins": int((delta == 1).sum()), "candidate_losses": int((delta == -1).sum()),
                                        "paired": held.interval(delta, draws)}
    write_json(REPORT / "exploratory_subgroups.json", {"protocol_sha256": sha(LOCK), "paired_sha256": sha(paired),
                                                      "multiple_testing_adjustment": False, "subgroups": subgroups})
    print("exploratory", verdict, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", *ROLES, "summarize"))
    args = parser.parse_args()
    frozen = freeze()
    print("frozen", sha(LOCK), frozen["sizes"], flush=True)
    if args.operation in ROLES:
        run(frozen, args.operation)
    elif args.operation == "summarize":
        summarize(frozen)
