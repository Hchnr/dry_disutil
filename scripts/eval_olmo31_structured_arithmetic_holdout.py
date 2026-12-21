"""Freeze and run the sealed fifth arithmetic holdout on the original native B8 path."""

import fcntl
import json
import re
import runpy
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo31_arithmetic_joint_holdout as third
from scripts import eval_olmo31_arithmetic_transfer_holdout as second
from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_native_math_holdout as native
from scripts import olmo31_arithmetic_shared_value_cases as shared
from scripts import olmo31_natural_arithmetic_closure_cases as closure
from scripts.ifeval_run import sha, verify, write_json

REPORT = native.REPORT.with_name("olmo31_structured_arithmetic_holdout")
WORK = native.WORK.with_name(REPORT.name)
LOCK, ROWS, AUTHOR = REPORT / "protocol.json", WORK / "cases.json", WORK / "author.py"
SMALL, LARGER = "role_readout_fit_compact", "larger_compact"
PROJECTED = (
    REPORT.parent
    / "olmo31_verified_stub_branch/readout/competition_guard/projected_axes"
    / "program_projected_math_axes/checkpoints.json"
)
PROJECTED_KEY = "program_projected_math_axes_compact"
PROJECTED_SHA = "a360d0b943a61fc8d895cd285149ea2e7feecce06bd73ffac4fd25fbdecb728d"
LARGER_REGISTRY = third.REPORT / LARGER / "model.json"
LARGER_SHA = "e16bd775da63dfedb8a16c4f1ac626113850e576e19f4f6138dc2a649bfa4381"
OLDER = (
    (native.ROWS, *third.OLDER_LOCKS[0]),
    (second.ROWS, *third.OLDER_LOCKS[1]),
    (third.ROWS, *fourth.OLDER_LOCKS[2]),
    (fourth.ROWS, fourth.LOCK, "b66fa8bf0468779a1ac1c0bb0a597c545806c723d3580a0e21c556373f5d75a5"),
)
GSM = (
    *(
        Path("data/diagnostics") / (name + ".jsonl")
        for name in ("gsm8k", "gsm_diag", "gsmhardv2", "gsm8k_author_train")
    ),
    native.WORK.parent / "gsm_train_pinned.jsonl",
)
STRATA = {
    "structured_procedure": (
        "priority_capacity_routing",
        "age_cohort_service",
        "interval_priority_override",
    ),
    "straightforward_story": (
        "fixed_invoice_change",
        "cumulative_reading_reconciliation",
        "disjoint_booking_minute_budget",
    ),
}
CANDIDATE_SLOTS = {"candidate_compact": SMALL, "candidate_larger_compact": LARGER}
BASELINE_FOR_ROLE = {PROJECTED_KEY: SMALL, **CANDIDATE_SLOTS}
READ, REGISTER = native.read, native.register


def load_lineup():
    base = READ(OLDER[0][1])
    models, pins = third.fixed_lineup(base)
    verify(LARGER_REGISTRY, LARGER_SHA)
    large = READ(LARGER_REGISTRY)
    verify(third.LOCK, large["protocol_sha256"])
    verify(large["external_receipt"], large["external_sha256"])
    larger_spec = READ(large["external_receipt"])["models"][large["external_key"]]
    if native.model_record(larger_spec) != large["model"]:
        raise ValueError("The frozen larger cohort reference changed")
    verify(PROJECTED, PROJECTED_SHA)
    projected = READ(PROJECTED)
    verify(PROJECTED.parents[1] / "protocol.json", projected["protocol_sha256"])
    verify(
        PROJECTED.parents[1] / "program_projected_math_axes.json",
        projected["construction_sha256"],
    )
    models[LARGER] = large["model"]
    models[PROJECTED_KEY] = native.model_record(projected["models"][PROJECTED_KEY])
    if any(
        model["metadata"]["tokenizer.json"] != models[SMALL]["metadata"]["tokenizer.json"]
        for model in models.values()
    ) or (
        models[SMALL]["parameters"] != models[PROJECTED_KEY]["parameters"]
        or models[SMALL]["metadata"] != models[PROJECTED_KEY]["metadata"]
    ):
        raise ValueError("The fixed small comparison requires the same physical topology and tokenizer")
    return models, pins | {
        str(LARGER_REGISTRY): LARGER_SHA,
        large["external_receipt"]: large["external_sha256"],
        str(PROJECTED): PROJECTED_SHA,
    }


def outline(text):
    return re.sub(r"[\W_]+", " ", re.sub(r"\d+", " NUMBER ", text.casefold())).strip()


def check_novelty(banks, tok):
    ids, texts, tokens, families = set(), set(), set(), set()
    pins, exclusions = {}, {}
    for rows_path, protocol, digest in OLDER:
        verify(protocol, digest)
        lock = READ(protocol)
        verify(rows_path, lock["rows_sha256"])
        old_bank = READ(rows_path)
        old_rows = [row for group in native.GROUPS for row in old_bank[group]]
        ids.update(row["id"] for row in old_rows)
        texts.update(
            row["question"].removesuffix(" State the final answer as an integer.") for row in old_rows
        )
        tokens.update(tuple(row["input_ids"]) for row in old_rows)
        families.update(row["family"] for row in old_rows)
        exclusions[protocol.parent.name] = len(old_rows)
        pins[str(protocol)], pins[str(rows_path)] = digest, lock["rows_sha256"]

    developed_text = []
    for source in (closure, shared):
        old_rows = source.rows("dev")
        ids.update(row["id"] for row in old_rows)
        families.update(row["family"] for row in old_rows)
        developed_text.extend(row["question"] for row in old_rows)
        exclusions[source.__name__.split(".")[-1] + "/dev"] = len(old_rows)
        pins[source.__file__] = sha(source.__file__)
    for path in GSM:
        with path.open(encoding="utf-8") as handle:
            corpus = [json.loads(line) for line in handle if line.strip()]
        ids.update(row["id"] for row in corpus if "id" in row)
        developed_text.extend(row.get("question", row.get("input")) for row in corpus)
        exclusions[path.name] = len(corpus)
        pins[str(path)] = sha(path)

    new_rows = [row for group in native.GROUPS for row in banks[group]]
    text = {row["question"] for row in new_rows}
    prior_text = texts | set(developed_text)
    for normalize in (second.normalize, outline):
        if {normalize(q) for q in text} & {normalize(q) for q in prior_text}:
            raise ValueError("A new wording or de-numbered wording duplicates a prior arithmetic case")
    if ids & {row["id"] for row in new_rows} or families & {row["family"] for row in new_rows}:
        raise ValueError("An underlying task ID or family overlaps earlier evaluation or development")
    if tokens & {tuple(row["input_ids"]) for row in new_rows}:
        raise ValueError("A new wrapped prompt duplicates a frozen earlier prompt")
    seen = {tuple(row["input_ids"]) for row in new_rows}
    for template in native.TEMPLATES:
        unique = sorted(set(developed_text))
        for start in range(0, len(unique), 256):
            prompts = [template.format(question=q) for q in unique[start : start + 256]]
            if any(tuple(row.ids) in seen for row in tok.encode_batch(prompts, add_special_tokens=False)):
                raise ValueError("A new prompt duplicates an old development or GSM token sequence")
    return pins, exclusions


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            plan = READ(LOCK)
            for path, digest in plan["pins"].items():
                verify(path, digest)
            verify(ROWS, plan["rows_sha256"])
            return plan

        _, baseline_path, baseline_sha = OLDER[0]
        verify(baseline_path, baseline_sha)
        baseline = READ(baseline_path)
        models, model_pins = load_lineup()
        tok_path = Path(models[SMALL]["path"]) / "tokenizer.json"
        verify(tok_path, models[SMALL]["metadata"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(tok_path))
        tasks = runpy.run_path(str(AUTHOR))["fixtures"]()
        families = Counter(row[0] for row in tasks)
        wording = {second.normalize(q) for row in tasks for q in row[2:4]}
        wanted = {family: 6 for kinds in STRATA.values() for family in kinds}
        if (
            families != wanted
            or len(tasks) != 36
            or len({row[1] for row in tasks}) != 36
            or len(wording) != 72
            or any(type(row[-1]) is not int for row in tasks)
        ):
            raise ValueError("Expected 36 unique witnessed integer cases and 72 distinct original wordings")
        tasks = second.ordered_tasks(tasks)
        banks, seen = {}, set()
        for view, (group, template) in enumerate(zip(native.GROUPS, native.TEMPLATES, strict=True)):
            items = []
            for family, slug, first, alternate, answer in tasks:
                question = (first, alternate)[view]
                prompt = template.format(question=question)
                ids = tuple(tok.encode(prompt, add_special_tokens=False).ids)
                if not ids or len(ids) > baseline["shape"][group]["prompt_width"] or ids in seen:
                    raise ValueError("A paired wording violates the locked prompt length or uniqueness")
                seen.add(ids)
                row = {
                    "id": slug,
                    "family": family,
                    "question": question,
                    "answer": str(answer),
                    "prompt": prompt,
                    "input_ids": list(ids),
                }
                for value in (answer - 1, answer, answer + 1):
                    grade = native.native.official.judge(group, row, f"Answer: {value}")
                    if grade["correct"] != (value == answer):
                        raise ValueError("Native exact-integer grader disagreed with a checked witness")
                items.append(row)
            banks[group] = items
        exclusion_pins, exclusions = check_novelty(banks, tok)
        inherit = ("batch", "shape", "stops", "groups", "draws", "noninferiority_lower_pp")
        if (
            baseline["batch"] != 8
            or baseline["noninferiority_lower_pp"] != -5
            or any(shape["cap"] != 2048 for shape in baseline["shape"].values())
        ):
            raise ValueError("Expected unchanged native B8, 2,048-token cap and -5pp paired gate")
        frozen_code = (Path(__file__), Path(native.__file__), Path(second.__file__), AUTHOR)
        native.PRIVATE_WRITE(ROWS, banks)
        plan = {k: baseline[k] for k in inherit} | {
            "rows_sha256": sha(ROWS),
            "pins": baseline["pins"]
            | exclusion_pins
            | model_pins
            | {str(path): sha(path) for path in frozen_code},
            "models": models,
            "families": dict(families),
            "strata": {name: {"families": list(kinds), "n_tasks": 18} for name, kinds in STRATA.items()},
            "exclusion_counts": exclusions,
            "exclusion_checks": [
                "old family and underlying ID",
                "normalized full wording",
                "de-numbered wording skeleton",
                "exact wrapped tokenizer input",
            ],
            "oracle": "Two integer calculations on each underlying author task. Both frozen views "
            "accept the exact answer and reject adjacent integers in the native checker.",
            "same_topology_references": BASELINE_FOR_ROLE,
            "candidate_slots": CANDIDATE_SLOTS,
            "seed": 883907,
            "scope": "Fifth independent arithmetic bank of 36 original underlying computations. "
            "Half require following procedural rules and half use matched ordinary contexts with "
            "straightforward arithmetic. Each case has two independently worded prompts. Apply exact "
            "marked integer plus natural EOS on the inherited native B8 path. The primary effect pairs "
            "both wordings by underlying ID against the frozen two-row parent of the same physical topology. "
            "Use a two-sided 95% paired task bootstrap with the lower bound at least -5 percentage points. "
            "Treat the two balance groups as diagnostic. Candidate slots and references are fixed independently "
            "of results. Keep prompts, labels, generations, and aggregate results out of construction selection.",
        }
        write_json(LOCK, plan)
        return plan


def register(plan, role, receipt_path, receipt_sha, role_key, parameters=None):
    if role not in plan["candidate_slots"]:
        raise ValueError("Register only a prespecified compact candidate slot")
    receipt = Path(receipt_path).resolve(strict=True)
    verify(receipt, receipt_sha)
    spec = native.model_record(READ(receipt)["models"][role_key])
    parent = plan["models"][plan["candidate_slots"][role]]
    if spec["parameters"] != parent["parameters"] or spec["metadata"] != parent["metadata"]:
        raise ValueError("Candidate changes the required topology, native loader settings or tokenizer")
    REGISTER(plan, role, receipt, receipt_sha, role_key, parameters)


def gather(plan, role, ids):
    _, digest = native.model_for(plan, role)
    rows, packets = [], {}
    for group in native.GROUPS:
        score = {}
        for start in range(0, len(ids), plan["batch"]):
            selected = ids[start : start + plan["batch"]]
            batch = native.read_result(role, group, start, digest, selected)
            score.update((row["id"], row["strict"]) for row in batch)
            receipt, _ = native.packet_paths(role, group, start)
            packets[str(receipt)] = sha(receipt)
        rows.append([score[key] for key in ids])
    return np.array(rows, dtype=int), packets


def compare(plan, roles):
    banks = READ(ROWS)
    ids = [row["id"] for row in banks[native.GROUPS[0]]]
    if len(ids) != 36 or any([row["id"] for row in banks[g]] != ids for g in native.GROUPS):
        raise ValueError("Expected 36 exact paired underlying task IDs")
    strata = {
        name: np.array([row["family"] in data["families"] for row in banks[native.GROUPS[0]]])
        for name, data in plan["strata"].items()
    }
    for role in roles:
        baseline = plan["same_topology_references"][role]
        subject, evidence = gather(plan, role, ids)
        reference, source = gather(plan, baseline, ids)
        diff = subject - reference
        effect = 100 * diff.mean(axis=0)
        indices = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
        ci = np.quantile(effect[indices].mean(axis=1), [0.025, 0.975]).tolist()
        counts = {}
        for key, selector in {"all": np.ones(len(ids), dtype=bool), **strata}.items():
            counts[key] = {
                "n_tasks": int(selector.sum()),
                "candidate": [int(n) for n in subject[:, selector].sum(axis=1)],
                "reference": [int(n) for n in reference[:, selector].sum(axis=1)],
                "gains": int((diff[:, selector] > 0).sum()),
                "losses": int((diff[:, selector] < 0).sum()),
                "delta_pp": float(effect[selector].mean()),
            }
        result = {
            "protocol_sha256": sha(LOCK),
            "candidate": role,
            "reference": baseline,
            "wording_order": list(native.GROUPS),
            "counts": counts,
            "ci95_pp": ci,
            "passes_noninferiority": ci[0] >= plan["noninferiority_lower_pp"],
            "packets": evidence | source,
        }
        native.PRIVATE_WRITE(WORK / f"comparison_{role}.json", result)
        print(f"Sealed complete comparison for {role}", flush=True)


if __name__ == "__main__":
    with patch.multiple(
        native,
        REPORT=REPORT,
        WORK=WORK,
        LOCK=LOCK,
        ROWS=ROWS,
        freeze=freeze,
        register=register,
        compare=compare,
    ):
        native.main()
