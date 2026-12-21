"""Freeze and score original arithmetic without exposing near-margin fit inputs."""

import csv
import fcntl
import json
import runpy
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo31_structured_arithmetic_holdout as fifth
from scripts import olmo31_arithmetic_candidate_state_cases as candidate_state
from scripts import olmo31_arithmetic_final_quantity_policy_cases as final_quantity
from scripts import olmo31_arithmetic_operation_fork_cases as operation_fork
from scripts import olmo31_arithmetic_target_binding_cases as target_binding
from scripts.ifeval_run import sha, verify, write_json

native, READ = fifth.native, fifth.READ
REPORT = native.REPORT.with_name("olmo31_near_margin_arithmetic_holdout")
WORK = native.WORK.with_name(REPORT.name)
LOCK, ROWS, AUTHOR = REPORT / "protocol.json", WORK / "cases.json", WORK / "author.py"
FIFTH_SHA = "509886a16a329720848f5cd925d4335209fc0c737709b4f734938de536b6fcbd"
OLDER = (*fifth.OLDER, (fifth.ROWS, fifth.LOCK, FIFTH_SHA))
CAPTURE = fifth.PROJECTED.parents[1] / "margin_transport/unlabeled_probes/capture_protocol.json"
CAPTURE_SHA = "310d6d81b19d94b220b9a462205b795524ae27339bad0edfc41e4cdc1a03c9d6"
PROBES = native.WORK.parent / CAPTURE.relative_to(REPORT.parent).parent / "prompts.json"
FAMILIES = (
    "signed_bias_corrected_difference",
    "fractional_invoice_single_round",
    "clock_offset_day_wrap",
    "discrete_affine_calibration",
)
SLOTS = {
    "candidate_compact": fifth.SMALL,
    "candidate_larger_compact": fifth.LARGER,
    "control_compact": fifth.SMALL,
    "control_larger_compact": fifth.LARGER,
}
DEV = (fifth.closure, fifth.shared, candidate_state, final_quantity, operation_fork, target_binding)
DIAGNOSTICS = Path("data/diagnostics")


def extra_exclusions(banks, tok):
    entries = [
        (
            source.__name__ + "/" + split,
            Path(source.__file__),
            [(row["id"], row["question"]) for row in source.rows(split)],
        )
        for source in DEV
        for split in ("dev", "confirm")
        if source not in (fifth.closure, fifth.shared) or split != "dev"
    ]
    public = DIAGNOSTICS / "svamp.json"
    entries.append(
        (public.name, public, [(row["ID"], row["Body"] + " " + row["Question"]) for row in READ(public)])
    )
    public = DIAGNOSTICS / "svamp_author_dev.csv"
    with public.open(encoding="utf-8", newline="") as file:
        entries.append((public.name, public, [(None, row["Question"]) for row in csv.DictReader(file)]))
    public = DIAGNOSTICS / "asdiv.xml"
    entries.append(
        (
            public.name,
            public,
            [
                (row.attrib.get("ID"), row.findtext("Body", "") + " " + row.findtext("Question", ""))
                for row in ElementTree.parse(public).iter("Problem")
            ],
        )
    )
    public = DIAGNOSTICS / "math500_prm800k_7ecc794.jsonl"
    with public.open(encoding="utf-8") as file:
        math = [json.loads(line) for line in file if line.strip()]
    entries.append((public.name, public, [(row["unique_id"], row["problem"]) for row in math]))
    old_ids = {name for _, _, pairs in entries for name, _ in pairs}
    questions = {text for _, _, pairs in entries for _, text in pairs}
    all_rows = [row for rows in banks.values() for row in rows]
    if old_ids & {row["id"] for row in all_rows}:
        raise ValueError("A task ID overlaps a previously used development or public source")
    for clean in (fifth.second.normalize, fifth.outline):
        if {clean(q) for q in questions} & {clean(row["question"]) for row in all_rows}:
            raise ValueError("A new wording or de-numbered template overlaps an existing source")
    current = {tuple(row["input_ids"]) for row in all_rows}
    for template in native.TEMPLATES:
        for packet in tok.encode_batch(
            [template.format(question=q) for q in sorted(questions)], add_special_tokens=False
        ):
            if tuple(packet.ids) in current:
                raise ValueError("A new tokenized prompt overlaps this archived question source")
    verify(CAPTURE, CAPTURE_SHA)
    probe_lock = READ(CAPTURE)
    verify(PROBES, probe_lock["prompts_sha256"])
    source_probes = [row for group in READ(PROBES).values() for row in group]
    if {tuple(row["input_ids"]) for row in source_probes} & current:
        raise ValueError("A new tokenized prompt overlaps the actual unlabeled capture")
    if {row["id"] for row in source_probes} & {row["id"] for row in all_rows}:
        raise ValueError("A new task ID overlaps the actual unlabeled capture")
    pins = {str(path): sha(path) for _, path, _ in entries}
    pins.update({str(CAPTURE): CAPTURE_SHA, str(PROBES): probe_lock["prompts_sha256"]})
    return pins, {name: len(rows) for name, _, rows in entries} | {
        "actual_unlabeled_capture": len(source_probes),
    }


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

        verify(fifth.LOCK, FIFTH_SHA)
        base = READ(fifth.LOCK)
        models, model_pins = fifth.load_lineup()
        verify(CAPTURE, CAPTURE_SHA)
        capture = READ(CAPTURE)
        if (
            capture["sources"]["compact"] != models[fifth.SMALL]
            or capture["sources"]["larger"] != models[fifth.LARGER]
        ):
            raise ValueError("The repair's frozen capture did not use the prospective exact reference bodies")
        tok_file = Path(models[fifth.SMALL]["path"]) / "tokenizer.json"
        verify(tok_file, models[fifth.SMALL]["metadata"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(tok_file))
        fixtures = runpy.run_path(str(AUTHOR))["fixtures"]()
        families = Counter(row[0] for row in fixtures)
        if (
            families != {f: 6 for f in FAMILIES}
            or len({row[1] for row in fixtures}) != 24
            or len({fifth.second.normalize(q) for row in fixtures for q in row[2:4]}) != 48
            or any(type(a) is not int or type(d) is not int or a == d for *_, a, d in fixtures)
        ):
            raise ValueError("Expected 24 independently witnessed original cases and distinct alternatives")
        fixtures = fifth.second.ordered_tasks(fixtures)
        banks, seen = {}, set()
        for view, (group, template) in enumerate(zip(native.GROUPS, native.TEMPLATES, strict=True)):
            bank = []
            for family, name, first, second, answer, distractor in fixtures:
                question = (first, second)[view]
                prompt = template.format(question=question)
                ids = tuple(tok.encode(prompt, add_special_tokens=False).ids)
                if not ids or len(ids) > base["shape"][group]["prompt_width"] or ids in seen:
                    raise ValueError("The original wording violates the locked native sequence format")
                seen.add(ids)
                row = {
                    "family": family,
                    "id": name,
                    "question": question,
                    "prompt": prompt,
                    "answer": str(answer),
                    "distractor": str(distractor),
                    "input_ids": list(ids),
                }
                for value in {answer, answer - 1, answer + 1, distractor}:
                    score = native.native.official.judge(group, row, f"Answer: {value}")
                    if score["correct"] != (value == answer) or score["explicit_answer"] != str(value):
                        raise ValueError("The native grader disagreed with an exact witness or alternative")
                bank.append(row)
            banks[group] = bank
        with patch.object(fifth, "OLDER", OLDER):
            prior_pins, prior_counts = fifth.check_novelty(banks, tok)
        extra_pins, extra_counts = extra_exclusions(banks, tok)
        native.PRIVATE_WRITE(ROWS, banks)
        fields = ("batch", "shape", "stops", "groups", "draws", "noninferiority_lower_pp")
        if base["batch"] != 8 or any(shape["cap"] != 2048 for shape in base["shape"].values()):
            raise ValueError("The near-margin panel requires native B8 and a common 2,048-token budget")
        return seal(
            base, fields, models, families, prior_pins | extra_pins | model_pins, prior_counts | extra_counts
        )


def seal(base, fields, models, families, pins, exclusions):
    evidence = (Path(__file__), Path(fifth.__file__), Path(native.__file__), AUTHOR)
    plan = {key: base[key] for key in fields} | {
        "rows_sha256": sha(ROWS),
        "pins": base["pins"] | pins | {str(path): sha(path) for path in evidence},
        "models": models,
        "families": dict(families),
        "n_tasks": 24,
        "n_wordings": 2,
        "exclusion_counts": exclusions,
        "exclusion_checks": [
            "underlying ID",
            "normalized wording",
            "number-masked template",
            "wrapped token IDs",
        ],
        "candidate_slots": SLOTS,
        "same_topology_references": SLOTS,
        "direct_equal_probe_controls": {
            "candidate_compact": "control_compact",
            "candidate_larger_compact": "control_larger_compact",
        },
        "seed": 331079,
        "scope": "Prospective independent arithmetic held out from both labeled and unlabeled fitting. "
        "Four original mechanism families each contribute six underlying cases with two wordings. "
        "Verify the same exact integer by two methods and predeclare one plausible alternative per task "
        "as a diagnostic, not an observed logit-near state. Use the same native BF16 physical B8, fixed "
        "prompt layout, generation cap, ordering and natural EOS for every role. Primary score is exact "
        "marked integer with native EOS over the entire fixed bank. Pair by underlying task across wordings "
        "with a 95% paired bootstrap lower bound of -5 pp for noninferiority. For matched repair/control "
        "at equal fit-probe count, fit-budget equality requires separate construction records. Fixed "
        "preexisting parent accuracy and frozen tempting-error transitions are descriptive diagnostics. "
        "No holdout behavior chooses prompts, weights, or model selection.",
    }
    write_json(LOCK, plan)
    return plan


def role_rows(plan, bank, role):
    _, model_digest = native.model_for(plan, role)
    evidence, book = {}, {}
    for group in native.GROUPS:
        book[group] = {}
        rows = bank[group]
        for start in range(0, len(rows), plan["batch"]):
            ids = [row["id"] for row in rows[start : start + plan["batch"]]]
            scores = native.read_result(role, group, start, model_digest, ids)
            book[group].update((row["id"], row) for row in scores)
            receipt, _ = native.packet_paths(role, group, start)
            evidence[str(receipt)] = sha(receipt)
    return book, evidence


def paired(plan, banks, ids, left, right):
    a = np.array([[left[g][k]["strict"] for k in ids] for g in native.GROUPS], dtype=int)
    b = np.array([[right[g][k]["strict"] for k in ids] for g in native.GROUPS], dtype=int)
    wrong = np.array(
        [
            [right[group][r["id"]]["explicit_answer"] == r["distractor"] for r in banks[group]]
            for group in native.GROUPS
        ]
    )
    change = a - b
    effects = (100 * change).mean(axis=0)
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    ci = np.quantile(effects[draws].mean(axis=1), [0.025, 0.975]).tolist()
    offsets = [row["family"] for row in banks[native.GROUPS[0]]]
    counts = {}
    for family in ("all", *plan["families"]):
        mask = np.array([family == "all" or label == family for label in offsets], dtype=bool)
        counts[family] = {
            "tasks": int(mask.sum()),
            "candidate_by_wording": a[:, mask].sum(axis=1).tolist(),
            "reference_by_wording": b[:, mask].sum(axis=1).tolist(),
            "both_candidate": int(a[:, mask].all(axis=0).sum()),
            "both_reference": int(b[:, mask].all(axis=0).sum()),
            "gains": int((change[:, mask] > 0).sum()),
            "losses": int((change[:, mask] < 0).sum()),
            "reference_predeclared_alternative": int(wrong[:, mask].sum()),
            "reference_alternative_to_strict_candidate": int((wrong[:, mask] & (a[:, mask] == 1)).sum()),
            "delta_pp": float(effects[mask].mean()),
        }
    return {
        "counts": counts,
        "ci95_pp": ci,
        "passes_noninferiority": ci[0] >= plan["noninferiority_lower_pp"],
    }


def compare(plan, roles):
    banks = READ(ROWS)
    ids = [row["id"] for row in banks[native.GROUPS[0]]]
    if len(ids) != plan["n_tasks"] or any([row["id"] for row in banks[g]] != ids for g in native.GROUPS):
        raise ValueError("Both wordings must cover all original paired task IDs")
    references = {role: plan["same_topology_references"][role] for role in roles}
    comparisons = [(role, other) for role, other in references.items()]
    comparisons.extend(
        (role, control)
        for role, control in plan["direct_equal_probe_controls"].items()
        if role in roles and control in roles
    )
    rows, packets = {}, {}
    for role in set(roles) | set(references.values()):
        rows[role], evidence = role_rows(plan, banks, role)
        packets.update(evidence)
    out = {
        "protocol_sha256": sha(LOCK),
        "n_tasks": len(ids),
        "wording_order": list(native.GROUPS),
        "comparisons": {f"{a}_vs_{b}": paired(plan, banks, ids, rows[a], rows[b]) for a, b in comparisons},
        "packets": packets,
    }
    native.PRIVATE_WRITE(WORK / ("comparison_" + "_".join(roles) + ".json"), out)
    print("Paired aggregate sealed", len(comparisons), flush=True)


if __name__ == "__main__":
    with patch.multiple(
        native,
        REPORT=REPORT,
        WORK=WORK,
        LOCK=LOCK,
        ROWS=ROWS,
        freeze=freeze,
        register=fifth.register,
        compare=compare,
    ):
        native.main()
