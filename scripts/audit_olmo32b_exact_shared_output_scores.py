"""Verify raw language and utility score parity for the shared output rows."""

from pathlib import Path

import olmo32b_exact_shared_output_rows as trial


LANGUAGE = (
    "development/wiki_pg19_validation.jsonl",
    "development/wiki_c4_validation.jsonl",
    "fresh_c4.jsonl",
    "holdout/pg19_2048.jsonl",
    "holdout/c4_2048.jsonl",
    "holdout/pg19_8192.jsonl",
    "generation.json",
)
COUNTS = {"wiki_test": 60, "piqa": 1838, "arc_easy": 2048, "hellaswag": 2048}


def run():
    a = trial.PARENT_REPORT
    b = trial.REPORT / trial.ROLE
    outcome = trial.REPORT / "outcome.json"
    if trial.base.read(outcome) != {"selected": trial.ROLE, "independent_pass": True,
                                   "original_utility": "pass", "finished": True}:
        raise ValueError("The original standalone quality gate has not passed")
    lang = {}
    for file in LANGUAGE:
        content = (b / file).read_bytes()
        if (a / file).read_bytes() != content:
            raise ValueError(f"An original file is not byte-identical: {file}")
        lang[file] = {"sha256": trial.shared.sha256(b / file), "byte_identical": True}
    tasks = {}
    for task, count in COUNTS.items():
        old = trial.PARENT / "original_utility_rows" / task / trial.anchor.ROLE / f"{task}.jsonl"
        new = trial.OUT / trial.ROLE / "original_utility_rows" / task / trial.ROLE / f"{task}.jsonl"
        content = new.read_bytes()
        if old.read_bytes() != content or len(content.splitlines()) != count:
            raise ValueError(f"Original utility rows changed for {task}")
        tasks[task] = {"items": count, "sha256": trial.shared.sha256(new), "byte_identical": True}
    refs = (Path(__file__), outcome, b / "original_utility" / "quality_gate_decisions.json", a / "admission.json")
    report = {"source_sha256": {str(f): trial.shared.sha256(f) for f in refs},
              "language_and_native_generation": lang, "original_utility_student_rows": tasks,
              "candidate_manifest_sha256": trial.shared.sha256(trial.OUT / trial.ROLE / trial.MANIFEST),
              "parent_manifest_sha256": trial.shared.sha256(trial.PARENT / trial.MANIFEST)}
    trial.shared.save(trial.REPORT / "final_exact_score_audit.json", report)
    print(f"{len(lang)} language/generation files and {sum(COUNTS.values()):,} utility rows byte-identical", flush=True)


if __name__ == "__main__":
    run()
