"""Launch the unchanged paired-phase solver with a precisely matched The/Let objective."""

import argparse
from pathlib import Path

from scripts import math_phase_transfer as engine
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_phase_the_let.json")
ORIGINAL = Path("configs/math_phase_transfer.json")
ORIGINAL_LOCK = REPORTS / "math_phase_transfer_lock.json"
MOTIVATION = REPORTS / "math_phase_continuation_audit.json"
STEM = "math_phase_the_let"
NAME = "math31-the-let-phase-on-code"
ROOT = Path("results/ifeval_fusion") / STEM
PROVENANCE = REPORTS / f"{STEM}_provenance.json"


def as_questions(rows):
    return [{"question": f"{story} {question} {work}"} for story, a, b, work in rows for question in (a, b)]


def configure():
    settings = read_json(PLAN)
    verify(Path(engine.__file__), settings["engine_sha256"])
    verify(ORIGINAL, settings["original_config_sha256"])
    verify(ORIGINAL_LOCK, settings["original_lock_sha256"])
    verify(MOTIVATION, settings["continuation_audit_sha256"])
    baseline = read_json(ORIGINAL)
    old_lock = read_json(ORIGINAL_LOCK)
    engine.verify(Path("src/drydistill/phase_transfer.py"), old_lock["solver_sha256"])
    if settings["answer_openers"] != ["The"] or settings["review_openers"] != ["Let"]:
        raise ValueError("The predeclared first-token contrast changed")
    if not 6 <= len(settings["independent"]) <= 8:
        raise ValueError("Expected a freshly authored set of six to eight held-back pairs")
    changed = ("answer_openers", "review_openers", "independent")
    config = {**baseline, **{key: settings[key] for key in changed}}
    extra = engine.diagnostic.overlap_audit(
        as_questions(settings["independent"]), as_questions(baseline["independent"])
    )
    fit_vs_new_full = engine.diagnostic.overlap_audit(
        as_questions(baseline["construction"]), as_questions(settings["independent"])
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    engine.PLAN = ROOT / "effective_plan.json"
    engine.LOCK = REPORTS / f"{STEM}_lock.json"
    engine.LOCAL = REPORTS / f"{STEM}_probes.json"
    engine.SCORES = REPORTS / f"{STEM}_scores.json"
    engine.NAME = NAME
    engine.ARTIFACT = Path("/tmp/dry_disutil_20261218") / STEM / NAME
    engine.WORKSPACE = ROOT
    if engine.PLAN.exists() and read_json(engine.PLAN) != config:
        raise ValueError("The derived plan changed after its first materialization")
    if not engine.PLAN.exists():
        write_json(engine.PLAN, config)
    frozen = engine.protocol(config)
    for split in ("construction", "protect_code", "independent_code"):
        if frozen["inputs"][split] != old_lock["inputs"][split]:
            raise ValueError(f"The older frozen tokenized inputs changed: {split}")
    if frozen["construction_input_tokens"] != old_lock["construction_input_tokens"]:
        raise ValueError("The original fit token count changed")
    if frozen["marker_ids"] != [791, 10267]:
        raise ValueError("The exact The/Let vocabulary mapping changed")
    expected = {
        "launcher_sha256": sha(Path(__file__)),
        "settings_sha256": sha(PLAN),
        "engine_sha256": sha(Path(engine.__file__)),
        "solver_sha256": frozen["solver_sha256"],
        "original_config_sha256": sha(ORIGINAL),
        "original_lock_sha256": sha(ORIGINAL_LOCK),
        "motivation_audit_sha256": sha(MOTIVATION),
        "effective_plan_sha256": sha(engine.PLAN),
        "engine_lock_sha256": sha(engine.LOCK),
        "changed_configuration_fields": list(changed),
        "same_original_tokenized_splits": ["construction", "protect_code", "independent_code"],
        "heldback_math_pairs": len(config["independent"]),
        "full_story_question_work_overlap_vs_previous_heldback": extra,
        "full_story_question_work_overlap_vs_fit": fit_vs_new_full,
    }
    if PROVENANCE.exists() and read_json(PROVENANCE) != expected:
        raise ValueError("The independent launcher changed after freeze")
    if not PROVENANCE.exists():
        write_json(PROVENANCE, expected)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "run", "report"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    cfg = configure()
    if args.action == "construct":
        engine.construct(cfg, args.device)
    elif args.action == "run":
        engine.run(cfg, args.device)
    elif args.action == "report":
        engine.report(cfg)
    else:
        print("Frozen The/Let launcher", sha(PROVENANCE), "engine protocol", sha(engine.LOCK), flush=True)


if __name__ == "__main__":
    main()
