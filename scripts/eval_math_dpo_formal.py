"""Run one frozen DPO entity under the old specialty and utility protocols."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

from scripts import math_code_channel_formal as formal
from scripts import math_full_sequence_dpo as experiment
from scripts import report_math_code_channel_formal as formal_report
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

DIAG = REPORTS / "math_full_sequence_dpo_external_scores.json"
LOCK = REPORTS / "math_full_sequence_dpo_formal_lock.json"
SCORES = REPORTS / "math_full_sequence_dpo_formal_scores.json"
COMBINED = REPORTS / "math_full_sequence_dpo_formal_decision.json"
ROOT = experiment.ROOT / "formal_diagnostic"
OUTPUTS = ROOT / "results/generation"
OLD_UTILITY = REPORTS / "math_code_channel_swap_general_quality" / "protocol.json"
UTILITY = REPORTS / "math_full_sequence_dpo_formal_general"
UTILITY_RESULTS = experiment.ROOT / "formal_general"
COUNT = 7_298_011_136


def protocol():
    cfg = read_json(experiment.PLAN)
    experiment.lock_protocol(cfg)
    small, external = read_json(experiment.SCORES), read_json(DIAG)
    if small["eligible_for_formal"] or external["qualifies_progressive_diagnostic"]:
        raise ValueError("this registration assumes both original gates were explicitly false")
    prev_cfg = read_json(formal.PLAN)
    previous = formal.freeze(prev_cfg)
    candidate = cfg["candidate"]
    meta_path = experiment.ART / candidate / "fusion.json"
    verify(experiment.LOCK, read_json(meta_path)["lock_sha256"])
    for split in ("development", "independent"):
        verify(meta_path, read_json(experiment.ROOT / f"{candidate}_{split}.json")["model_manifest_sha256"])
    verify(meta_path, external["receipts"][candidate]["checkpoint_sha256"])
    caches = {
        "olmo-code": Path(prev_cfg["code_layered_formal_cache"]),
        "olmo-math31": formal.OUTPUTS / "olmo-math31",
    }
    witness = {}
    for name, folder in caches.items():
        rows, receipt = formal.validate_rows(
            folder, prev_cfg, name, previous["expected_ids"], previous["common_settings"]
        )
        if len(rows) != 1483 or not all(receipt["verification"]["top1"]):
            raise ValueError("the original teacher runs must be complete and verified")
        witness[name] = {
            "path": str(folder),
            "sha256": {
                f: sha(folder / f) for f in ("formal.config.json", "formal.jsonl", "formal.done.json")
            },
        }
    locked = {
        "kind": "separate formal diagnostic of one immutable DPO entity, after both original preregistered admissions failed",
        "original_small_qualification": False,
        "original_external_qualification": False,
        "small_scores_sha256": sha(experiment.SCORES),
        "external_88_scores_sha256": sha(DIAG),
        "candidate": candidate,
        "candidate_manifest_sha256": sha(meta_path),
        "candidate_fit_lock_sha256": sha(experiment.LOCK),
        "teacher_manifests_sha256": cfg["sources"],
        "expected_parameters": COUNT,
        "expected_tasks": {"gsm8k": 1319, "humaneval": 164},
        "expected_ids": previous["expected_ids"],
        "common_settings": previous["common_settings"],
        "bootstrap_seed": previous["bootstrap_seed"],
        "bootstrap_reps": previous["bootstrap_reps"],
        "prompt_token_sequences_sha256": previous["prompt_token_sequences_sha256"],
        "primary": previous["primary"],
        "supplemental": previous["supplemental"],
        "code_layered_formal_cache": str(caches["olmo-code"]),
        "math_layered_formal_cache": str(caches["olmo-math31"]),
        "original_full_generation_lock_sha256": sha(formal.LOCK),
        "original_teacher_outputs": witness,
        "source_sha256": {
            str(path): sha(path)
            for path in (
                Path(__file__),
                Path(formal.__file__),
                Path(formal_report.__file__),
                formal.PLAN,
                OLD_UTILITY,
                Path("scripts/score_olmo_channel_swap_choices.py"),
            )
        },
        "final_evidence_gate": "strictly positive paired 95 percent lower bound over per-resample best complete teacher and all original utility gates pass",
    }
    if LOCK.exists():
        if read_json(LOCK) != locked:
            raise ValueError("the separate formal diagnostic changed after freeze")
    else:
        write_json(LOCK, locked)
    return locked


def bind(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.symlink_to(target.resolve(), target_is_directory=True)
    except FileExistsError:
        if path.resolve() != target.resolve():
            raise


def bind_formal(locked):
    for name, src in locked["original_teacher_outputs"].items():
        folder = Path(src["path"])
        for file, digest in src["sha256"].items():
            verify(folder / file, digest)
        bind(OUTPUTS / name, folder)
    formal.PLAN, formal.LOCK, formal.ROOT, formal.OUTPUTS = LOCK, LOCK, ROOT, OUTPUTS
    formal.dev = SimpleNamespace(LOCK=experiment.LOCK, ARTIFACTS=experiment.ART)
    formal.freeze = lambda _: locked


def run_formal(locked, device):
    bind_formal(locked)
    formal.generate_model(locked, locked["candidate"], device)


def report_formal(locked):
    bind_formal(locked)
    formal_report.SCORES = SCORES
    formal_report.main()


def choice_tool(locked):
    from scripts import score_olmo_channel_swap_choices as choice

    choice.MODEL = experiment.ART / locked["candidate"]
    choice.MANIFEST = locked["candidate_manifest_sha256"]
    choice.ALIAS = "math_full_sequence_dpo"
    return choice


def utility_freeze(locked, device):
    choice = choice_tool(locked)
    previous = read_json(OLD_UTILITY)
    native = read_json(choice.NATIVE)
    base = Path(native["model_paths"]["teacher"])
    tokenizer_path = base / "tokenizer.json"
    expected_tokenizer = native["frozen_files"]["teacher"]["tokenizer.json"]["sha256"]
    verify(tokenizer_path, expected_tokenizer)
    if native["gate"]["macro_tasks"] != list(choice.COUNTS) or native["gate"] != previous["gate"]:
        raise ValueError("unexpected original three-task utility protocol")
    checkpoint = choice.MODEL / "fusion.json"
    verify(checkpoint, choice.MANIFEST)
    candidate = read_json(checkpoint)
    if candidate["method"] != locked["candidate"] or candidate["total_parameters"] != COUNT:
        raise ValueError("wrong native utility candidate")
    files = {**candidate["extra_files"], **candidate["shards"], "fusion.json": choice.MANIFEST}
    for name, digest in files.items():
        if not name.endswith(".safetensors"):
            verify(choice.MODEL / name, digest)
    native["datasets"] = {task: native["datasets"][task] for task in choice.COUNTS}
    native["model_paths"] = {"teacher": str(base), choice.ALIAS: str(choice.MODEL)}
    native["frozen_files"] = {
        "teacher": native["frozen_files"]["teacher"],
        choice.ALIAS: {name: {"sha256": digest} for name, digest in files.items()},
    }
    native["frozen_files"][choice.ALIAS]["tokenizer.json"] = {
        "sha256": expected_tokenizer,
        "path": str(tokenizer_path),
    }
    detail = {
        "source_protocol_sha256": sha(choice.NATIVE),
        "script_sha256": sha(Path(choice.__file__)),
        "reporter_sha256": sha(Path("scripts/report_query_quality_gate.py")),
        "prefix_audit_sha256": sha(Path("scripts/score_olmo_context_rebalanced_choices.py")),
        "candidate_exact_files": files,
        "shared_tokenizer_path": str(tokenizer_path),
        "expected_parameters": COUNT,
        "device": device,
        "qualification_scope": "retain the previous three English multiple-choice gates; independent diagnostic",
        "original_channel_utility_protocol_sha256": sha(OLD_UTILITY),
        "formal_registration_sha256": sha(LOCK),
        "new_wrapper_sha256": sha(Path(__file__)),
    }
    result = UTILITY / "protocol.json"
    if result.exists():
        old = read_json(result)
        old_detail = old["same_parameter_utility"]
        if any(old_detail[k] != v for k, v in detail.items()):
            raise ValueError("registered DPO utility protocol changed")
        return choice
    a = Tokenizer.from_file(str(tokenizer_path))
    b = Tokenizer.from_file(str(choice.MODEL / "tokenizer.json"))
    evidence = {}
    for task, spec in native["datasets"].items():
        if spec != previous["datasets"][task]:
            raise ValueError(f"the previously evaluated English utility dataset changed: {task}")
        cache = choice.TEACHER_RUNS / task / "teacher"
        prior = previous["same_parameter_utility"]["preflight"][task]
        verify(cache / f"{task}.jsonl", prior["teacher_rows_sha256"])
        verify(cache / "collected.json", prior["teacher_receipt_sha256"])
        for field in ("file", "manifest"):
            verify(spec[field]["path"], spec[field]["sha256"])
        meta, older = choice.checked_runs(native, choice.TEACHER_RUNS, "teacher", task)
        rows = list(choice.read_jsonl(spec["file"]["path"]))
        if (
            meta["parameters"] != COUNT
            or len(rows) != choice.COUNTS[task]
            or {x["id"]: x["label"] for x in rows} != {x["id"]: x["label"] for x in older}
        ):
            raise ValueError(f"the prior English utility item IDs differ: {task}")
        count = choice.audit_prefix(rows, a, native["settings"]["context_length"])
        match = choice.same_token_ids(rows, a, b)
        if count != prior["choices_with_exact_prefix"] or match != prior["identical_tokenized_inputs_sha256"]:
            raise ValueError(
                f"the DPO native tokenizer prompts differ from the prior utility experiment: {task}"
            )
        evidence[task] = dict(prior)
        print("general prompt/token audit", task, len(rows), count, flush=True)
    native["same_parameter_utility"] = {**detail, "preflight": evidence}
    UTILITY.mkdir(parents=True, exist_ok=True)
    write_json(result, native)
    return choice


def general(locked, device):
    choice = utility_freeze(locked, device)
    choice.evaluate(SimpleNamespace(report=UTILITY, results=UTILITY_RESULTS, device=device))


def finish(locked):
    verify(LOCK, read_json(SCORES)["formal_lock_sha256"])
    candidate_gate = read_json(UTILITY / "quality_gate_decisions.json")["math_full_sequence_dpo"]
    verify(UTILITY / "protocol.json", candidate_gate["protocol_sha256"])
    original_gates = read_json(UTILITY / "protocol.json")["gate"]
    result = read_json(SCORES)["primary"]["specialty"]["candidate_vs_max_teacher"]
    met = result["paired_95_pp"][0] > 0 and candidate_gate["qualification"] == "pass"
    final = {
        "registration_sha256": sha(LOCK),
        "candidate_sha256": locked["candidate_manifest_sha256"],
        "original_small_admission": False,
        "original_88_admission": False,
        "independent_formal_diagnostic": result,
        "original_utility_qualification": candidate_gate["qualification"],
        "original_utility_rules": original_gates,
        "meets_joint_formal_evidence": met,
        "formal_scores_sha256": sha(SCORES),
        "utility_scores_sha256": sha(UTILITY / "quality_gate.csv"),
    }
    write_json(COMBINED, final)
    print(final, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "report", "general", "finish"))
    ap.add_argument("--device", default="cuda:4")
    a = ap.parse_args()
    locked = protocol()
    if a.action == "freeze":
        print("separate formal registration", sha(LOCK), flush=True)
    elif a.action == "run":
        run_formal(locked, a.device)
    elif a.action == "report":
        report_formal(locked)
    elif a.action == "general":
        general(locked, a.device)
    else:
        finish(locked)


if __name__ == "__main__":
    main()
