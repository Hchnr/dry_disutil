"""Score the immutable branch-preference edit under the original full protocols."""

import argparse
import hashlib
import json
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation import load_rows, prompt, run
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import decoder_layer_rope
from scripts import eval_math_delta_code_revision as revision
from scripts import eval_math_dpo_formal as utility
from scripts import math_code_channel_formal as formal
from scripts import olmo_code_revision_branch_preference as branch
from scripts import report_math_code_channel_formal as scoring
from scripts.ifeval_run import sha, verify, write_json


MODEL = branch.CACHE / "repair"
MANIFEST = MODEL / "fusion.json"
CANDIDATE = "repair"
TEACHERS = ("olmo-code31", "olmo-code", "olmo-math31")
TASKS = ("gsm8k", "humaneval")
FILES = ("formal.config.json", "formal.jsonl", "formal.done.json")
ROOT = branch.WORK / "formal"
OUTPUT = ROOT / "results/generation"
LOCK = branch.REPORT / "formal_protocol.json"
SCORES = branch.REPORT / "formal_scores.json"


def freeze():
    previous = branch.read(revision.LOCK)
    prior_scores = branch.REPORT / "scores.json"
    blind = branch.read(prior_scores)
    physical = branch.read(MANIFEST)
    verify(branch.PLAN, physical["plan_sha256"])
    verify(branch.FIT, physical["fit_sha256"])
    verify(branch.PLAN, blind["plan_sha256"])
    verify(branch.FIT, blind["fit_sha256"])
    for name, digest in blind["records"].items():
        verify(branch.WORK / f"blind_{name}.json", digest)
    for name, digest in physical["extra_files"].items():
        verify(MODEL / name, digest)
    if physical["total_parameters"] != previous["expected_parameters"] or blind["eligible"]:
        raise ValueError("Expected same-parameter study without original small-screen admission")

    files = {Path(__file__), Path(formal.__file__), Path(utility.__file__), Path(scoring.__file__),
             branch.PLAN, branch.FIT, MANIFEST, prior_scores, revision.LOCK,
             revision.SCORES, Path("configs/generation.json")}
    manifest = Path("data/diagnostics/manifest.json")
    common = previous["common_settings"]
    verify(manifest, common["input_hash"])
    config = common["config"]
    if branch.read(Path("configs/generation.json")) != config:
        raise ValueError("Canonical generation settings changed")
    files.update([manifest, Path(config["tokenizer"])])
    verify(Path(config["tokenizer"]), common["tokenizer_hash"])
    for name, digest in common["scorer_hashes"].items():
        path = Path("src/drydistill") / name
        verify(path, digest)
        files.add(path)

    reference = Tokenizer.from_file(config["tokenizer"])
    candidate = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    sequence = hashlib.sha256()
    for task in TASKS:
        data = manifest.parent / f"{task}.jsonl"
        verify(data, branch.read(manifest)[data.name])
        files.add(data)
        rows = load_rows(task)
        if [r["id"] for r in rows] != previous["expected_ids"][task]:
            raise ValueError(f"Canonical item IDs changed for {task}")
        for row in rows:
            text, budget = prompt(row, config)
            ids = reference.encode(text, add_special_tokens=False).ids
            if ids != candidate.encode(text, add_special_tokens=False).ids:
                raise ValueError(f"Candidate tokenizer changes formal prompt IDs at {row['id']}")
            sequence.update(json.dumps((task, row["id"], ids, budget)).encode())
    if sequence.hexdigest() != previous["prompt_token_sequences_sha256"]:
        raise ValueError("Frozen formal prompt sequence changed")
    if sha(MODEL / "tokenizer.json") != sha(Path("data/models/olmo-code31/tokenizer.json")):
        raise ValueError("Candidate no longer carries Code3.1's tokenizer")

    locked = {k: previous[k] for k in (
        "teacher_manifests_sha256", "expected_parameters", "expected_tasks", "expected_ids",
        "common_settings", "bootstrap_seed", "bootstrap_reps", "prompt_token_sequences_sha256")}
    locked["candidate"] = CANDIDATE
    locked["candidate_manifest_sha256"] = sha(MANIFEST)
    locked["small_screen_eligible"] = False
    locked["scope"] = "Additional immutable full-size diagnostic after original blind admission failed"
    locked["contrast"] = "Code3.1 primary paired reference; Code3.1, old Code and Math3.1 max recomputed within each resample"
    archives = {name: Path(spec["path"]) for name, spec in previous["original_teacher_outputs"].items()}
    archives[TEACHERS[0]] = revision.OUTPUTS / TEACHERS[0]
    witnesses = {}
    prior = branch.read(revision.SCORES)
    verify(revision.LOCK, prior["lock_sha256"])
    for name in TEACHERS:
        folder = archives[name]
        teacher = Path("data/models") / name / "source.json"
        verify(teacher, locked["teacher_manifests_sha256"][name])
        files.add(teacher)
        if name in previous["original_teacher_outputs"]:
            for file, digest in previous["original_teacher_outputs"][name]["sha256"].items():
                verify(folder / file, digest)
        else:
            verify(folder / "formal.jsonl", prior["results"][name]["rows_sha256"])
        _, done = formal.validate_rows(folder, locked, name, locked["expected_ids"], common)
        if not all(done["verification"]["top1"]):
            raise ValueError(f"Failed cached native continuation preflight for {name}")
        witnesses[name] = {"path": str(folder), "files": {f: sha(folder / f) for f in FILES}}
    locked["teacher_outputs"] = witnesses
    locked["inputs"] = {str(path): sha(path) for path in sorted(files)}
    if LOCK.exists():
        if branch.read(LOCK) != locked:
            raise ValueError("Additional formal protocol changed after registration")
    else:
        write_json(LOCK, locked)
    return locked


def validated(locked, name, folder):
    formal.dev = SimpleNamespace(ARTIFACTS=branch.CACHE)
    rows, done = formal.validate_rows(folder, locked, name, locked["expected_ids"], locked["common_settings"])
    if not all(done["verification"]["top1"]):
        raise ValueError(f"Failed native continuation preflight for {name}")
    return rows, done


def generate(locked, device):
    for name, digest in branch.read(MANIFEST)["shards"].items():
        verify(MODEL / name, digest)
    for link, target in ((ROOT / "configs", Path("configs")), (ROOT / "data", Path("data")),
                         (ROOT / "artifacts/f" / CANDIDATE, MODEL)):
        utility.bind(link, target)
    output = OUTPUT / CANDIDATE
    if (output / "formal.jsonl").exists() and not (output / "formal.done.json").exists():
        raise ValueError("Archive partial results before a clean full diagnostic")
    print("frozen additional diagnostic", sha(LOCK), "device", device, flush=True)
    with chdir(ROOT), decoder_layer_rope():
        run(CANDIDATE, "formal", device, locked["common_settings"]["batch"])
    validated(locked, CANDIDATE, output)


def report(locked):
    names = (*TEACHERS, CANDIDATE)
    ids = locked["expected_ids"]
    labels = {r["id"]: r["answer"] for r in load_rows("gsm8k")}
    evidence, per_model = {}, []
    for name in names:
        path = OUTPUT / name
        if name in TEACHERS:
            archived = locked["teacher_outputs"][name]
            path = Path(archived["path"])
            for file, digest in archived["files"].items():
                verify(path / file, digest)
        rows, done = validated(locked, name, path)
        evidence[name] = {"files": {file: sha(path / file) for file in FILES},
                          "verification": done["verification"], "parameters": done["parameters"]}
        keyed = {(r["task"], r["id"]): r for r in rows}
        per_model.append(scoring.summaries({t: [keyed[t, i] for i in ids[t]] for t in TASKS}, labels))
    arrays = {k: np.asarray([model[k] for model in per_model], dtype=float) for k in per_model[0]}
    reps, seed = locked["bootstrap_reps"], locked["bootstrap_seed"]
    points, draws = bootstrap({k: arrays[k] for k in TASKS}, reps, seed)
    for key in set(arrays) - set(TASKS):
        m, d = bootstrap({key: arrays[key]}, reps, seed)
        points[key], draws[key] = m[key], d[key]
    result = {"formal_protocol_sha256": sha(LOCK), "evidence": evidence,
              "counts": {k: dict(zip(names, a.sum(1).astype(int).tolist(), strict=True)) for k, a in arrays.items()},
              "metrics": {k: {
                  "percent": dict(zip(names, values.tolist(), strict=True)),
                  "versus_code31": scoring.paired(values[-1]-values[0], draws[k][-1]-draws[k][0]),
                  "versus_best_teacher": scoring.paired(values[-1]-values[:-1].max(), draws[k][-1]-draws[k][:-1].max(axis=0))
              } for k, values in points.items()},
              "original_small_screen_eligible": locked["small_screen_eligible"]}
    write_json(SCORES, result)
    print(result["counts"], result["metrics"]["specialty"], flush=True)


def general(locked, device):
    from scripts import score_olmo_channel_swap_choices as choice

    choice.MODEL, choice.MANIFEST, choice.ALIAS = MODEL, locked["candidate_manifest_sha256"], "branch_preference"
    utility.LOCK = LOCK
    utility.UTILITY, utility.UTILITY_RESULTS = branch.REPORT / "general_quality", branch.WORK / "general_quality"
    utility.choice_tool = lambda _: choice
    utility.general(locked, device)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "report", "general"))
    ap.add_argument("--device", default="cuda:5")
    args = ap.parse_args()
    locked = freeze()
    if args.action == "freeze":
        print(sha(LOCK), locked["expected_tasks"], flush=True)
    elif args.action == "run":
        generate(locked, args.device)
    elif args.action == "report":
        report(locked)
    else:
        general(locked, args.device)


if __name__ == "__main__":
    main()
