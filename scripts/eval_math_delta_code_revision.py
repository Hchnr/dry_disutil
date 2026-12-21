"""Transfer the frozen interpolation rule to the official OLMo 3.1 Code teacher."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import load_rows, prompt
from drydistill.generation_report import bootstrap
from scripts import eval_math_delta_formal as original
from scripts import eval_math_dpo_formal as official
from scripts import math_delta_path_fold as fold
from scripts import math_delta_path_protocol as experiment
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired, summaries

CODE = "olmo-code31"
REVISION = "1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90"
REPO = "allenai/Olmo-3.1-7B-RL-Zero-Code"
MATH = "olmo-math31"
STUDENT = "directional-code31"
MODELS = Path("data/models")
ROOT = experiment.WORK / "code31_transfer"
OUTPUTS = ROOT / "results/generation"
INITIAL_REGISTRATION = REPORTS / "math_delta_code_revision_registration.json"
REGISTRATION = REPORTS / "math_delta_code_revision_compatible.json"
LOCK = REPORTS / "math_delta_code_revision_lock.json"
SCORES = REPORTS / "math_delta_code_revision_scores.json"
UTILITY = REPORTS / "math_delta_code_revision_general"


def seal(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"frozen document changed: {path}")
    else:
        write_json(path, data)
    return data


def tokenizer_audit(settings):
    paths = [MODELS / name / "tokenizer.json" for name in (CODE, MATH)]
    verify(paths[0], settings["tokenizer_hash"])
    code, math = map(read_json, paths)
    code_model, math_model = (d.pop("model") for d in (code, math))
    code_added, math_added = ({r["id"]: r for r in d.pop("added_tokens")} for d in (code, math))
    code_vocab, math_vocab = ({i: k for k, i in d.pop("vocab").items()} for d in (code_model, math_model))
    if code != math or code_model != math_model or code_vocab.keys() != math_vocab.keys():
        raise ValueError("different token ID inventory or tokenizer rules")
    remapped = {i: [word, math_vocab[i]] for i, word in code_vocab.items() if word != math_vocab[i]}
    changed_added = {i for i in code_added.keys() | math_added.keys() if code_added.get(i) != math_added.get(i)}
    if changed_added != remapped.keys() or changed_added & set(settings["config"]["stops"]):
        raise ValueError("remapping goes beyond reserved text labels or touches stop IDs")
    for i, (a, b) in remapped.items():
        if (code_added[i] | {"content": b}) != math_added[i] or code_added[i]["content"] != a:
            raise ValueError(f"token {i} changes more than its text label")
    encoders = [Tokenizer.from_file(str(p)) for p in paths]
    covered = {}
    for task in ("gsm8k", "humaneval"):
        text = [prompt(row, settings["config"])[0] for row in load_rows(task)]
        left, right = [t.encode_batch(text, add_special_tokens=False) for t in encoders]
        if any(a.ids != b.ids or remapped.keys() & set(a.ids) for a, b in zip(left, right, strict=True)):
            raise ValueError(f"different token IDs in the frozen {task} prompts")
        covered[task] = len(text)
    return {"canonical_code_tokenizer_sha256": sha(paths[0]), "math_tokenizer_sha256": sha(paths[1]),
            "renamed_token_ids": {str(i): value for i, value in sorted(remapped.items())},
            "prompt_id_agreement_counts": covered, "decoder_uses_frozen_canonical_tokenizer": True}


def register():
    reference = original.freeze()
    initial = read_json(INITIAL_REGISTRATION)
    verify(fold.FIT, initial["fit_sha256"])
    verify(original.LOCK, initial["existing_directed_registration"])
    if (initial["repo"], initial["revision"], initial["dose"], initial["selected_groups"]) != (
        REPO, REVISION, fold.DOSE, read_json(fold.FIT)["selected"]
    ):
        raise ValueError("revise the compatibility preflight without changing the initial mapping")
    return seal(REGISTRATION, initial | {"initial_registration_sha256": sha(INITIAL_REGISTRATION),
                "compatibility_reason": "The raw-file identity check failed before exporting the student. "
                "The canonical ordinary input IDs and original score/decoding protocol are verified below.",
                "tokenizer_audit": tokenizer_audit(reference["common_settings"]),
                "source_sha256": sha(Path(__file__))})


def verify_sources():
    file = MODELS / CODE / "source.json"
    meta = read_json(file)
    if meta["repo"] != REPO or meta["revision"] != REVISION:
        raise ValueError("wrong official Code 3.1 revision")
    weights = [Weights(MODELS / role) for role in (CODE, MATH)]
    for model in weights:
        hashes = model.source["weights"]
        if set(hashes) != set(model.mapping.values()) or len(hashes) != 3:
            raise ValueError(f"incomplete official shard inventory: {model.path}")
        for shard, digest in hashes.items():
            verify(model.path / shard, digest)
    return weights


@torch.inference_mode()
def export(registration):
    anchor, math = verify_sources()
    if set(anchor.mapping) != set(math.mapping):
        raise ValueError("cross-revision projection inventory changed")
    groups = fold.task_groups()
    selected = registration["selected_groups"]
    target = experiment.ARTIFACTS / STUDENT
    target.mkdir(parents=True, exist_ok=True)
    if (target / "fusion.json").exists():
        raise FileExistsError(target / "fusion.json")
    ROOT.mkdir(parents=True, exist_ok=True)
    energy = np.zeros(len(selected), dtype=float)
    changed = []
    record = {"method": STUDENT, "lock_sha256": sha(experiment.LOCK), "revision_registration_sha256": sha(REGISTRATION),
              "shards": {}, "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
    with ExitStack() as files:
        teacher_shards = {name: files.enter_context(safe_open(math.path / name, framework="pt", device="cpu"))
                          for name in sorted(set(math.mapping.values()))}
        for name in sorted(set(anchor.mapping.values())):
            path = anchor.path / name
            with safe_open(path, framework="pt", device="cpu") as base:
                keys = base.keys()
                weights = {}
                for key in keys:
                    old = base.get_tensor(key)
                    group = groups.get(key)
                    if group is None or not selected[group]:
                        weights[key] = old
                        continue
                    donor = teacher_shards[math.mapping[key]].get_tensor(key)
                    new = weights[key] = fold.rounded_source(old, donor)
                    shift = float((new.float() - old.float()).square().sum(dtype=torch.float64))
                    energy[group] += shift
                    if shift:
                        changed.append(key)
                link = None if any(key in changed for key in keys) else (path, anchor.source["weights"][name])
                saved, _ = _serialize(target, name, weights, record, shared=link)
                with safe_open(saved, framework="pt", device="cpu") as check:
                    if any(not torch.equal(w, check.get_tensor(key)) for key, w in weights.items()):
                        raise ValueError("physical code revision export differs from the frozen rule")
            print("wrote", saved, flush=True)
    if record["index"]["metadata"]["total_parameters"] != registration["expected_parameters"]:
        raise ValueError("physical representation changed the parameter budget")
    record.update(actual_squared_displacement=energy.tolist(), changed_tensors=changed)
    finalize(STUDENT, anchor, target, {"results": str(ROOT)}, record)


def bind():
    official.LOCK, official.SCORES = LOCK, SCORES
    official.ROOT, official.OUTPUTS = ROOT, OUTPUTS
    official.UTILITY, official.UTILITY_RESULTS = UTILITY, ROOT / "general"
    official.experiment = SimpleNamespace(LOCK=experiment.LOCK, ART=experiment.ARTIFACTS)


def frozen_run(needs_student=True):
    register()
    previous = original.freeze()
    code_file = MODELS / CODE / "source.json"
    local = read_json(code_file)
    if (local["repo"], local["revision"]) != (REPO, REVISION):
        raise ValueError("registered teacher is unavailable")
    spec = previous | {"revision_registration_sha256": sha(REGISTRATION), "candidate": STUDENT,
                       "teacher_manifests_sha256": previous["teacher_manifests_sha256"] | {CODE: sha(code_file)}}
    if needs_student:
        actual = experiment.ARTIFACTS / STUDENT / "fusion.json"
        verify(REGISTRATION, read_json(actual)["revision_registration_sha256"])
        spec["candidate_manifest_sha256"] = sha(actual)
        seal(LOCK, spec)
    return spec


def run(role, device):
    spec = frozen_run(needs_student=role == STUDENT)
    bind()
    if role == CODE:
        # A standalone baseline can start while the paired student is exporting.
        ROOT.mkdir(parents=True, exist_ok=True)
        official.LOCK = ROOT / "teacher_protocol.json"
        seal(official.LOCK, spec["common_settings"] | {"teacher_manifest": spec["teacher_manifests_sha256"][CODE]})
    official.bind_formal(spec)
    official.formal.generate_model(spec, role, device)


def report():
    spec = frozen_run()
    bind()
    official.bind_formal(spec)
    labels = {r["id"]: r["answer"] for r in load_rows("gsm8k")}
    names = (CODE, MATH, STUDENT)
    data, evidence = [], {}
    for name in names:
        folder = OUTPUTS / name
        rows, receipt = official.formal.validate_rows(folder, spec, name, spec["expected_ids"], spec["common_settings"])
        lookup = {(r["task"], r["id"]): r for r in rows}
        data.append(summaries({t: [lookup[t, i] for i in ids] for t, ids in spec["expected_ids"].items()}, labels))
        evidence[name] = {"rows_sha256": receipt["sha256"], "verification": receipt["verification"]}
    samples = {m: np.asarray([r[m] for r in data], dtype=float)
               for m in ("gsm8k", "humaneval", "gsm8k_completed_numeric")}
    point, draws = bootstrap({m: samples[m] for m in ("gsm8k", "humaneval")}, spec["bootstrap_reps"],
                             spec["bootstrap_seed"])
    result = {"lock_sha256": sha(LOCK), "results": evidence,
              "counts": {m: dict(zip(names, map(int, a.sum(axis=1)), strict=True)) for m, a in samples.items()},
              "score_percent": {m: dict(zip(names, v.tolist(), strict=True)) for m, v in point.items()},
              "student_vs_best_teacher": {m: paired(v[2] - v[:2].max(), draws[m][2] - draws[m][:2].max(axis=0))
                                          for m, v in point.items()}}
    write_json(SCORES, result)
    print(result, flush=True)


def general(device):
    from scripts import score_olmo_channel_swap_choices as choice

    spec = frozen_run()
    bind()
    choice.MODEL = experiment.ARTIFACTS / STUDENT
    choice.MANIFEST = spec["candidate_manifest_sha256"]
    choice.ALIAS = STUDENT
    official.choice_tool = lambda _: choice
    official.general(spec, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "export", "run", "report", "general"))
    parser.add_argument("--role", choices=(CODE, STUDENT))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    registration = register()
    if args.stage == "register":
        print(sha(REGISTRATION), flush=True)
    elif args.stage == "export":
        export(registration)
    elif args.stage == "run":
        if args.role is None:
            parser.error("--role is required for run")
        run(args.role, args.device)
    elif args.stage == "report":
        report()
    else:
        general(args.device)
