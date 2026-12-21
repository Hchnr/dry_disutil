"""Evaluate only the layer-dose-balanced reversed checkpoint on the frozen 128/96."""

import argparse
import fcntl
import gc
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_teacher_skew_independent as old
from scripts import olmo31_teacher_skew_layer_balanced_control as construct
from scripts import recover_olmo31_answer_boundary_preflight as native
from scripts.ifeval_run import sha, verify, write_json

ROLE = construct.ROLE
REPORT = construct.REPORT
WORK = old.merge.WORK / "sensitivity_evaluation"
LOCK, MATH_REG, CODE_REG, OUT = (REPORT / f for f in ("evaluation_protocol.json", "math_checkpoint_registry.json",
                                                    "code_checkpoint_registry.json", "scores.json"))
MATH_PLAN, CODE_PLAN = (d / "protocol.json" for d in (old.MATH_DIR, old.CODE_DIR))
OLD_MATH_REG, OLD_CODE_REG = (d / "checkpoints.json" for d in (old.MATH_DIR, old.CODE_DIR))
RAWS = {domain: WORK / domain / f"{ROLE}.json" for domain in ("math", "code")}
READ = old.READ


def frozen(path, data):
    if path.exists() and READ(path) != data:
        raise ValueError(f"Evaluation registration changed: {path}")
    if not path.exists():
        write_json(path, data)


def freeze():
    suite = old.checked()
    recover = old.REPORT / "fixed_masked_native_recovery.json"
    old_canary = READ(recover)
    verify(old.LOCK, old_canary["evaluation_protocol_sha256"])
    files = (Path(__file__), construct.LOCK, Path(construct.__file__), old.LOCK, MATH_PLAN, CODE_PLAN, OLD_MATH_REG,
             OLD_CODE_REG, recover, Path(native.__file__), Path(old.math.__file__), Path(old.code.__file__))
    lock = {"sources": {str(p): sha(p) for p in files}, "role": ROLE, "sizes": {"math": suite["math"], "code": suite["code"]},
            "native_preflight_canaries": old_canary["non_scoring_canaries"],
            "native_preflight_maximum_near_tie_gap": old_canary["maximum_near_tie_gap"],
            "bootstrap_seed": 2026121920, "paired_replicates": 10000,
            "scope": "Sensitivity only. Use sequences, scoring, task ordering and EOS/caps from the frozen five-arm "
                     "independent evaluation. Run exactly one new immutable physical reversed checkpoint after the locked "
                     "layer-dose gate. Read earlier scored outputs for pairing only after collecting the new receipts. "
                     "Original advancement, evaluations and models remain unaltered. If the first short math native "
                     "preflight has a near tie, repeat only the prelocked non-scoring canaries under the original "
                     "fixed role's bounded recovery. Do not alter scored decoding or use earlier outcomes for dosing."}
    frozen(LOCK, lock)
    return lock


def register():
    plan = freeze()
    physics = READ(construct.RECEIPT)
    verify(construct.LOCK, physics["protocol_sha256"])
    verify(construct.DOSES, physics["doses_sha256"])
    if physics["role"] != ROLE or not READ(construct.DOSES)["passed_layer_dose_gate"]:
        raise ValueError("Unqualified physical layer-matched checkpoint")
    math, code = READ(OLD_MATH_REG), READ(OLD_CODE_REG)
    if math["models"] != code["models"]:
        raise ValueError("Original registry roles disagree between cohorts")
    verify(MATH_PLAN, math["protocol_sha256"])
    verify(CODE_PLAN, code["protocol_sha256"])
    spec = old.math.specification(ROLE, construct.RECEIPT)
    if spec["tokenizer_sha256"] != math["models"]["fixed_masked"]["tokenizer_sha256"]:
        raise ValueError("The sensitivity control needs exactly the original fixed tokenizer")
    combined = math["models"] | {ROLE: spec}
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    for files, count in ((MATH_PLAN, plan["sizes"]["math"]), (CODE_PLAN, plan["sizes"]["code"])):
        cohort = READ(files)["cases"]
        if len(cohort) != count or any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in cohort):
            raise ValueError(f"Prompt token parity changed: {files}")
    m = math | {"models": combined, "sensitivity_protocol_sha256": sha(LOCK)}
    frozen(MATH_REG, m)
    c = code | {"models": combined, "blind_registry_sha256": sha(MATH_REG), "sensitivity_protocol_sha256": sha(LOCK)}
    frozen(CODE_REG, c)
    return m, c


class SensitivityMathDecoder(old.math.Decoder):
    def verify(self, example):
        result = super().verify(example)
        if all(result["top1"]):
            return result
        p = READ(LOCK)
        gaps = native.disagreement(self, example)
        limit = p["native_preflight_maximum_near_tie_gap"]
        if any(max(r["sdpa_gap"], r["flash_gap"]) > limit for r in gaps):
            raise ValueError(f"Sensitivity checkpoint failed native short parity beyond the prelocked band: {gaps}")
        probes = []
        for ids in p["native_preflight_canaries"]:
            diagnostic = super().verify(ids)
            probes.append(diagnostic)
            if all(diagnostic["top1"]):
                return diagnostic | {"original_probe": result, "near_ties": gaps, "non_scoring_probes": probes,
                                     "recovery_sha256": sha(LOCK)}
            if any(max(r["sdpa_gap"], r["flash_gap"]) > limit for r in native.disagreement(self, ids)):
                raise ValueError("Sensitivity checkpoint exceeded the near-tie band on a prelocked canary")
        raise ValueError("Every prelocked non-scoring canary disagreed for the sensitivity checkpoint")


def run(device, domain):
    _, c = register()
    with Path(f"/tmp/dry_disutil_20261218/cuda{device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(device)
        if torch.cuda.mem_get_info(device)[0] < 22 * 1024**3:
            raise ValueError("Under 22 GiB free on the assigned native-model GPU")
        if domain in ("both", "math"):
            with patch.multiple(old.math, LOCK=MATH_PLAN, MODELS=MATH_REG, WORK=RAWS["math"].parent,
                                Decoder=SensitivityMathDecoder):
                old.math.run(ROLE, f"cuda:{device}")
            gc.collect()
            torch.cuda.empty_cache()
        if domain in ("both", "code"):
            with patch.multiple(old.code, LOCK=CODE_PLAN, REGISTRY=CODE_REG, WORK=RAWS["code"].parent):
                old.code.run_one(READ(CODE_PLAN), c, ROLE, device)


def measure():
    m, c = register()
    p = READ(LOCK)
    previous = READ(old.OUT)
    verify(old.LOCK, previous["protocol_sha256"])
    rng = np.random.default_rng(p["bootstrap_seed"])
    refs = ("teacher_skew", "reverse_skew", "fixed_masked", "code31", "math31")
    trees, subsamples, domains, ids_changed, new_artifacts = {}, {}, {}, {}, {}
    for domain, protocol, registry, bound, ref_root in (
        ("math", MATH_PLAN, MATH_REG, m, old.MATH_RAW), ("code", CODE_PLAN, CODE_REG, c, old.CODE_RAW),
    ):
        ids = [q["id"] for q in READ(protocol)["cases"]]
        new_artifacts[domain] = sha(RAWS[domain])
        bag = {}
        for role in (ROLE, *refs):
            native_path = RAWS[domain] if role == ROLE else ref_root / f"{role}.json"
            if role != ROLE:
                verify(native_path, previous[f"native_{domain}_sha256"][role])
            data = READ(native_path)
            verify(protocol, data["protocol_sha256"])
            check_registry = registry if role == ROLE else (OLD_MATH_REG if domain == "math" else OLD_CODE_REG)
            verify(check_registry, data["model_registry_sha256" if domain == "math" else "registry_sha256"])
            if data["model"] != bound["models"][role] or data["role"] != role or Counter(r["id"] for r in data["rows"]) != Counter(ids):
                raise ValueError(f"Wrong checkpoint or paired IDs in {domain}/{role}")
            bag[role] = {r["id"]: r for r in data["rows"]}
        arrays = {r: np.array([bag[r][i]["strict"] if domain == "math" else bag[r][i]["verdict"] == "pass" for i in ids],
                              dtype=np.int8) for r in bag}
        draw = rng.integers(len(ids), size=(p["paired_replicates"], len(ids)))
        trees[domain] = {r: x.mean() for r, x in arrays.items()}
        subsamples[domain] = {r: x[draw].mean(1) for r, x in arrays.items()}
        outcomes = {}
        for r, a in arrays.items():
            extra = {"exact": sum(q["exact"] for q in bag[r].values())} if domain == "math" else {
                "executed_eos": sum(q["verdict"] == "pass" and q["finish"] == "eos" for q in bag[r].values())}
            outcomes[r] = {"passes": int(a.sum()), "eos": sum(q["finish"] == "eos" for q in bag[r].values()), **extra}
        domains[domain] = outcomes
        ids_changed[domain] = {}
        for r in refs:
            changed = arrays[ROLE] - arrays[r]
            ids_changed[domain][r] = {"improved": [i for i, d in zip(ids, changed, strict=True) if d > 0],
                                      "regressed": [i for i, d in zip(ids, changed, strict=True) if d < 0],
                                      "changed_first_token_count": sum(bag[ROLE][i]["tokens"][:1] != bag[r][i]["tokens"][:1] for i in ids)}
    comparisons = {}
    for domain in ("math", "code", "joint"):
        point, samples = (trees[domain], subsamples[domain]) if domain != "joint" else (
            {r: (trees["math"][r] + trees["code"][r]) / 2 for r in (ROLE, *refs)},
            {r: (subsamples["math"][r] + subsamples["code"][r]) / 2 for r in (ROLE, *refs)})
        comparisons[domain] = {r: {"balanced_minus_reference_pp": float(100 * (point[ROLE] - point[r])),
                                     "paired95_pp": (100 * np.quantile(samples[ROLE] - samples[r], (.025, .975))).tolist()}
                               for r in refs}
    payload = {"protocol_sha256": sha(LOCK), "physical_checkpoint_sha256": sha(construct.RECEIPT),
               "old_scores_sha256": sha(old.OUT), "new_native_outputs_sha256": new_artifacts,
               "outcomes": domains, "balanced_comparisons": comparisons, "paired_ids": ids_changed}
    frozen(OUT, payload)
    print("sensitivity outcomes", domains, comparisons, sha(OUT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "report"))
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--domain", choices=("math", "code", "both"), default="both")
    args = cli.parse_args()
    if args.action == "freeze":
        print(LOCK, sha(LOCK) if freeze() else "")
    elif args.action == "run":
        run(args.gpu, args.domain)
        if all(f.exists() for f in RAWS.values()):
            measure()
    else:
        measure()
