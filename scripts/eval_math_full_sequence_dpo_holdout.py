"""Apply frozen DPO/SFT artifacts to a separately preregistered external 64+24 cohort."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as counter
from scripts import math_delta_path_protocol as external
from scripts import math_full_sequence_dpo as experiment
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

LOCK = REPORTS / "math_full_sequence_dpo_external_lock.json"
SCORES = REPORTS / "math_full_sequence_dpo_external_scores.json"
ROOT = experiment.ROOT / "external64_24"
COHORT_SHA = "08ded908ebf5e82d563f596efacef618861f77f4e69f39e3405facf4ed916a2d"
SEED, DRAWS = 20270104, 10_000


def checkpoint(cfg, name):
    if name in cfg["sources"]:
        role = {"olmo-math31": "math31", "olmo-code": "code"}[name]
        return counter.receipt(role)
    if name not in (cfg["candidate"], cfg["control"]):
        raise ValueError("external check expects one of four already frozen checkpoint artifacts")
    return experiment.ART / name / "fusion.json"


def protocol(cfg):
    verify(external.LOCK, COHORT_SHA)
    lock, settings, tokenizer = external.plan()
    hold = lock["cohort"]["holdout"]
    own = experiment.lock_protocol(cfg)
    paths = (
        Path(__file__),
        Path(external.__file__),
        Path(counter.__file__),
        experiment.LOCK,
        Path("src/drydistill/generation.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path(settings["tokenizer"]),
    )
    if {k: sum(e["row"]["task"] == k for e in hold) for k in ("gsm_diag", "mbpp_diag")} != {
        "gsm_diag": 64,
        "mbpp_diag": 24,
    }:
        raise ValueError("external cohort counts changed")
    names = (*cfg["sources"], cfg["candidate"], cfg["control"])
    manifests = {n: sha(checkpoint(cfg, n)) for n in names}
    for name, digest in cfg["sources"].items():
        verify(checkpoint(cfg, name), digest)
    for name in (cfg["candidate"], cfg["control"]):
        r = read_json(checkpoint(cfg, name))
        verify(experiment.LOCK, r["lock_sha256"])
        prev = read_json(experiment.ROOT / f"{name}_development.json")
        verify(checkpoint(cfg, name), prev["model_manifest_sha256"])
    prior = [v["positive"]["row"] for v in own["pairs"]] + [v["row"] for v in own["guards"]]
    small = [v["row"] for group in own["evaluation"].values() for v in group]
    external_rows = [e["row"] for e in hold]
    enrollment = {
        "main_lock_sha256": sha(experiment.LOCK),
        "preexisting_external_lock_sha256": COHORT_SHA,
        "models_sha256": manifests,
        "sources_sha256": {str(x): sha(x) for x in paths},
        "distinct_from_fit": diagnostic.overlap_audit(prior, external_rows),
        "distinct_from_small_evaluation": diagnostic.overlap_audit(small, external_rows),
        "generation_settings": settings,
        "bootstrap_seed": SEED,
        "bootstrap_reps": DRAWS,
        "qualification": (
            "DPO strictly above both fixed teachers on numeric and nontruncated math, at least both on "
            "executed code; the paired 95 percent lower bound of numeric-math/execution macro above the "
            "per-resample max complete teacher must be positive. The old original development decision stands."
        ),
    }
    if LOCK.exists():
        if read_json(LOCK) != enrollment:
            raise ValueError("external DPO protocol changed after enrollment")
    else:
        write_json(LOCK, enrollment)
    return enrollment, hold, settings, tokenizer


@torch.inference_mode()
def run(cfg, name, device):
    enrollment, hold, settings, tok = protocol(cfg)
    ref = checkpoint(cfg, name)
    verify(ref, enrollment["models_sha256"][name])
    meta = read_json(ref)
    if name in cfg["sources"]:
        shards = {v["path"]: v["lfs"]["oid"] for v in meta["entries"] if v["path"].endswith(".safetensors")}
    else:
        shards = meta["shards"]
    if not shards:
        raise ValueError("physical checkpoint has no weight files")
    for fname, digest in shards.items():
        verify(ref.parent / fname, digest)
    model = load_model(ref.parent, device)
    if sum(t.numel() for t in model.parameters()) != 7_298_011_136:
        raise ValueError("physical parameter count changed")
    rows, sentinels = counter.generate(model, hold, tok, settings)
    if not all(sentinels["top1"]):
        raise ValueError("layered Flash decoding diverges at a fixed sentinel")
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{name}.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(
        path,
        {
            "external_protocol_sha256": sha(LOCK),
            "preexisting_external_lock_sha256": COHORT_SHA,
            "checkpoint_sha256": sha(ref),
            "shards_sha256": shards,
            "sentinels": sentinels,
            "parameters": sum(t.numel() for t in model.parameters()),
            "rows": rows,
        },
    )
    print(name, len(rows), sha(path), flush=True)


def report(cfg):
    enrollment, hold, _, _ = protocol(cfg)
    teachers = list(cfg["sources"])
    models = [*teachers, cfg["candidate"], cfg["control"]]
    expected = {e["row"]["id"]: e["row"]["task"] for e in hold}
    lookup, receipts = {}, {}
    for name in models:
        p = ROOT / f"{name}.json"
        a = read_json(p)
        verify(LOCK, a["external_protocol_sha256"])
        verify(checkpoint(cfg, name), a["checkpoint_sha256"])
        if (
            a["parameters"] != 7_298_011_136
            or a["checkpoint_sha256"] != enrollment["models_sha256"][name]
            or not all(a["sentinels"]["top1"])
        ):
            raise ValueError("checkpoint parameters or sentinel changed")
        lookup[name] = {r["id"]: r for r in a["rows"]}
        if len(a["rows"]) != 88 or {i: r["task"] for i, r in lookup[name].items()} != expected:
            raise ValueError("different task IDs in external run")
        receipts[name] = {
            "sha256": sha(p),
            "checkpoint_sha256": a["checkpoint_sha256"],
            "sentinels": a["sentinels"],
        }
    math = [i for i, t in expected.items() if t == "gsm_diag"]
    code = [i for i, t in expected.items() if t == "mbpp_diag"]
    rng = np.random.default_rng(SEED)
    im = rng.integers(0, len(math), size=(DRAWS, len(math)))
    ic = rng.integers(0, len(code), size=(DRAWS, len(code)))
    raw = np.array([[r[k]["correct"] for k in math] for r in lookup.values()], dtype=np.int8)
    done = np.array(
        [[r[k]["correct"] and r[k]["finish"] != "length" for k in math] for r in lookup.values()],
        dtype=np.int8,
    )
    exec_ = np.array([[r[k]["correct"] for k in code] for r in lookup.values()], dtype=np.int8)
    summary = {}
    for name, nums, choices in (("raw_math", raw, im), ("completed_math", done, im), ("executed", exec_, ic)):
        m = nums.mean(-1) * 100
        q = nums[:, choices].mean(-1) * 100
        summary[name] = {
            "n": nums.shape[1],
            "counts": dict(zip(models, nums.sum(1).tolist(), strict=True)),
            "dpo_vs_each": {
                n: {
                    "delta_pp": float(m[2] - m[i]),
                    "paired_95_pp": np.quantile(q[2] - q[i], [0.025, 0.975]).tolist(),
                    "gains": int((nums[2] > nums[i]).sum()),
                    "losses": int((nums[2] < nums[i]).sum()),
                }
                for i, n in enumerate(models)
                if i != 2
            },
        }
    mean = 50 * (raw.mean(-1) + exec_.mean(-1))
    boot = 50 * (raw[:, im].mean(-1) + exec_[:, ic].mean(-1))
    gap = float(mean[2] - mean[:2].max())
    ci = np.quantile(boot[2] - boot[:2].max(axis=0), [0.025, 0.975]).tolist()
    eligible = bool(
        raw[2].sum() > raw[:2].sum(1).max()
        and done[2].sum() > done[:2].sum(1).max()
        and exec_[2].sum() >= exec_[:2].sum(1).max()
        and ci[0] > 0
    )
    extra = summary["macro_equal_raw_math_execution"] = {
        "by_model_pp": dict(zip(models, mean.tolist(), strict=True)),
        "dpo_vs_best_teacher_pp": gap,
        "paired_95_pp": ci,
        "dpo_vs_sft_pp": float(mean[2] - mean[3]),
        "dpo_vs_sft_paired_95_pp": np.quantile(boot[2] - boot[3], [0.025, 0.975]).tolist(),
    }
    write_json(
        SCORES,
        {
            "seal_sha256": sha(LOCK),
            "prior_external_sha256": COHORT_SHA,
            "receipts": receipts,
            "qualifies_progressive_diagnostic": eligible,
            "summary": summary,
            "scored_rows": {
                n: [{k: v for k, v in row.items() if k not in ("text", "generated")} for row in rows.values()]
                for n, rows in lookup.items()
            },
        },
    )
    print(
        "qualifies",
        eligible,
        {k: m["counts"] for k, m in summary.items() if "counts" in m},
        extra,
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = read_json(experiment.PLAN)
    if args.action == "freeze":
        protocol(cfg)
        print("external frozen", sha(LOCK), flush=True)
    elif args.action == "run":
        run(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
