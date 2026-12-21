"""Run three sealed terminal readouts on the previous disjoint 64+24 generation cohort."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as engine
from scripts import math_delta_path_protocol as previous
from scripts import math_directional_terminal as experiment
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events

LOCK = REPORTS / "math_directional_terminal_external_lock.json"
SCORES = REPORTS / "math_directional_terminal_external_scores.json"
ROOT = experiment.ROOT / "external64_24"
EXPECT = "08ded908ebf5e82d563f596efacef618861f77f4e69f39e3405facf4ed916a2d"
SEED, REPS = 20270111, 10000


def frozen(cfg):
    verify(previous.LOCK, EXPECT)
    orig, settings, tok = previous.plan()
    own = experiment.lock_protocol(cfg)
    small = read_json(experiment.SCORES)
    verify(experiment.LOCK, small["lock_sha256"])
    names = (experiment.BASE, cfg["candidate"], cfg["control"])
    existing = previous.data_path("holdout", "directional")
    old = previous.checked_run("holdout", "directional")
    marks = {name: sha(experiment.model_file(cfg, name)) for name in names}
    for split, value in small["evaluation"].items():
        for name in names:
            p = experiment.ROOT / f"{name}_{split}.json"
            verify(p, value["receipts"][name])
            verify(experiment.model_file(cfg, name), read_json(p)["checkpoint_sha256"])
        for name in names[1:]:
            d = value["paired"]["code_executed"][experiment.BASE]
            if d["gain_loss"] != [0, 0]:
                raise ValueError("the frozen small code set was not preserved")
    noncap = small["evaluation"]["independent"]["scores"]
    if noncap[cfg["candidate"]]["math_noncap"] <= noncap[cfg["control"]]["math_noncap"]:
        raise ValueError("no small matched phase evidence to justify this fixed external audit")
    hold = orig["cohort"]["holdout"]
    test_rows = [e["row"] for e in hold]
    if {x: sum(r["task"] == x for r in test_rows) for x in ("gsm_diag", "mbpp_diag")} != {
        "gsm_diag": 64,
        "mbpp_diag": 24,
    }:
        raise ValueError("the previous holdout was changed")
    if {r["id"] for r in old["rows"]} != {x["id"] for x in test_rows}:
        raise ValueError("archived directional IDs differ")
    preflight = {
        "engine_sha256": {
            str(p): sha(p)
            for p in (
                Path(__file__),
                Path(engine.__file__),
                Path(previous.__file__),
                Path(experiment.__file__),
                Path("src/drydistill/generation.py"),
                Path("src/drydistill/olmo_decode.py"),
                Path(settings["tokenizer"]),
            )
        },
        "external_88_from_sha256": EXPECT,
        "experiment_sha256": sha(experiment.LOCK),
        "small_scores_sha256": sha(experiment.SCORES),
        "original_qualification": small["eligible"],
        "models_sha256": marks,
        "archived_directional_sha256": sha(existing),
        "settings": settings,
        "seed": SEED,
        "bootstrap_reps": REPS,
        "same_card_all_three": "cuda:4",
        "purpose": "compare phase-specific one-row stop operations on disjoint calibration and existing fixed prompts, post hoc; no formal gate",
        "overlap_discovery": diagnostic.overlap_audit(
            [e["row"] for e in own["discovery"] + own["code_guards"]], test_rows
        ),
        "overlap_small": diagnostic.overlap_audit(
            [e["row"] for p in own["evaluation"].values() for e in p], test_rows
        ),
    }
    if LOCK.exists():
        if read_json(LOCK) != preflight:
            raise ValueError("the post-hoc terminal cohort or checkpoint enrollment changed")
    else:
        write_json(LOCK, preflight)
    return preflight, hold, tok, old


@torch.inference_mode()
def run(cfg, name, device):
    proto, hold, tok, _ = frozen(cfg)
    ref = experiment.model_file(cfg, name)
    verify(ref, proto["models_sha256"][name])
    if device != proto["same_card_all_three"]:
        raise ValueError("all three models are assigned to the same locked device")
    path = ROOT / f"{name}.json"
    if path.exists():
        raise FileExistsError(path)
    manifest = read_json(ref)
    for shard, digest in manifest["shards"].items():
        verify(ref.parent / shard, digest)
    model = load_model(ref.parent, device)
    if sum(p.numel() for p in model.parameters()) != experiment.PARAMETERS:
        raise ValueError("model parameters differ from the original budget")
    rows, sentinel = engine.generate(model, hold, tok, proto["settings"])
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(
        path,
        {
            "external_lock_sha256": sha(LOCK),
            "checkpoint_sha256": sha(ref),
            "shards_sha256": manifest["shards"],
            "sentinels": sentinel,
            "rows": rows,
        },
    )
    print(name, len(rows), sha(path), sentinel, flush=True)


def report(cfg):
    proto, hold, _, archived = frozen(cfg)
    order = (experiment.BASE, cfg["candidate"], cfg["control"])
    expected = {case["row"]["id"]: case["row"] for case in hold}
    math = [i for i, r in expected.items() if r["task"] == "gsm_diag"]
    code = [i for i, r in expected.items() if r["task"] == "mbpp_diag"]
    rows, materials = {}, {}
    for name in order:
        path = ROOT / f"{name}.json"
        archive = read_json(path)
        verify(LOCK, archive["external_lock_sha256"])
        verify(experiment.model_file(cfg, name), archive["checkpoint_sha256"])
        records = {r["id"]: r for r in archive["rows"]}
        if records.keys() != expected.keys() or len(archive["rows"]) != len(expected):
            raise ValueError("the external 64+24 identifiers changed")
        rows[name] = records
        materials[name] = {
            "sha256": sha(path),
            "manifest_sha256": archive["checkpoint_sha256"],
            "sentinels": archive["sentinels"],
        }
    old = {r["id"]: r for r in archived["rows"]}
    base = rows[order[0]]
    baseline_match = sum(
        (r["generated"], r["finish"], r["correct"])
        == (old[i]["generated"], old[i]["finish"], old[i]["correct"])
        for i, r in base.items()
    )
    outcomes, changes, paired = {}, {}, {}
    for name, arm in rows.items():
        outcomes[name] = {
            "math_numeric": sum(arm[i]["correct"] for i in math),
            "math_noncap": sum(arm[i]["correct"] and arm[i]["finish"] != "length" for i in math),
            "math_explicit_correct": sum(
                any(e["category"] == "explicit_final" for e in events(arm[i]["text"], expected[i]["answer"]))
                for i in math
            ),
            "math_cap": sum(arm[i]["finish"] == "length" for i in math),
            "code_executed": sum(arm[i]["correct"] for i in code),
        }
        records = []
        for i, b in arm.items():
            a = base[i]
            if (a["generated"], a["finish"]) == (b["generated"], b["finish"]):
                continue
            records.append(
                {
                    "id": i,
                    "task": b["task"],
                    "old_finish": a["finish"],
                    "new_finish": b["finish"],
                    "old_tokens": a["total_new"],
                    "new_tokens": b["total_new"],
                    "strict_prefix": len(b["generated"]) < len(a["generated"])
                    and b["generated"] == a["generated"][: b["total_new"]],
                    "old_correct": a["correct"],
                    "new_correct": b["correct"],
                    "new_evidence_categories": sorted(
                        {v["category"] for v in events(b["text"], expected[i]["answer"])}
                    )
                    if b["task"] == "gsm_diag"
                    else None,
                }
            )
        changes[name] = records
    rng = np.random.default_rng(SEED)
    for metric, ids, f in (
        ("raw_math", math, lambda r: r["correct"]),
        ("completed_math", math, lambda r: r["correct"] and r["finish"] != "length"),
        ("executed", code, lambda r: r["correct"]),
    ):
        inds = rng.integers(len(ids), size=(REPS, len(ids)))
        candidate = np.array([f(rows[order[1]][i]) for i in ids], dtype=np.int8)
        out = {}
        for name in (order[0], order[2]):
            ref = np.array([f(rows[name][i]) for i in ids], dtype=np.int8)
            change = candidate - ref
            out[name] = {
                "gain_loss": [int((change > 0).sum()), int((change < 0).sum())],
                "delta_pp": float(100 * change.mean()),
                "paired_95_pp": (100 * np.quantile(change[inds].mean(axis=1), [0.025, 0.975])).tolist(),
            }
        paired[metric] = out
    write_json(
        SCORES,
        {
            "lock_sha256": sha(LOCK),
            "original_small_qualification": proto["original_qualification"],
            "not_a_formal_gate": True,
            "archived_directional_full_match_count": baseline_match,
            "raw_receipts": materials,
            "outcomes": outcomes,
            "changes": changes,
            "paired": paired,
        },
    )
    print("prior_anchor_matches", baseline_match, "outcomes", outcomes, "paired", paired, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = read_json(experiment.PLAN)
    if args.action == "freeze":
        frozen(cfg)
        print("terminal 88 registered", sha(LOCK), flush=True)
    elif args.action == "run":
        run(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
