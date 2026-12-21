"""Aggregate the frozen Q/K experiment and replay fit prompts for causal diagnostics."""

import argparse

from scripts import math_attention_phase_map as decode
from scripts import math_qk_verified_transfer as experiment
from scripts.ifeval_run import REPORTS, sha, verify, write_json

ROOT = experiment.ROOT / "fit_replay"
RECEIPT = REPORTS / "math_qk_verified_fit_replay.json"


def aggregate(cfg):
    # Reuse the original aggregation without letting it replace the verified experiment's
    # lock loader while that loader is still resolving the predecessor it hashes.
    locked = experiment.lock_protocol(cfg)
    experiment.lock_protocol = lambda _: locked
    experiment.report(cfg)


def replay(cfg, name, device):
    lock = experiment.lock_protocol(cfg)
    selected = experiment.select(cfg)
    keys = {e["row"]["id"] for e in selected["fit"]}
    only_fit = [e for e in lock["pool"] if e["row"]["id"] in keys]
    if (
        len(only_fit) != len(keys)
        or not selected["feasible"]
        or name not in (cfg["candidate"], cfg["control"])
    ):
        raise ValueError("the probe must use exactly the selected prompt set and frozen edited weights")
    decode.ROOT, decode.ART, decode.LOCK = ROOT, experiment.ART, experiment.LOCK
    decode.lock_protocol = lambda _: {**lock, "evaluation": {"fit": only_fit}}
    print("diagnostic_only", sha(experiment.ROUTES), name, flush=True)
    decode.evaluate(cfg, name, device)


def summarize(cfg):
    lock = experiment.lock_protocol(cfg)
    selected = experiment.select(cfg)
    keys = {e["row"]["id"] for e in selected["fit"]}
    scopes = {e["row"]["id"]: e["row"] for e in lock["pool"] if e["row"]["id"] in keys}
    all_outputs, signatures = {}, {}
    for name in (*cfg["sources"], cfg["candidate"], cfg["control"]):
        if name in cfg["sources"]:
            path = experiment.ROOT / f"pool_{name}.json"
            verify(path, selected["source_trajectories_sha256"][name])
        else:
            path = ROOT / f"{name}_fit.json"
        result = experiment.read_json(path)
        if name not in cfg["sources"]:
            verify(experiment.LOCK, result["protocol_sha256"])
            verify(experiment.ART / name / "fusion.json", result["model_manifest_sha256"])
            if not all(result["verification"]["top1"]) or {r["id"] for r in result["rows"]} != keys:
                raise ValueError("incomplete replay")
        records = {}
        for row in result["rows"]:
            key = row["id"]
            if key in keys:
                records[key] = {
                    "correct": row["correct"],
                    "finish": row["finish"],
                    "tokens": row["tokens"],
                    "def_before_cut": experiment.raw_launch(scopes[key], row["text"])
                    if row["task"] == "mbpp_diag"
                    else None,
                }
        signatures[name] = sha(path)
        all_outputs[name] = records
    summary = {}
    for name, outputs in all_outputs.items():
        summary[name] = {
            task: {
                "n": sum(scopes[k]["task"] == task for k in outputs),
                "correct": sum(bool(r["correct"]) and scopes[k]["task"] == task for k, r in outputs.items()),
                "noncap_correct": sum(
                    bool(r["correct"]) and r["finish"] != "length" and scopes[k]["task"] == task
                    for k, r in outputs.items()
                ),
            }
            for task in ("mbpp_diag", "humaneval", "gsm_diag")
        }
    write_json(
        RECEIPT,
        {
            "diagnostic_only": True,
            "base_lock_sha256": sha(experiment.LOCK),
            "selection_sha256": sha(experiment.ROUTES),
            "receipts": signatures,
            "summary": summary,
            "rows": all_outputs,
        },
    )
    print(summary, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("aggregate", "replay", "summarize"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = experiment.read_json(experiment.PLAN)
    if args.action == "aggregate":
        aggregate(cfg)
    elif args.action == "replay":
        replay(cfg, args.name, args.device)
    else:
        summarize(cfg)


if __name__ == "__main__":
    main()
