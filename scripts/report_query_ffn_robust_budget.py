"""Audit the physical FFN-only edits and the paired development decision."""

import argparse
import json
import math
from pathlib import Path

import torch
from report_query_body_fisher import TASK_DATA
from report_query_frontier import relative, save
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def audit(anchor, student, plan):
    config = json.loads((student / "config.json").read_text())
    original = json.loads((anchor / "config.json").read_text())
    widths = config["intermediate_sizes"]
    hidden, full = original["hidden_size"], original["intermediate_size"]
    if len(widths) != original["num_hidden_layers"] or not all(0 < w <= full for w in widths):
        raise ValueError("Invalid FFN widths")
    removed = [full - w for w in widths]
    if (sum(removed) != plan["channels_to_remove"]
        or sum(cut % plan["regular_group"] == plan["single_layer_remainder"] for cut in removed) != 1):
        raise ValueError("The physical width plan does not meet the declared budget")
    if [config[name] for name in ("compact_query", "compact_key")] != [
        original[name] for name in ("compact_query", "compact_key")
    ]:
        raise ValueError("A Q/K support differs from the source checkpoint")
    with safe_open(student / "model.safetensors", framework="pt", device="cpu") as small, safe_open(
        anchor / "model.safetensors", framework="pt", device="cpu"
    ) as base:
        keys = small.keys()
        parameters = sum(math.prod(small.get_slice(name).get_shape()) for name in keys)
        if parameters != plan["target_parameters"]:
            raise ValueError("Checkpoint has the wrong number of physical parameters")
        checked = 0
        for i, width in enumerate(widths):
            for role in ("q", "k"):
                for term in ("_proj", "_norm"):
                    key = f"model.layers.{i}.self_attn.{role}{term}.weight"
                    if not torch.equal(small.get_tensor(key), base.get_tensor(key)):
                        raise ValueError(f"Changed a frozen Q/K tensor: {key}")
                    checked += 1
            for term, shape in (("gate", [width, hidden]), ("up", [width, hidden]), ("down", [hidden, width])):
                key = f"model.layers.{i}.mlp.{term}_proj.weight"
                if small.get_slice(key).get_shape() != shape:
                    raise ValueError(f"Invalid sliced FFN shape: {key}")
    return {"parameters": parameters, "identical_qk_tensors": checked, "channels_removed_by_layer": removed}


def checked(run, alias, task, standard, truth):
    meta, raw = read_run(run / alias)
    if any(meta[key] != standard[key] for key in ("protocol", "data", "tokenizer_sha256")):
        raise ValueError(f"Inconsistent protocol in {run}/{alias}")
    loader = {name: sha256(f"src/drydistill/{name}.py") for name in ("width_search", "query_compact")}
    if meta.get("structure_loader") != loader:
        raise ValueError(f"Inconsistent structured checkpoint loader in {run}/{alias}")
    rows = raw[task]
    if [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in truth]:
        raise ValueError(f"Unpaired documents in {run}/{alias}")
    path = Path(meta["checkpoint"])
    mapping = json.loads((path / "mapping.json").read_text())
    if any(meta["source_hashes"][key] != sha256(path / key) for key in ("config.json", "mapping.json")):
        raise ValueError(f"Changed checkpoint in {run}/{alias}")
    if mapping["parameters"] != meta["parameters"]:
        raise ValueError(f"Wrong loaded parameter count in {run}/{alias}")
    return rows, path, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, default=Path("results/query_ffn_robust_budget"))
    parser.add_argument("--anchor-scores", type=Path, default=Path("results/query_calibration_tail57"))
    parser.add_argument("--skip-anchor-scores", action="store_true")
    parser.add_argument("--peer-scores", type=Path)
    parser.add_argument("--artifact", type=Path, default=Path("/tmp/dry_disutil_20261218/query_ffn_robust_budget"))
    parser.add_argument("--output", type=Path, default=Path("reports/query_compact/ffn_robust_budget"))
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/ffn_robust_budget/plan.json"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    candidate = args.artifact / "ffnrobust512"
    anchor = Path(plan["anchor"])
    evidence = audit(anchor, candidate, plan)
    source = json.loads((args.artifact / "calibration.json").read_text())
    if source["plan_sha256"] != sha256(args.plan):
        raise ValueError("The construction plan changed")
    anchor_mapping = json.loads((anchor / "mapping.json").read_text())
    if "anchor_mapping_sha256" in plan:
        if sha256(anchor / "mapping.json") != plan["anchor_mapping_sha256"]:
            raise ValueError("The anchor has changed")
    elif (anchor_mapping["score_sha256"], anchor_mapping["calibration"]["split_plan_sha256"]) != (
        plan["anchor_score_sha256"], sha256(args.plan)
    ):
        raise ValueError("The pooled-budget anchor does not match its frozen scoring cache")
    phase = sha256("src/drydistill/olmo_rope.py")
    development, comparisons = [], []
    for task, data in TASK_DATA.items():
        location = args.scored / task
        baseline, observations = read_run(location / "teacher")
        if baseline["data"][task]["sha256"] != sha256(data) or baseline["protocol"]["olmo_layer_rope"] != phase:
            raise ValueError("Changed frozen development protocol")
        truth = observations[task]
        scores = {}
        comparisons_by_method = {"tailrankfisher512": (location, "tailrankfisher512")}
        if not args.skip_anchor_scores:
            comparisons_by_method["anchor57"] = (args.anchor_scores / task, "tailrankfisher512")
        if args.peer_scores:
            comparisons_by_method["ffnrobust57"] = (args.peer_scores / task, "ffnrobust512")
        scored = {**comparisons_by_method, "ffnrobust512": (location, "ffnrobust512")}
        for name, (output, alias) in scored.items():
            rows, path, mapping = checked(output, alias, task, baseline, truth)
            if name == "anchor57" and path.resolve() != anchor.resolve():
                raise ValueError("Unexpected 5.7% checkpoint in scoring")
            if name == "ffnrobust512" and (path.resolve() != candidate.resolve() or mapping["calibration"] != source):
                raise ValueError("Unexpected candidate provenance")
            expected = plan["anchor_parameters"] if name == "anchor57" else plan["target_parameters"]
            if mapping["parameters"] != expected:
                raise ValueError("Unexpected physical budget")
            scores[name] = rows
            ppl, change, low, high = relative(rows, truth)
            development.append({
                "task": task, "method": name, "parameters": expected, "ppl": ppl,
                "teacher_ppl": ppl / (1 + change / 100), "ppl_change_percent": change,
                "ci_low_percent": low, "ci_high_percent": high,
            })
        for name in comparisons_by_method:
            _, change, low, high = relative(scores["ffnrobust512"], scores[name])
            comparisons.append({
                "task": task, "method": "ffnrobust512", "reference": name, "ppl_change_percent": change,
                "ci_low_percent": low, "ci_high_percent": high,
            })
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "development.csv", development)
    save(args.output / "paired.csv", comparisons)
    upper = {r["task"]: r["ci_high_percent"] for r in development if r["method"] == "ffnrobust512"}
    dump(args.output / "development_freeze.json", {
        "physical_audit": evidence, "candidate_mapping_sha256": sha256(candidate / "mapping.json"),
        "candidate_model_sha256": json.loads((candidate / "mapping.json").read_text())["model_sha256"],
        "candidate_config_sha256": sha256(candidate / "config.json"), "development_sha256": sha256(args.output / "development.csv"),
        "candidate_upper_percent": upper, "development_gate_percent": 2,
        "passes_development": all(value <= 2 for value in upper.values()),
        "independent_holdout_observed": False, "paired_sha256": sha256(args.output / "paired.csv"),
    })


if __name__ == "__main__":
    main()
