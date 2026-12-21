"""Pair the bounded-axis OLMo 2 checkpoint with its fixed baseline under the native scorer."""

import argparse
import json
import math
from pathlib import Path

from report_query_frontier import relative, save
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def run(plan_path):
    plan = json.loads(plan_path.read_text())
    output, runs = plan_path.parent, Path(plan["results"])
    teacher, base, candidate = (Path(plan[key]) for key in ("teacher", "base", "candidate"))
    for manifest in ("preconstruction.sha256", "predevelopment.sha256"):
        for line in (runs / manifest).read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if sha256(name) != digest:
                raise ValueError(f"A frozen file changed: {name}")
    artifact = json.loads((candidate / "mapping.json").read_text())
    with safe_open(candidate / "model.safetensors", framework="pt", device="cpu") as weights:
        keys = weights.keys()
        physical = sum(math.prod(weights.get_slice(key).get_shape()) for key in keys)
    if (artifact["plan_sha256"] != sha256(plan_path) or artifact["parameters"] != physical
        or artifact["actual_certified_bound"] > artifact["analytic_direct_logit_cap"]
        or any(artifact[field] != 0 for field in ("calibration_tokens", "forward_passes", "backward_steps"))):
        raise ValueError("The physical candidate differs from its frozen design")
    candidates = {"teacher": teacher, base.name: base, candidate.name: candidate}
    development, paired, upper = [], [], {}
    for task, data in plan["development"].items():
        folder = runs / task
        standard, raw = read_run(folder / "teacher")
        if (standard["protocol"]["loader"] != plan["native_scorer_sha256"]
            or standard["data"][task]["sha256"] != sha256(Path(data) / f"{task}.jsonl")):
            raise ValueError(f"Changed native dev protocol or data for {task}")
        truth = raw[task]
        observations = {}
        for alias, path in candidates.items():
            meta, docs = read_run(folder / alias)
            if any(meta[name] != standard[name] for name in ("data", "protocol", "tokenizer_sha256")):
                raise ValueError(f"Changed evaluation setup for {task}/{alias}")
            manifest = "source.json" if alias == "teacher" else "mapping.json"
            if (Path(meta["source"]).resolve() != path.resolve() or meta["config"] != sha256(path / "config.json")
                or meta["weights_manifest"] != sha256(path / manifest)):
                raise ValueError(f"Changed physical weights metadata for {task}/{alias}")
            rows = docs[task]
            if [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in truth]:
                raise ValueError(f"Unpaired documents for {task}/{alias}")
            observations[alias] = rows
            ppl, delta, lo, hi = relative(rows, truth)
            development.append({"task": task, "model": alias, "ppl": ppl, "parameters": meta["parameters"],
                                "change_percent": delta, "lower": lo, "upper": hi})
            if alias == candidate.name:
                if meta["parameters"] != physical:
                    raise ValueError("Native loaded parameters differ from the tensor header")
                upper[task] = hi
        _, delta, lo, hi = relative(observations[candidate.name], observations[base.name])
        paired.append({"task": task, "model": candidate.name, "reference": base.name, "change_percent": delta,
                       "lower": lo, "upper": hi})
    save(output / "development.csv", development)
    save(output / "paired.csv", paired)
    limit = plan["development_gate_teacher_ppl_95_upper_percent_both_domains"]
    dump(output / "development_decision.json", {"upper_percent": upper, "gate_percent": limit,
         "passes_development": all(value <= limit for value in upper.values()),
         "holdout_used_in_development_decision": False, "parameters": physical,
         "model_sha256": artifact["model_sha256"], "mapping_sha256": sha256(candidate / "mapping.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo2_bounded_axes/plan.json"))
    run(parser.parse_args().plan)
