"""Verify one extended OLMo 2 checkpoint and report paired native development PPL."""

import argparse
import json
import math
from pathlib import Path

from report_query_frontier import relative, save
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def report(plan_path):
    plan = json.loads(plan_path.read_text())
    output = plan_path.parent
    runs = Path(plan["results"])
    candidate = Path(plan["candidate"])
    teacher = Path(plan["teacher"])
    conservative = Path(plan["conservative"])
    for file in ("preconstruction.sha256", "predevelopment.sha256"):
        for line in (runs / file).read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if sha256(name) != digest:
                raise ValueError(f"A frozen file changed: {name}")
    mapping = json.loads((candidate / "mapping.json").read_text())
    with safe_open(candidate / "model.safetensors", framework="pt", device="cpu") as weights:
        keys = weights.keys()
        physical = sum(math.prod(weights.get_slice(key).get_shape()) for key in keys)
    if physical != plan["expected_candidate_parameters"] or mapping["parameters"] != physical:
        raise ValueError("The independent tensor header has an unexpected parameter count")
    if mapping["plan_sha256"] != sha256(plan_path) or mapping["rms_rank"] != plan["rms_rank"]:
        raise ValueError("The candidate does not match the frozen plan")
    if any(mapping[key] != 0 for key in ("calibration_tokens", "forward_passes", "backward_steps")):
        raise ValueError("The candidate used unexpected calibration")
    rows, paired, uppers = [], [], {}
    checkpoints = {"teacher": teacher, "conservative": conservative, candidate.name: candidate}
    for task, data in plan["development"].items():
        folder = runs / task
        base_meta, base_docs = read_run(folder / "teacher")
        expected = (plan["native_scorer_sha256"], sha256(Path(data) / f"{task}.jsonl"))
        if (base_meta["protocol"]["loader"], base_meta["data"][task]["sha256"]) != expected:
            raise ValueError(f"Changed scorer or development input: {task}")
        original = base_docs[task]
        observations = {}
        for alias, path in checkpoints.items():
            metadata, records = read_run(folder / alias)
            if any(metadata[key] != base_meta[key] for key in ("protocol", "data", "tokenizer_sha256")):
                raise ValueError(f"Different native evaluation protocol: {task}/{alias}")
            native_manifest = "source.json" if alias == "teacher" else "mapping.json"
            if (Path(metadata["source"]).resolve() != path.resolve()
                or metadata["config"] != sha256(path / "config.json")
                or metadata["weights_manifest"] != sha256(path / native_manifest)):
                raise ValueError(f"Changed the native scorer checkpoint: {task}/{alias}")
            documents = records[task]
            if [(r["id"], r["tokens"]) for r in documents] != [(r["id"], r["tokens"]) for r in original]:
                raise ValueError(f"Document coverage does not match: {task}/{alias}")
            observations[alias] = documents
            ppl, delta, lower, upper = relative(documents, original)
            rows.append({"task": task, "model": alias, "parameters": metadata["parameters"], "ppl": ppl,
                         "ppl_change_percent": delta, "ci_low_percent": lower, "ci_high_percent": upper})
            if alias == candidate.name:
                if metadata["parameters"] != physical:
                    raise ValueError("Native loaded size differs from the tensor header")
                uppers[task] = upper
        _, delta, low, high = relative(observations[candidate.name], observations["conservative"])
        paired.append({"task": task, "model": candidate.name, "reference": "conservative",
                       "ppl_change_percent": delta, "ci_low_percent": low, "ci_high_percent": high})
    save(output / "development.csv", rows)
    save(output / "paired.csv", paired)
    limit = plan["development_gate_teacher_ppl_95_upper_percent_both_domains"]
    dump(output / "development_decision.json", {
        "model_sha256": mapping["model_sha256"], "parameters": physical, "plan_sha256": sha256(plan_path),
        "mapping_sha256": sha256(candidate / "mapping.json"), "upper_percent": uppers,
        "development_gate_percent": limit, "passes_development": all(x <= limit for x in uppers.values()),
        "holdout_used_in_development_decision": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("reports/query_compact/olmo2_gain_product/plan.json"))
    report(parser.parse_args().plan)
