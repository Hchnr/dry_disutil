"""Verify the frozen OLMo 2 FFN export and run matched native development evaluation."""

import argparse
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

from olmo2_plane_validation import score
from report_query_frontier import audit_checkpoint, relative, save
from safetensors import safe_open

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def verify(plan_path, plan, base, candidate):
    for line in (Path(plan["results"]) / "preconstruction.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha256(name) != digest:
            raise ValueError(f"Frozen construction input changed: {name}")
    mapping = json.loads((candidate / "mapping.json").read_text())
    if (mapping["plan_sha256"] != sha256(plan_path)
        or mapping["parameters"] != plan["parameters"]
        or mapping["original_parameters"] != plan["teacher_parameters"]
        or sha256(candidate / "model.safetensors") != mapping["model_sha256"]):
        raise ValueError("Unexpected physical candidate")
    width = audit_checkpoint(candidate, mapping, (0, 0, 0))
    source_config = json.loads((base / "config.json").read_text())
    source_config["intermediate_size"] = plan["width"]
    if width != plan["width"] or source_config != json.loads((candidate / "config.json").read_text()):
        raise ValueError("Changed configuration beyond the requested FFN edit")
    with (
        safe_open(base / "model.safetensors", framework="pt", device="cpu") as old,
        safe_open(candidate / "model.safetensors", framework="pt", device="cpu") as new,
    ):
        if set(old.keys()) != set(new.keys()):
            raise ValueError("Changed names in the physical checkpoint")
        for key in old.keys():
            if ".mlp." not in key and not old.get_tensor(key).equal(new.get_tensor(key)):
                raise ValueError(f"Unexpected change outside the FFN: {key}")
    return mapping


def comparison(folder, task, aliases, report):
    observations, scores = {}, []
    standard, _ = read_run(folder / aliases[0])
    for alias in aliases:
        meta, docs = read_run(folder / alias)
        if any(meta[key] != standard[key] for key in ("protocol", "data", "tokenizer_sha256")):
            raise ValueError(f"Unmatched settings: {folder / alias}")
        rows = docs[task]
        observations[alias] = rows
        ppl, delta, low, high = relative(rows, observations[aliases[0]])
        scores.append({"task": task, "model": alias, "documents": len(rows),
                       "tokens": sum(doc["tokens"] for doc in rows), "parameters": meta["parameters"],
                       "ppl": ppl, "change_percent": delta, "lower": low, "upper": high})
    candidate = aliases[-1]
    _, delta, low, high = relative(observations[candidate], observations[aliases[1]])
    paired = {"task": task, "model": candidate, "reference": aliases[1], "change_percent": delta,
              "lower": low, "upper": high}
    for docs in zip(*(observations[name] for name in aliases), strict=True):
        if len({(doc["id"], doc["tokens"]) for doc in docs}) != 1:
            raise ValueError(f"Unmatched documents: {folder}")
        report.append({"task": task, "id": docs[0]["id"], "tokens": docs[0]["tokens"],
                       **{f"{name}_nll": doc["nll"] for name, doc in zip(aliases, docs, strict=True)}})
    return scores, paired


def development(path, device):
    plan = json.loads(path.read_text())
    teacher, base, candidate, results, old = (
        Path(plan[key]) for key in ("teacher", "base", "candidate", "results", "matched_results")
    )
    mapping = verify(path, plan, base, candidate)
    common = [path, Path(__file__), Path("scripts/olmo2_plane_validation.py"),
              Path("scripts/compression_nll.py"), Path("src/drydistill/eval_score.py"),
              Path("src/drydistill/eval_run.py"), Path("src/drydistill/eval_report.py")]
    inputs = [candidate / file for file in ("mapping.json", "config.json", "tokenizer.json")]
    matched = []
    for task, source in plan["development"].items():
        data = Path(source["data"])
        if sha256(data / f"{task}.jsonl") != source["sha256"]:
            raise ValueError("Changed development corpus")
        inputs += [data / f"{task}.jsonl", data / "manifest.json"]
        for alias in ("teacher", base.name):
            matched.extend(old / task / alias / name for name in ("collected.json", f"{task}.jsonl"))
            target = results / task / alias
            target.mkdir(parents=True, exist_ok=True)
            for previous in matched[-2:]:
                shutil.copyfile(previous, target / previous.name)
    manifest = {str(file): sha256(file) for file in common + inputs + matched}
    manifest[str(candidate / "model.safetensors")] = mapping["model_sha256"]
    seal = path.parent / "predevelopment.json"
    if seal.exists() and json.loads(seal.read_text()) != manifest:
        raise ValueError("Changed fixed predevelopment inputs")
    dump(seal, manifest)
    summary, paired, documents = [], [], []
    for task, source in plan["development"].items():
        args = SimpleNamespace(task=task, data=Path(source["data"]), teacher=teacher, device=device,
                               students=[base, candidate], output=results / task)
        score(args)
        scores, extra = comparison(args.output, task, ("teacher", base.name, candidate.name), documents)
        if (scores[0]["parameters"] != plan["teacher_parameters"] or scores[1]["parameters"] != plan["base_parameters"]
            or scores[2]["parameters"] != plan["parameters"]):
            raise ValueError("Native loader reports an unexpected parameter count")
        summary.extend(scores)
        paired.append(extra)
    for file, rows in (("development.csv", summary), ("paired.csv", paired), ("per_document.csv", documents)):
        save(path.parent / file, rows)
    outcome = {row["task"]: row["upper"] for row in summary if row["model"] == candidate.name}
    upper = 100 * (plan["paired_ratio_upper"] - 1)
    if len(outcome) != len(plan["development"]) or not all(math.isfinite(value) for value in outcome.values()):
        raise ValueError("Incomplete development outcomes")
    dump(path.parent / "development_decision.json", {"upper_percent": outcome, "gate_percent": upper,
         "passes_development": all(value <= upper for value in outcome.values()),
         "model_sha256": mapping["model_sha256"], "mapping_sha256": sha256(candidate / "mapping.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    development(args.plan, args.device)
