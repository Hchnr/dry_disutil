"""Export and score equal-width controls for the OLMo 2 weight-only FFN result."""

import argparse
import json
import shutil
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import torch
from olmo2_ffn_gaussian_fold import apply_layer
from olmo2_plane_validation import score
from query_layered_frontier import write_student
from report_query_frontier import audit_checkpoint, relative, save

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.query_compact import read_weights
from drydistill.single_probe import dump


def raw_norm_removed(state, layer, count):
    prefix = f"model.layers.{layer}.mlp."
    g, u, d = (state[prefix + name + "_proj.weight"] for name in ("gate", "up", "down"))
    score = g.square().sum(1) + u.square().sum(1) + d.square().sum(0)
    return score.argsort(stable=True)[:count].tolist()


def setup(path):
    plan = json.loads(path.read_text())
    reference = Path(plan["reference_study"])
    if sha256(reference) != plan["reference_study_sha256"]:
        raise ValueError("Changed original frozen method")
    study = json.loads(reference.read_text())
    base, folded = (Path(study[key]) for key in ("base", "candidate"))
    if sha256(folded / "mapping.json") != plan["reference_fold_mapping_sha256"]:
        raise ValueError("Changed frozen FFN channel selection")
    for file, digest in study["sources"].items():
        if sha256(file) != digest:
            raise ValueError(f"Changed original input or scorer: {file}")
    return plan, study, base, folded


@torch.inference_mode()
def export(path):
    plan, study, base, folded = setup(path)
    original = json.loads((base / "mapping.json").read_text())
    with (base / "model.safetensors").open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != original["model_sha256"]:
            raise ValueError("Changed physical starting checkpoint")
    source = read_weights(base)
    config = json.loads((base / "config.json").read_text())
    config["intermediate_size"] = study["width"]
    layers = json.loads((folded / "mapping.json").read_text())["layers"]
    named = {
        "ffn_moment_nofold": [row["removed"] for row in layers],
        "ffn_raw_norm_nofold": [raw_norm_removed(source, i, study["removed_per_layer"])
                               for i in range(config["num_hidden_layers"])],
    }
    if set(named) != set(plan["controls"]):
        raise ValueError("Unexpected physical controls")
    for name, removed in named.items():
        target = base.parent / name
        if target.exists():
            raise ValueError(f"Use a fresh export directory: {target}")
        if len(removed) != config["num_hidden_layers"]:
            raise ValueError("Missing per-layer channel sets")
        state = dict(source)
        for i, ids in enumerate(removed):
            if len(set(ids)) != study["removed_per_layer"]:
                raise ValueError(f"Unexpected number of channels at layer {i + 1}")
            apply_layer(state, i, {"removed": ids, "folds": []})
        parameters = sum(weight.numel() for weight in state.values())
        if parameters != study["parameters"]:
            raise ValueError("The controls must use the same physical parameter budget")
        digest = write_student(state, config, base, target)
        dump(target / "mapping.json", {"mode": name, "parameters": parameters,
             "original_parameters": study["teacher_parameters"], "plan_sha256": sha256(path),
             "model_sha256": digest, "base_model_sha256": original["model_sha256"],
             "reference_fold_mapping_sha256": plan["reference_fold_mapping_sha256"],
             "calibration_tokens": 0, "forward_passes": 0, "backward_steps": 0,
             "removed": removed})
        print(f"{name}: {parameters} parameters, SHA-256 {digest}", flush=True)
    save(path.parent / "mask_overlap.csv", [
        {"layer": i + 1, "overlap": len(set(a) & set(b)), "removed_per_model": len(a)}
        for i, (a, b) in enumerate(zip(*named.values(), strict=True))
    ])


def development(path, device):
    plan, study, base, folded = setup(path)
    results, archive = (Path(plan[key]) for key in ("results", "reference_archive"))
    teacher = Path(study["teacher"])
    controls = [base.parent / name for name in plan["controls"]]
    verification = {str(p): sha256(p) for p in (path, Path(__file__).resolve())}
    for ckpt in controls:
        manifest = json.loads((ckpt / "mapping.json").read_text())
        if (manifest["plan_sha256"] != sha256(path) or manifest["parameters"] != study["parameters"]
            or audit_checkpoint(ckpt, manifest) != study["width"]
            or sha256(ckpt / "config.json") != sha256(folded / "config.json")):
            raise ValueError(f"Unmatched physical exporter: {ckpt}")
        with (ckpt / "model.safetensors").open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != manifest["model_sha256"]:
                raise ValueError(f"Changed control weights: {ckpt}")
        verification[str(ckpt / "model.safetensors")] = manifest["model_sha256"]
        verification[str(ckpt / "mapping.json")] = sha256(ckpt / "mapping.json")
    for task, spec in study["development"].items():
        corpus = Path(spec["data"]) / f"{task}.jsonl"
        if sha256(corpus) != spec["sha256"]:
            raise ValueError(f"Changed corpus: {corpus}")
        verification[str(corpus)] = spec["sha256"]
        for alias in ("teacher", base.name, folded.name):
            previous = archive / task / alias
            read_run(previous)
            target = results / task / alias
            target.mkdir(parents=True, exist_ok=True)
            for filename in ("collected.json", f"{task}.jsonl"):
                source = previous / filename
                verification[str(source)] = sha256(source)
                shutil.copyfile(source, target / filename)
    receipt = path.parent / "predevelopment.json"
    if receipt.exists() and json.loads(receipt.read_text()) != verification:
        raise ValueError("Changed models, corpora, or archived scores")
    dump(receipt, verification)
    comparisons, documents = [], []
    models = (teacher, base, folded, *controls)
    aliases = ("teacher", *(p.name for p in models[1:]))
    for task, spec in study["development"].items():
        directory = results / task
        score(SimpleNamespace(teacher=teacher, device=device, students=[base, folded, *controls],
                              task=task, data=Path(spec["data"]), output=directory))
        observations = {}
        for alias in aliases:
            meta, rows = read_run(directory / alias)
            expected_count = {"teacher": study["teacher_parameters"], base.name: study["base_parameters"]}
            if meta["parameters"] != expected_count.get(alias, study["parameters"]):
                raise ValueError(f"Mismatched native parameter count: {alias}")
            observations[alias] = rows[task]
        for rows in zip(*(observations[name] for name in aliases), strict=True):
            if len({(row["id"], row["tokens"]) for row in rows}) != 1:
                raise ValueError(f"Unpaired document IDs or token counts: {task}")
            documents.append({"task": task, "id": rows[0]["id"], "tokens": rows[0]["tokens"],
                              **{f"{name}_nll": row["nll"] for name, row in zip(aliases, rows, strict=True)}})
        for model, reference in plan["paired"]:
            ppl, delta, low, high = relative(observations[model], observations[reference])
            comparisons.append({"task": task, "model": model, "reference": reference, "ppl": ppl,
                                "change_percent": delta, "lower": low, "upper": high})
    save(path.parent / "paired.csv", comparisons)
    save(path.parent / "per_document.csv", documents)
    for task in study["development"]:
        shutil.copyfile(results / task / "summary.csv", path.parent / f"{task}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("step", choices=("export", "score"))
    args = parser.parse_args()
    if args.step == "export":
        export(args.plan)
    else:
        development(args.plan, args.device)
