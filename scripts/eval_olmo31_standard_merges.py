"""Frozen whole-model Task Arithmetic and TIES controls for OLMo 3.1."""

import argparse
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from query_layered_frontier import write_student
from safetensors import safe_open

from drydistill.fusion_baselines import CHUNK, merge_tensor, trim_plan
from drydistill.fusion_export import Weights
from scripts import eval_olmo31_fixed_late_merge as evaluation
from scripts.ifeval_run import sha, write_json

REPORT = evaluation.REPORT.with_name("standard_merges")
ART = evaluation.ART.with_name("standard_merges")
RAW = evaluation.RAW.with_name("standard_merges")
DESIGN = REPORT / "design.json"
FORMAL = REPORT / "formal_protocol.json"
ROLES = ("task", "ties")


def freeze_design():
    if DESIGN.is_file():
        plan = evaluation.prior.read(DESIGN)
        evaluation.sources(plan["metadata_sha256"])
        return plan
    paths = {name: Path(f"data/models/olmo-{name}") for name in ("base", "code31", "math31")}
    files = [Path(__file__), Path(evaluation.__file__), Path("src/drydistill/fusion_baselines.py"),
             Path("src/drydistill/fusion_export.py")]
    reports = {}
    for name, model in paths.items():
        files.extend(model / file for file in ("config.json", "tokenizer.json", "source.json", "model.safetensors.index.json"))
        info = evaluation.prior.read(model / "source.json")
        reports[name] = {"path": str(model), "repository": info["repo"], "revision": info["revision"], "shards": {
            row["path"]: row["lfs"]["oid"] for row in info["entries"] if row["path"].endswith(".safetensors")}}
    plan = {"metadata_sha256": {str(p): sha(p) for p in files}, "checkpoint_provenance": reports,
            "parameters": evaluation.PARAMETERS, "task_arithmetic_scale": 1.0,
            "ties_keep_fraction": 0.20, "ties_scale": 1.0,
            "construction_text_tokens": 0, "training_forwards": 0, "backwards": 0,
            "rule": "Use the same public base and two complete expert checkpoints. Task Arithmetic uses the unscaled sum "
                    "of both complete task deltas. TIES independently keeps 20% of the coordinates of each flattened delta "
                    "including canonical tie handling, elects the sum sign and averages its agreeing nonzero values. "
                    "Both write native BF16 once. Fixed scales are repository baseline conventions. No task-based sweep.",
            "references": {"task_arithmetic": "https://arxiv.org/abs/2212.04089", "ties": "https://arxiv.org/abs/2306.01708",
                           "official_ties": "https://github.com/prateeky2806/ties-merging",
                           "source_code": "https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Code",
                           "source_math": "https://huggingface.co/allenai/Olmo-3.1-7B-RL-Zero-Math"}}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(DESIGN, plan)
    return plan


def differences(base, expert, keys, device):
    for key in keys:
        w0 = base.tensor(key, "cpu").flatten()
        fine = expert.tensor(key, "cpu").flatten()
        for x, z in zip(fine.split(CHUNK), w0.split(CHUNK), strict=True):
            yield x.to(device, torch.float32) - z.to(device, torch.float32)


@torch.inference_mode()
def build(role, device):
    plan = freeze_design()
    for item in plan["checkpoint_provenance"].values():
        evaluation.sources({str(Path(item["path"]) / key): mark for key, mark in item["shards"].items()})
    started = monotonic()
    torch.cuda.set_device(device)
    base, code, math = (Weights(Path(plan["checkpoint_provenance"][name]["path"])) for name in ("base", "code31", "math31"))
    if base.keys != code.keys or base.keys != math.keys or len(base.keys) != 355:
        raise ValueError("Exact aligned original model tensor keys are required")
    if role == "ties":
        trim = tuple(trim_plan(lambda expert=expert: differences(base, expert, base.keys, device),
                               keep=plan["ties_keep_fraction"]) for expert in (code, math))
    else:
        trim = None
    state, changed = {}, 0
    total_squared_dose = 0.0
    for key in base.keys:
        b, c, m = (source.tensor(key, device) for source in (base, code, math))
        if any(w.dtype != torch.bfloat16 for w in (b, c, m)):
            raise ValueError("Expected original BF16 source tensors")
        merged = merge_tensor(role, key, c, m, b, trim)
        changed += int((merged != c).count_nonzero())
        total_squared_dose += float((merged.float() - c.float()).square().sum(dtype=torch.float64))
        state[key] = merged.cpu()
    count = sum(t.numel() for t in state.values())
    expected = int(count * plan["ties_keep_fraction"])
    if count != plan["parameters"] or (trim and any(t.selected != expected or t.ties for t in trim)):
        raise ValueError("Whole-model parameter inventory or TIES global counts changed")
    location = ART / role
    mark = write_student(state, code.cfg, code.path, location)
    with safe_open(location / "model.safetensors", framework="pt") as file:
        if set(file.keys()) != set(state) or any(not torch.equal(file.get_tensor(k), v) for k, v in state.items()):
            raise ValueError("Physical roundtrip failed for the native BF16 baseline")
    proof = {"design_sha256": sha(DESIGN), "path": str(location), "parameters": count, "weights_sha256": mark,
             "config_sha256": sha(location / "config.json"), "tokenizer_sha256": sha(location / "tokenizer.json"),
             "native_tensor_count": len(state), "changed_from_code_coordinates": changed,
             "squared_dose_from_code": total_squared_dose, "seconds": monotonic() - started,
             "ties_trim": [{"threshold": t.threshold, "selected": t.selected} for t in trim] if trim else None}
    write_json(REPORT / f"{role}.json", proof)
    print(role, mark, count, proof["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "freeze_formal", "run", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "build":
        build(args.role, torch.device(args.device))
    else:
        with patch.multiple(evaluation, REPORT=REPORT, ART=ART, RAW=RAW, DESIGN=DESIGN, FORMAL=FORMAL, ROLES=ROLES):
            if args.action == "run":
                evaluation.run(args.role, args.device)
            else:
                {"freeze_formal": evaluation.freeze_formal, "report": evaluation.report}[args.action]()
