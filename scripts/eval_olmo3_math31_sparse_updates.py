"""Measure fixed-budget mappings of a Math3.1 weight update into the shared base."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
from pathlib import Path
import shutil

import numpy as np
from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch

from scripts import audit_olmo3_think_full_geometry as geometry
from scripts.audit_olmo3_weight_distribution import PROJECTION_TYPES
from scripts import eval_olmo3_think_complementarity as panel
from scripts.olmo3_think_row_transport import Checkpoint


REPORT = panel.REPORT / "math31_sparse_updates"
WORK = panel.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROLES = ("base_magnitude", "update_magnitude", "uniform")
RETENTION_DIVISOR = 5
TEACHER_MATH = panel.WORK / "math31_shared_math.json"


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        for file, digest in plan["pins"].items():
            panel.verify(Path(file), digest)
        return plan
    source_panel = panel.freeze()
    inventory = geometry.REPORT / "verified_shards.json"
    files = panel.read(inventory)["files"]
    models = {role: {"path": str(geometry.CHECKPOINTS[role]),
                     "shards": {Path(path).name: metadata["sha256"] for path, metadata in files.items()
                                if metadata["role"] == role}}
              for role in ("base", "math31")}
    if models["math31"]["shards"] != source_panel["models"]["math31"]["shards"]:
        raise ValueError("The mathematical endpoint differs from the frozen generation panel")
    pins = [Path(__file__), panel.LOCK, inventory, Path(panel.__file__),
            Path("scripts/olmo3_think_row_transport.py")]
    for model in models.values():
        root = Path(model["path"])
        pins.extend(root / name for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"))
    plan = {
        "pins": {str(path): panel.sha(path) for path in pins},
        "models": models,
        "parameters": source_panel["params"],
        "roles": ROLES,
        "retained": "Floor one fifth of stored nonzero BF16 updates separately in each of the 224 trunk "
                    "projection matrices. All normalization and vocabulary tensors use the full Math3.1 "
                    "teacher identically in every arm. The unchanged physical BF16 tensor shapes preserve "
                    "the endpoint parameter count. This experiment changes only stored update support.",
        "priority": {"base_magnitude": "Descending absolute base weight",
                     "update_magnitude": "Descending absolute stored change relative to base",
                     "uniform": "Fixed per-tensor random coordinate order among nonzero updates"},
        "ties": "For equal scored coordinates choose increasing physical flattened index.",
        "eval": "Previously used 16 exact mathematics tasks in the frozen complete-teacher protocol, "
                "same raw prompt, batch, native decoder, cap and parser; bootstrap paired by problem. "
                "No new task, closed-code score, calibration, gradient or generation enters construction.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    panel.write_json(LOCK, plan)
    return plan


def choose(scores, budget):
    threshold = torch.kthvalue(scores, scores.numel() - budget + 1).values
    selected = torch.nonzero(scores > threshold, as_tuple=True)[0]
    ties = torch.nonzero(scores == threshold, as_tuple=True)[0][:budget - selected.numel()]
    return torch.cat((selected, ties))


def mapped_tensors(name, base, teacher):
    base_flat, teacher_flat = base.flatten(), teacher.flatten()
    delta = teacher_flat.float() - base_flat.float()
    moved = torch.nonzero(delta != 0, as_tuple=True)[0]
    budget = moved.numel() // RETENTION_DIVISOR
    if budget == 0:
        raise ValueError(f"Empty update budget: {name}")
    rng = torch.Generator(device=base.device)
    rng.manual_seed(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))
    seed_order = torch.rand(moved.numel(), generator=rng, device=base.device)
    absolute = delta[moved].abs()
    priorities = (base_flat[moved].float().abs(), absolute, seed_order)
    output, retained_energy = {}, {}
    for role, score in zip(ROLES, priorities, strict=True):
        selected = moved[choose(score, budget)]
        output[role] = base_flat.clone()
        output[role][selected] = teacher_flat[selected]
        if int((output[role] != base_flat).sum()) != budget:
            raise ValueError(f"Incorrect mapped update support for {role}/{name}")
        retained_energy[role] = float(delta[selected].square().sum(dtype=torch.float64))
        output[role] = output[role].reshape(base.shape).cpu()
    return output, {"updated": moved.numel(), "retained": budget,
                    "energy": float(absolute.square().sum(dtype=torch.float64)), "kept": retained_energy}


@torch.inference_mode()
def build(plan, device):
    index_name = "model.safetensors.index.json"
    source = Path(plan["models"]["math31"]["path"])
    index = panel.read(source / index_name)
    locations = {role: WORK / role for role in ROLES}
    for role, folder in locations.items():
        if (REPORT / f"{role}.json").exists() or folder.exists():
            raise FileExistsError(f"Refusing to overwrite an existing physical arm: {role}")
    for folder in locations.values():
        folder.mkdir()
        for file in source.iterdir():
            if file.is_file() and file.suffix != ".safetensors":
                shutil.copy2(file, folder / file.name)
    statistics, digests = {}, {role: {} for role in ROLES}
    with ExitStack() as stack:
        base, teacher = (Checkpoint(stack, plan["models"][role]) for role in ("base", "math31"))
        if set(base.index) != set(teacher.index) or teacher.index != index["weight_map"]:
            raise ValueError("Teacher and base projection coordinates are incompatible")
        parameters = 0
        for shard in sorted(set(teacher.index.values())):
            tensors = {role: {} for role in ROLES}
            for name, packed in teacher.index.items():
                if packed != shard:
                    continue
                value = teacher.tensor(name)
                parameters += value.numel()
                if name.split(".")[-2] in PROJECTION_TYPES:
                    initial = base.tensor(name)
                    if initial.shape != value.shape or value.ndim != 2:
                        raise ValueError(f"Incompatible projection shape: {name}")
                    mapped, statistics[name] = mapped_tensors(name, initial.to(device), value.to(device))
                else:
                    mapped = dict.fromkeys(ROLES, value)
                for role in ROLES:
                    tensors[role][name] = mapped[role]
            for role in ROLES:
                weight_path = locations[role] / shard
                save_file(tensors[role], weight_path, metadata={"format": "pt"})
                digests[role][shard] = panel.sha(weight_path)
            print("Written physical shard", shard, flush=True)
    if parameters != plan["parameters"] or len(statistics) != 32 * len(PROJECTION_TYPES):
        raise ValueError("Unexpected physical parameter count or incomplete support")
    details = REPORT / "support.json"
    panel.write_json(details, {"by_tensor": statistics, "protocol_sha256": panel.sha(LOCK)})
    for role, folder in locations.items():
        panel.write_json(REPORT / f"{role}.json", {
            "protocol_sha256": panel.sha(LOCK), "support_sha256": panel.sha(details),
            "path": str(folder), "shards": digests[role], "parameters": parameters,
            "new_text_tokens": 0, "gradient_updates": 0, "calibration_forwards": 0,
        })


def evaluate(plan, role, device):
    endpoint = panel.freeze()
    weights = panel.read(REPORT / f"{role}.json")
    panel.verify(LOCK, weights["protocol_sha256"])
    path = Path(weights["path"])
    for name, digest in weights["shards"].items():
        panel.verify(path / name, digest)
    tokenizer_path = Path(plan["models"]["math31"]["path"]) / "tokenizer.json"
    panel.verify(path / "tokenizer.json", plan["pins"][str(tokenizer_path)])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    model = panel.common.load_model(path, device)
    if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != weights["parameters"]:
        raise ValueError("The loaded model differs from the physical BF16 receipt")
    print("Native math generation", role, flush=True)
    result = panel.generate(model, tokenizer, endpoint, role, "math", "shared")
    panel.write_json(WORK / f"{role}_math.json", {"protocol_sha256": panel.sha(LOCK), "rows": result})
    print(role, "strict", sum(row["strict"] for row in result), "/", len(result), flush=True)


def compare():
    names = (*ROLES, "full_math31")
    source = {"full_math31": TEACHER_MATH} | {role: WORK / f"{role}_math.json" for role in ROLES}
    cases = [row["id"] for row in panel.freeze()["rows"]["math"]]
    measurements = {}
    for role, file in source.items():
        raw = panel.read(file)
        panel.verify(panel.LOCK if role == "full_math31" else LOCK, raw["protocol_sha256"])
        rows = {row["id"]: row for row in raw["rows"]}
        if rows.keys() != set(cases) or len(raw["rows"]) != len(cases):
            raise ValueError(f"Incomplete or duplicate outcomes in {role}")
        measurements[role] = [rows[id_] for id_ in cases]
    support = REPORT / "support.json"
    stored_support = panel.read(support)
    panel.verify(LOCK, stored_support["protocol_sha256"])
    counts = list(stored_support["by_tensor"].values())
    energy = sum(row["energy"] for row in counts)
    draws = np.random.default_rng(61220).integers(len(cases), size=(10000, len(cases)))
    strict = {role: np.array([int(row["strict"]) for row in rows]) for role, rows in measurements.items()}
    comparisons = {}
    for arm, other in (("update_magnitude", "base_magnitude"), ("update_magnitude", "uniform"),
                       *((role, "full_math31") for role in ROLES)):
        diff = strict[arm] - strict[other]
        comparisons[f"{arm}_minus_{other}"] = {
            "difference_pp": float(diff.mean() * 100),
            "paired_95pct_pp": (np.quantile(diff[draws].mean(1), [0.025, 0.975]) * 100).tolist(),
            "gain": [q for q, d in zip(cases, diff, strict=True) if d == 1],
            "loss": [q for q, d in zip(cases, diff, strict=True) if d == -1],
        }
    result = {
        "protocol_sha256": panel.sha(LOCK), "support_sha256": panel.sha(support),
        "total_trunk_changes": sum(row["updated"] for row in counts),
        "retained_trunk_changes": sum(row["retained"] for row in counts),
        "retained_trunk_update_energy": {role: sum(row["kept"][role] for row in counts) / energy for role in ROLES},
        "raw": {role: {"path": str(path), "sha256": panel.sha(path)} for role, path in source.items()},
        "scores": {role: {"n": len(cases), "strict": int(strict[role].sum()),
                          "correct": sum(row["correct"] for row in measurements[role]),
                          "eos": sum(row["finish"] == "eos" for row in measurements[role])} for role in names},
        "comparisons": comparisons,
        "per_problem": {q: {role: {k: measurements[role][i][k] for k in ("strict", "correct", "finish")}
                            for role in names} for i, q in enumerate(cases)},
    }
    panel.write_json(REPORT / "paired.json", result)
    print(result["scores"], result["retained_trunk_update_energy"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "evaluate", "compare"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    if args.command == "compare":
        compare()
    else:
        with (WORK.parent.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.command == "build":
                build(plan, device)
            elif args.role is None:
                parser.error("Specify a mapping role to evaluate")
            else:
                evaluate(plan, args.role, device)
