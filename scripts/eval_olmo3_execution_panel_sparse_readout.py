"""Export and replay the precommitted sparse OLMo output-head edit."""

import argparse
import fcntl
import json
from math import prod
from os import SEEK_SET
from pathlib import Path
from shutil import copyfile
from struct import unpack
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
import torch

from scripts import olmo3_execution_panel as panel
from scripts.eval_olmo3_execution_panel_release import check_candidate
from scripts.ifeval_run import sha, verify, write_json


REPORT = panel.REPORT / "sparse_readout_physical"
WORK = panel.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROLE = "released_readout_top410"
ROLES = (panel.BASE, panel.RELEASE, ROLE)
SPLIT_DEVICES = {"adapt": 1, "check": 3, "old_repaired": 1}
SOURCE = panel.REPORT / f"{panel.RELEASE}.json"
RULE = panel.REPORT / "readout_coordinate_ablation.json"
WEIGHTS = "model.safetensors"
SEED = 140549


def freeze():
    if LOCK.exists():
        config = panel.READ(LOCK)
        for path, digest in config["pins"].items():
            verify(Path(path), digest)
        return config

    original = panel.freeze()
    full = check_candidate()
    evidence = panel.READ(RULE)
    if (evidence["candidate_sha256"] != sha(SOURCE)
            or evidence["protocol_sha256"] != sha(panel.LOCK)
            or evidence["coordinates_per_decile"] != 410):
        raise ValueError("The earlier exact sparse-selection rule does not match this checkpoint")
    settings = {key: original[key] for key in ("batch", "cap", "stops")}
    if settings != {"batch": 4, "cap": 768, "stops": [100257, 100265]}:
        raise ValueError("The original decode settings changed")
    sources = (Path(__file__), panel.LOCK, SOURCE, RULE, Path(panel.canonical.__file__),
               Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/olmo_vocab_paired_parent.py"),
               Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"))
    config = {
        "selection": "Each of the existing two edited rows independently keeps the 410 largest absolute FP32 "
                     "differences between BF16 checkpoints; ties take lower coordinates; retain original BF16 bytes.",
        "coordinates_per_row": 410,
        "rows": full["changed_readout_rows"],
        "settings": settings,
        "devices": SPLIT_DEVICES,
        "construction_text_tokens": 0,
        "construction_model_forwards": 0,
        "models": {panel.BASE: original["baseline"], panel.RELEASE: full},
        "pins": {str(path): sha(path) for path in sources},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, config)
    return config


def header(path):
    with path.open("rb") as stream:
        size, = unpack("<Q", stream.read(8))
        tensors = json.loads(stream.read(size))
    tensors.pop("__metadata__", None)
    return size + 8, tensors


def desired_rows(base, full, row_ids, count):
    with safe_open(base, framework="pt", device="cpu") as first, safe_open(full, framework="pt", device="cpu") as second:
        before = first.get_slice(panel.READOUT)
        after = second.get_slice(panel.READOUT)
        ids = [slice(row, row + 1) for row in row_ids]
        source = torch.cat([before[row_slice, :] for row_slice in ids])
        target = torch.cat([after[row_slice, :] for row_slice in ids])
    if source.dtype != torch.bfloat16 or target.dtype != torch.bfloat16 or source.shape != target.shape:
        raise ValueError("Expected matching native BF16 readout rows")
    absolute = (target.float() - source.float()).abs()
    keep = torch.argsort(absolute, descending=True, stable=True)[:, :count]
    sparse = source.clone().scatter_(1, keep, target.gather(1, keep))
    if (sparse.view(torch.int16) != source.view(torch.int16)).sum(dim=1).tolist() != [count] * len(row_ids):
        raise ValueError("A predeclared coordinate did not change native BF16 bytes")
    return sparse, keep.tolist()


def verify_physical(base, full, sparse, config, wanted):
    start, tensors = header(base)
    if header(sparse) != (start, tensors) or sparse.stat().st_size != base.stat().st_size:
        raise ValueError("Sparse model changed the complete safetensor layout")
    with (base.open("rb") as parent, sparse.open("rb") as edited,
          safe_open(sparse, framework="pt", device="cpu") as sparse_view,
          safe_open(base, framework="pt", device="cpu") as base_view,
          safe_open(full, framework="pt", device="cpu") as full_view):
        sparse_rows = sparse_view.get_slice(panel.READOUT)
        base_rows = base_view.get_slice(panel.READOUT)
        full_rows = full_view.get_slice(panel.READOUT)
        width = tensors[panel.READOUT]["shape"][1]
        allowed = []
        for row, indices in zip(config["rows"], wanted, strict=True):
            actual = sparse_rows[row:row + 1, :].flatten()
            initial = base_rows[row:row + 1, :].flatten()
            final = full_rows[row:row + 1, :].flatten()
            magnitude = (final.float() - initial.float()).abs().numpy()
            cutoff = np.lexsort((np.arange(width), -magnitude))[:config["coordinates_per_row"]]
            changed, = np.where((actual.view(torch.int16) != initial.view(torch.int16)).numpy())
            if (indices != cutoff.tolist() or not np.array_equal(changed, np.sort(cutoff))
                    or not torch.equal(actual[changed].view(torch.int16), final[changed].view(torch.int16))):
                raise ValueError(f"Independently recovered physical changes disagree for row {row}")
            allowed.append(start + tensors[panel.READOUT]["data_offsets"][0] + 2 * width * row)
        for offset in sorted(allowed) + [base.stat().st_size]:
            while parent.tell() < offset:
                size = min(8 * 1024 * 1024, offset - parent.tell())
                if parent.read(size) != edited.read(size):
                    raise ValueError("Unexpected physical changes outside an edited output row")
            if offset != base.stat().st_size:
                parent.seek(offset + 2 * width, SEEK_SET)
                edited.seek(offset + 2 * width, SEEK_SET)
    return {"identical_other_tensors": len(tensors) - 1,
            "stored_parameters": sum(prod(tensor["shape"]) for tensor in tensors.values()),
            "changed_coordinates": {str(row): len(indices) for row, indices in zip(config["rows"], wanted, strict=True)}}


def export(config):
    parents = config["models"]
    parent, full = (Path(parents[role]["path"]) for role in ROLES[:2])
    for role in ROLES[:2]:
        for filename, digest in parents[role]["files"].items():
            verify(Path(parents[role]["path"]) / filename, digest)
    sparse, keep = desired_rows(parent / WEIGHTS, full / WEIGHTS, config["rows"], config["coordinates_per_row"])
    target = WORK / ROLE
    start, tensors = header(parent / WEIGHTS)
    readout = tensors[panel.READOUT]
    if readout["dtype"] != "BF16":
        raise ValueError("Cannot encode non-BF16 bytes as native rows")
    width = readout["shape"][1]
    patch_start = start + readout["data_offsets"][0]
    if not target.exists():
        pending = target.with_suffix(".pending")
        pending.mkdir(mode=0o700, exist_ok=True)
        for name in parents[panel.BASE]["files"]:
            copyfile(parent / name, pending / name)
        with (pending / WEIGHTS).open("r+b") as stream:
            for row_id, row in zip(config["rows"], sparse, strict=True):
                stream.seek(patch_start + 2 * width * row_id)
                stream.write(row.view(torch.int16).numpy().astype("<i2", copy=False).tobytes())
        pending.rename(target)
    audit = verify_physical(parent / WEIGHTS, full / WEIGHTS, target / WEIGHTS, config, keep)
    files = {name: sha(target / name) for name in parents[panel.BASE]["files"]}
    if any(digest != parents[panel.BASE]["files"][name] for name, digest in files.items() if name != WEIGHTS):
        raise ValueError("Non-weight asset changed")
    gains = sum(prod(header(target / name)[1]["gain"]["shape"]) for name in panel.CORE.AUX)
    actual_parameters = audit["stored_parameters"] + gains
    if actual_parameters != parents[panel.BASE]["parameters"]:
        raise ValueError("Sparse writeback changed the original physical parameter count")
    recorded = {"protocol_sha256": sha(LOCK), "path": str(target), "files": files,
                "parameters": actual_parameters, "physical_audit": audit,
                "selected_coordinates": dict(zip(map(str, config["rows"]), keep, strict=True))}
    write_json(REPORT / "physical.json", recorded)
    print("physical", audit, flush=True)


def native_rows(plan, role, device, cases):
    original_loader = panel.canonical.load_paired_parent_vocab
    stops = set(plan["settings"]["stops"])
    observed = []

    def load_and_observe(path, gpu):
        model = original_loader(path, gpu)
        generate = model.generate

        def observe(*args, **kwargs):
            output = generate(*args, **kwargs)
            width = kwargs["input_ids"].shape[1]
            for result in output[:, width:].tolist():
                end = next((i for i, word in enumerate(result) if word in stops), len(result))
                observed.append((result[:end], result[end] if end < len(result) else None))
            return output

        model.generate = observe
        return model

    with (patch.object(panel.canonical, "cases_for", return_value=cases),
          patch.object(panel.canonical, "load_paired_parent_vocab", side_effect=load_and_observe)):
        rows = panel.canonical.generate(plan, role, device)
    for row, (tokens, eos_id) in zip(rows, observed, strict=True):
        if row["tokens"] != tokens or (eos_id is not None) != (row["finish"] == "eos"):
            raise ValueError("Recorded trajectory does not match the canonical scoring sequence")
        row["eos_id"] = eos_id
    return rows


def run(config, gpu):
    receipt = REPORT / "physical.json"
    physical = panel.READ(receipt)
    verify(LOCK, physical["protocol_sha256"])
    models = config["models"] | {ROLE: physical}
    original = panel.freeze()
    splits = [split for split, device in config["devices"].items() if device == gpu]
    by_split = {split: original["old_repaired"] if split == "old_repaired" else original["cases"][split]
                for split in splits}
    if any(len(by_split[split]) % config["settings"]["batch"] for split in splits[:-1]):
        raise ValueError("Combining these splits would change native batch boundaries")
    cases = [case for split in splits for case in by_split[split]]
    with (panel.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        for role in ROLES:
            destination = WORK / f"gpu{gpu}_{role}.json"
            plan = {"settings": config["settings"], "models": models}
            metadata = {"protocol_sha256": sha(LOCK), "role": role, "gpu": gpu, "splits": splits,
                        "physical_sha256": sha(receipt)}
            if destination.exists():
                record = panel.READ(destination)
                if any(record[key] != value for key, value in metadata.items()):
                    raise ValueError(f"Stale generation receipt for {role} on GPU {gpu}")
                panel.canonical.verify_rows(record, cases, config["settings"])
                continue
            rows = native_rows(plan, role, device, cases)
            panel.canonical.verify_rows({"rows": rows}, cases, config["settings"])
            write_json(destination, metadata | {"rows": rows})
            print(gpu, role, "complete", flush=True)


def compare(config):
    original = panel.freeze()
    rng = np.random.default_rng(SEED)
    results = {}
    for split, gpu in config["devices"].items():
        cases = original["old_repaired"] if split == "old_repaired" else original["cases"][split]
        ids = [case["id"] for case in cases]
        trials, receipts = {}, {}
        for role in ROLES:
            raw = WORK / f"gpu{gpu}_{role}.json"
            record = panel.READ(raw)
            verify(LOCK, record["protocol_sha256"])
            verify(REPORT / "physical.json", record["physical_sha256"])
            if record["gpu"] != gpu or record["role"] != role:
                raise ValueError(f"Wrong physical arm or GPU identity for {role}")
            subset = [row for row in record["rows"] if row["id"] in ids]
            panel.canonical.verify_rows({"rows": subset}, cases, config["settings"])
            trials[role] = dict(zip(ids, subset, strict=True))
            receipts[role] = {"path": str(raw), "sha256": sha(raw)}
        groups = {role: {"strict": sum(r["strict"] for r in trial.values()),
                         "correct": sum(r["correct"] for r in trial.values()),
                         "eos": sum(r["finish"] == "eos" for r in trial.values()),
                         "passed": [key for key, r in trial.items() if r["strict"]]}
                  for role, trial in trials.items()}
        pairs = {}
        draws = rng.integers(len(ids), size=(20_000, len(ids)))
        for role in ROLES[:2]:
            stats = []
            for key in ids:
                reference, sparse = trials[role][key], trials[ROLE][key]
                path_keys = ("tokens", "finish", "eos_id")
                stats.append({"id": key, "strict_delta": int(sparse["strict"]) - int(reference["strict"]),
                              "same_trajectory": all(sparse[field] == reference[field] for field in path_keys),
                              "finishes": [reference["finish"], sparse["finish"]],
                              "eos_ids": [reference["eos_id"], sparse["eos_id"]]})
            delta = np.array([r["strict_delta"] for r in stats])
            pairs[role] = {"strict_delta_pp": float(delta.mean()*100),
                           "paired_95_pp": (np.quantile(delta[draws].mean(1), [.025, .975])*100).tolist(),
                           "same_trajectories": sum(r["same_trajectory"] for r in stats), "rows": stats}
        results[split] = {"gpu": gpu, "n": len(ids), "scores": groups, "pairs_sparse_vs": pairs, "receipts": receipts}
    write_json(REPORT / "paired.json", {"protocol_sha256": sha(LOCK),
               "physical_sha256": sha(REPORT / "physical.json"), "results": results})
    print({split: result["scores"] for split, result in results.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("export", "evaluate", "compare"))
    cli.add_argument("--gpu", choices=(1, 3), type=int)
    args = cli.parse_args()
    if args.operation == "evaluate" and args.gpu is None:
        cli.error("--gpu is required for native evaluation")
    settings = freeze()
    if args.operation == "export":
        export(settings)
    elif args.operation == "evaluate":
        run(settings, args.gpu)
    else:
        compare(settings)
