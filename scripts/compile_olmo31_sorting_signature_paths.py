"""Fit native whole-program decisions while preserving the neutral BF16 trajectories."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from scripts import audit_olmo31_sorting_signature_forks as forks
from scripts import compile_olmo31_sorting_balanced_rows as balanced
from scripts.ifeval_run import sha, verify, write_json


suite, study, guard = forks.suite, forks.study, forks.guard
ROLE = "signature_guarded_paths"
LOCK = suite.REPORT / "path_design.json"
PROOF = suite.REPORT / "path_candidate.json"
ROW = balanced.original.ROW


def sealed_paths():
    references = [suite.LOCK, forks.LOCK, balanced.LOCK, balanced.PROOF]
    choices = {}
    for shape in (4, 1):
        path = suite.REPORT / f"causal_b{shape}.json"
        results = study.leases.pinned(path)["results"]
        references.append(path)
        candidates = {}
        for index, contrast in enumerate(results):
            target, foil = contrast["target"], contrast["foil"]
            if (target["strict"] and not foil["strict"] and target["target_margin"] <= 4.0
                    and target["selected"] == suite.freeze()["token"]):
                key = (target["id"], target["selected"])
                priority = (target["target_margin"], target["step"])
                if key not in candidates or priority < candidates[key][0]:
                    candidates[key] = (priority, index, target)
        choices[shape] = candidates
    shared = sorted(set(choices[4]) & set(choices[1]))
    records = {str(shape): [dict(index=choices[shape][key][1], **choices[shape][key][2])
                            for key in shared] for shape in (4, 1)}
    return records, references


def freeze(plan):
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    paths, refs = sealed_paths()
    original_ids, prior, _, _ = balanced.source_winners(plan)
    new_ids = sorted({*original_ids, *(item["original"] for group in paths.values() for item in group)})
    lock = {"pins": {str(path): sha(path) for path in (Path(__file__), *refs)},
            "paths": paths, "editable": new_ids, "baseline_editable": original_ids,
            "prior_actions": len(prior), "min_paired_cases": 2, "max_relative_l2": .04,
            "source_margin": .18, "guard_margin": .035, "snap_guard": .025,
            "max_rounds": 40, "max_new_violations": 32, "batch_shapes": [4, 1],
            "scope": "Train on exactly the target actions that cause strict free-program recovery in both "
                     "native batch shapes while the one-token near-score foil fails. Preserve original "
                     "sort-prefix constraints and original MBPP paths, plus the entire new winning paths "
                     "and strict original source trajectories. No leave-out results enter the optimization."}
    write_json(LOCK, lock)
    return lock


def as_float(bits):
    return torch.from_numpy(bits).view(torch.bfloat16).float().numpy()


def observed_rows(lock):
    state_groups, evidence, desired, positive = [], [], [], []
    paths = []
    mbpp = guard.WORK / "fit_activations.npz"
    with np.load(mbpp, allow_pickle=False) as data:
        state_groups.append(as_float(data["states"]))
        evidence.append(data["marks"])
        desired.append(data["marks"][:, 0].astype(np.int64))
        positive.append(np.zeros(len(evidence[-1]), dtype=bool))
    paths.append(guard.REPORT / "fit_activations.json")
    for shape in lock["batch_shapes"]:
        stem = f"fixed_masked_source_b{shape}"
        raw = suite.WORK / f"{stem}.npz"
        receipt = suite.REPORT / f"{stem}.json"
        rows = study.leases.pinned(receipt)["rows"]
        paths.append(receipt)
        with np.load(raw, allow_pickle=False) as data:
            end = 0
            for row in rows:
                start, end = end, end + len(row["tokens"])
                if not row["strict"]:
                    continue
                state_groups.append(as_float(data["states"][start:end]))
                evidence.append(data["marks"][start:end])
                desired.append(np.asarray(row["tokens"], dtype=np.int64))
                positive.append(np.zeros(end - start, dtype=bool))
        causal = suite.WORK / f"causal_b{shape}.npz"
        record = suite.REPORT / f"causal_b{shape}.json"
        study.leases.pinned(record)
        paths.append(record)
        with np.load(causal, allow_pickle=False) as data:
            for item in lock["paths"][str(shape)]:
                idx = item["index"]
                marks = data[f"marks_{idx}"]
                if marks[:, 4].astype(int).tolist() != item["tokens"]:
                    raise ValueError("Native conditioned program does not match its locked generated tokens")
                state_groups.append(as_float(data[f"trajectory_{idx}"]))
                evidence.append(marks[:, :4])
                desired.append(marks[:, 4].astype(np.int64))
                watched = np.zeros(len(marks), dtype=bool)
                watched[item["step"]] = True
                positive.append(watched)
    return tuple(np.concatenate(batch) for batch in (state_groups, evidence, desired, positive)), paths


def export(spec, ids, rows):
    source = Path(spec["path"])
    weights_path = source / "model.safetensors"
    destination = suite.WORK / ROLE
    select = torch.tensor(ids)
    values = torch.tensor(rows, dtype=torch.bfloat16)
    if not destination.exists():
        with TemporaryDirectory(dir=suite.WORK, prefix="path-stage-") as temp:
            stage = Path(temp)
            with safe_open(weights_path, framework="pt", device="cpu") as archive:
                weights = {key: archive.get_tensor(key) for key in archive.keys()}
                weights[ROW] = weights[ROW].clone()
                weights[ROW][select] = values
                save_file(weights, stage / weights_path.name, metadata=archive.metadata())
            del weights
            for path in source.iterdir():
                if path.is_file() and path.suffix not in {".safetensors", ".bin"}:
                    shutil.copy2(path, stage / path.name)
            stage.rename(destination)
    result = destination / weights_path.name
    count = 0
    with safe_open(weights_path, framework="pt", device="cpu") as parent, \
         safe_open(result, framework="pt", device="cpu") as candidate:
        if candidate.keys() != parent.keys():
            raise ValueError("The physical candidate changed tensor inventory")
        for key in parent.keys():
            before, after = parent.get_tensor(key), candidate.get_tensor(key)
            if key == ROW:
                if not torch.equal(after[select].view(torch.int16), values.view(torch.int16)):
                    raise ValueError("Published BF16 bytes differ from the fitted rows")
                after = after.clone()
                after[select] = before[select]
            if before.dtype != after.dtype or not torch.equal(before.view(torch.uint8), after.view(torch.uint8)):
                raise ValueError(f"Unexpected tensor modification in {key}")
            count += after.numel()
    if count != study.PARAMS:
        raise ValueError("Exact physical parameter budget changed")
    return {"path": str(destination), "parameters": count, "weights_sha256": sha(result),
            "tokenizer_sha256": sha(destination / "tokenizer.json"), "config_sha256": sha(destination / "config.json")}


def build(gpu):
    if PROOF.exists():
        return study.leases.pinned(PROOF)
    plan = study.freeze()
    lock = freeze(plan)
    if len(lock["paths"]["4"]) < lock["min_paired_cases"]:
        proof = {"pins": {str(LOCK): sha(LOCK)}, "passed": False, "reason": "fewer than two paired action rescues"}
        write_json(PROOF, proof)
        return proof
    old_ids, known, files, _ = balanced.source_winners(plan)
    if old_ids != lock["baseline_editable"]:
        raise ValueError("Existing source actions changed")
    raw, sources = observed_rows(lock)
    native_states, marks, native_wanted, positive = raw
    ids = lock["editable"]
    target = suite.freeze()["token"]
    native_order = np.concatenate((np.flatnonzero(positive), np.flatnonzero(~positive)))
    states = np.vstack((np.stack([value for value, _, _, _ in known]), native_states[native_order]))
    marks = marks[native_order]
    want = np.concatenate(([wanted for _, wanted, _, _ in known], native_wanted[native_order]))
    spec = plan["models"]["fixed_masked"]
    path = Path(spec["path"]) / "model.safetensors"
    verify(path, spec["weights_sha256"])
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        full_head = checkpoint.get_tensor(ROW)
        initial = full_head[ids].double().numpy()
    own, others = balanced.native_head(states, full_head, ids, gpu)
    old_positions = len(known)
    own[old_positions:, ids.index(target)] = marks[:, 2]
    for col, row in enumerate(ids):
        matches = marks[:, 1] == row
        own[old_positions:, col][matches] = marks[matches, 3]
    keep_max = ~np.isin(marks[:, 0], ids)
    others[old_positions:][keep_max] = marks[keep_max, 3]
    source_end = old_positions + int(positive.sum())
    associated = balanced.inequalities(states, want, own, others, ids, source_end, lock)
    rows, audit = balanced.solve(states, initial, associated, source_end, target, ids, lock)
    output = {"pins": {str(p): sha(p) for p in (LOCK, *files, *sources)}, "passed": audit["passed"],
              "source_positions": source_end, "all_positions": len(states), "audit": audit, "editable": ids}
    print("Native path fit", audit, flush=True)
    if audit["passed"]:
        output["model"] = export(spec, ids, rows)
        output["changes"] = np.count_nonzero(rows != initial, axis=1).tolist()
    write_json(PROOF, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    print(build(args.gpu), flush=True)
