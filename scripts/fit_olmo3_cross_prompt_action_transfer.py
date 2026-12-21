"""Fit identical family witnesses with Euclidean and guard-covariance row costs."""

import argparse
from collections import Counter
import fcntl
from math import prod
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from safetensors import safe_open
from safetensors.torch import load_file
import torch

from scripts.eval_olmo3_execution_panel_sparse_readout import header
from scripts import olmo3_cross_prompt_action_transfer as panel
from scripts import olmo3_execution_panel_fit as solver
from scripts.ifeval_run import sha, verify, write_json


FIT_LOCK = panel.REPORT / "fitting_protocol.json"
FIT = panel.REPORT / "fitting.json"


def freeze(releases, evidence):
    if FIT_LOCK.exists():
        value = panel.READ(FIT_LOCK)
        for path, digest in value["pins"].items():
            verify(Path(path), digest)
        if value["release_source"] != str(releases):
            raise ValueError("Fitting is already frozen to different support evidence")
        return value
    verify(releases, panel.READ(evidence)["raw_sha256"])
    paths = (Path(__file__), Path(solver.__file__), panel.LOCK, releases, evidence)
    value = {"pins": {str(p): sha(p) for p in paths}, "origin": panel.PRIOR,
             "controls": [panel.L2, panel.GUARDED], "same_ids_and_frames": True,
             "release_source": str(releases)}
    write_json(FIT_LOCK, value)
    return value


def guard_factor(features, keys, weight):
    """C = I + weight * E_case E_step[unit(h) unit(h)^T]."""
    per_case = Counter(keys)
    scaled = torch.nn.functional.normalize(features, dim=1)
    importance = scaled.new_tensor([weight/(len(per_case)*per_case[k]) for k in keys])
    scaled = scaled * importance.sqrt()[:, None]
    covariance = scaled.T @ scaled
    covariance.diagonal().add_(1.0)
    return torch.linalg.cholesky(covariance)


def fit_with_guard_cost(frames, anchor, ids, settings):
    device = anchor.device
    states = torch.stack([f.hidden for f in frames]).to(device=device, dtype=torch.float64)
    guard_indices = [i for i, f in enumerate(frames) if f.kind == "guard"]
    if not guard_indices:
        raise ValueError("The guard-weighted cost requires at least one certified context")
    factor = guard_factor(states[guard_indices], [frames[i].key for i in guard_indices],
                          settings["guard_covariance_weight"])
    features = torch.linalg.solve_triangular(factor, states.T.contiguous(), upper=False).T.contiguous().cpu().numpy()
    unweighted_solve = solver.constraint_solve

    def transformed_solve(active, _original_features, scores, rows):
        update = unweighted_solve(active, features, scores, rows)
        original = torch.linalg.solve_triangular(factor.T, update.to(device, dtype=factor.dtype).T.contiguous(),
                                                 upper=True)
        return original.T.contiguous().float().cpu()

    with patch.object(solver, "constraint_solve", transformed_solve):
        fitted, reports = solver.fit_frames(frames, anchor, ids, settings)
    difference = fitted.to(device, dtype=factor.dtype) - anchor.to(factor.dtype)
    weighted = float((difference @ factor).square().sum())
    return fitted, reports, weighted


def physical_audit(base, candidate, names):
    key = panel.old.prior.READOUT
    first, second = (Path(m["path"]) / "model.safetensors" for m in (base, candidate))
    start, tensors = header(first)
    if header(second) != (start, tensors) or first.stat().st_size != second.stat().st_size:
        raise ValueError("Readout update changed tensor storage layout")
    for filename in set(base["files"]) - {"model.safetensors", "mapping.json"}:
        if base["files"][filename] != candidate["files"][filename]:
            raise ValueError(f"Modified unrelated artifact {filename}")
    mapping_before, mapping_after = (panel.READ(p.parent/"mapping.json") for p in (first, second))
    for mapping in (mapping_before, mapping_after):
        mapping.pop("plan_sha256", None)
    if mapping_before != mapping_after:
        raise ValueError("Physical compression mappings changed beyond run provenance")
    if tensors[key]["dtype"] != "BF16":
        raise ValueError("Only native BF16 readout updates are supported")
    cell_bytes = 2*tensors[key]["shape"][1]
    offsets = [start+tensors[key]["data_offsets"][0]+i*cell_bytes for i in names]
    with (safe_open(first, framework="pt") as a, safe_open(second, framework="pt") as b,
          first.open("rb") as x, second.open("rb") as y):
        before, after = a.get_slice(key), b.get_slice(key)
        changes = {i: int((before[i:i+1, :].view(torch.int16) != after[i:i+1, :].view(torch.int16)).sum())
                   for i in names}
        for point in offsets + [first.stat().st_size]:
            while x.tell() < point:
                count = min(8*1024*1024, point-x.tell())
                if x.read(count) != y.read(count):
                    raise ValueError("Physical data changed outside the registered vocabulary rows")
            if point != first.stat().st_size:
                x.seek(point+cell_bytes)
                y.seek(point+cell_bytes)
    parameters = sum(prod(t["shape"]) for t in tensors.values())
    for name in panel.old.prior.CORE.AUX:
        with safe_open(second.parent/name, framework="pt") as file:
            parameters += prod(file.get_slice("gain").get_shape())
    if parameters != base["parameters"] or parameters != candidate["parameters"] or not all(changes.values()):
        raise ValueError("Physical parameter count or readout changes did not match registration")
    return {"parameters": parameters, "changed_coordinates_by_row": changes, "identical_other_tensors": len(tensors)-1}


def export(plan, role, ids, rows, budget, release):
    base = plan["models"][panel.PRIOR]
    source = Path(base["path"])
    core = panel.old.prior.CORE
    loaded = load_file(source/"model.safetensors")
    head = loaded[panel.old.prior.READOUT]
    changes = (head[ids].view(torch.int16) != rows.view(torch.int16)).any(1)
    changed_ids = ids[changes].tolist()
    if not changed_ids:
        return None
    head.index_copy_(0, ids, rows)
    parents = [load_file(source / key) for key in core.AUX]
    metadata = {"changed_readout_rows": changed_ids, "native_releases_sha256": sha(release),
                "text_tokens": None, "model_forwards": None, "construction_budget": budget,
                "untracked": "The inherited batched prefill screen does not report its forwarded token total."}
    with patch.multiple(core, REPORT=panel.REPORT, WORK=panel.WORK, LOCK=FIT_LOCK):
        core.record_package(role, loaded, parents, panel.READ(source/"config.json"),
                            panel.READ(source/"mapping.json"), source, metadata,
                            {"compressed_parameters": base["parameters"]})
    candidate = panel.READ(panel.REPORT/f"{role}.json")
    audit = physical_audit(base, candidate, changed_ids)
    print(role, audit, flush=True)
    return audit


@torch.inference_mode()
def run(plan, device, releases, evidence):
    start = perf_counter()
    freeze(releases, evidence)
    if FIT.exists():
        raise FileExistsError("A support fitting result already exists")
    record = panel.READ(releases)
    verify(panel.LOCK, record["protocol_sha256"])
    outcomes = record["outcomes"]
    certified = {k:r for k,r in outcomes.items() if r["winning"]}
    teacher_tokens = {name: sum(r["generated_tokens"] for r in panel.READ(panel.WORK/f"source_{name}.json")["rows"])
                      for name in panel.TEACHERS}
    budget = {"new_support_prompts": len(outcomes), "teacher_generated_tokens": teacher_tokens,
              "student_natural_greedy_tokens": sum(len(r["native_single"]["tokens"]) for r in outcomes.values()),
              "original_seed_trials": sum(r["seed_trial"] is not None for r in outcomes.values()),
              "fallback_native_trials": sum(len(r["attempts"]) for r in outcomes.values()),
              "archived_api_native_trials": sum(len(r.get("api_attempts", [])) for r in outcomes.values()),
              "gradient_updates": 0}
    result = {"protocol_sha256": sha(FIT_LOCK), "published": [], "certified": list(certified), "arms": {},
              "budget": budget}
    if not certified:
        result["status"] = "No new native release on the fixed support cohort. Compare archived weights."
        write_json(FIT, result)
        return
    model, tokenizer = panel.open_model(plan, panel.PRIOR, device)
    ids = sorted({x["target"] for w in certified.values() for x in w["winning"]["competitive_steps"]})
    changed_ids = torch.tensor(ids, device=device)
    settings = plan["solver"]
    frames = []
    for case in plan["sets"]["support"] + plan["old_repairs"]:
        key = case["id"]
        entry = outcomes.get(key)
        if entry and not (key in certified or entry["native_single"]["strict"]):
            continue
        trace = solver.capture(model, tokenizer, plan, settings, case, certified.get(key), changed_ids)
        frames.extend(trace)
        print(key, "witness" if key in certified else "guard", len(trace), flush=True)
    if {f.key for f in frames if f.kind == "fork"} != set(certified):
        raise ValueError("A source certificate did not replay before fitting")
    anchor = model.lm_head.weight.index_select(0, changed_ids)
    expected = [q["id"] for q in plan["old_repairs"]]
    guard_ids = {f.key for f in frames if f.kind == "guard"}
    if not set(expected).issubset(guard_ids):
        raise ValueError("A retained old repair failed same-card replay")
    choices = {}
    guard_hidden = torch.stack([f.hidden for f in frames if f.kind == "guard"]).to(device, torch.float32)
    for role in (panel.L2, panel.GUARDED):
        try:
            if role == panel.L2:
                rows, passes = solver.fit_frames(frames, anchor, changed_ids, settings)
                detail = {}
            else:
                rows, passes, cost = fit_with_guard_cost(frames, anchor, changed_ids, settings)
                detail = {"weighted_cost": cost}
        except ValueError as failure:
            result["arms"][role] = {"failure": str(failure)}
            continue
        choices[role] = rows
        delta = rows.to(device, torch.float32) - anchor.float()
        guard_shift = guard_hidden @ delta.T
        result["arms"][role] = {"passes": passes, "guard_logit_shift_rms": float(guard_shift.square().mean().sqrt()),
                                  "guard_logit_shift_peak": float(guard_shift.abs().max()),
                                  "bf16_row_delta_l2": delta.norm(dim=1).tolist()} | detail
    del model, anchor
    result.update({"target_rows": ids, "frame_counts": dict(Counter(f.kind for f in frames)),
                   "guard_cases": sorted(guard_ids)})
    for role, rows in choices.items():
        audit = export(plan, role, changed_ids.cpu(), rows, budget | {"captured_native_states": len(frames)}, releases)
        if audit is not None:
            result["published"].append(role)
            result["arms"][role]["physical_audit"] = audit
    result["fitting_and_export_elapsed_seconds"] = perf_counter() - start
    write_json(FIT, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--include-api-reuse", action="store_true")
    args = cli.parse_args()
    plan = panel.freeze()
    if args.include_api_reuse:
        from scripts import olmo3_cross_prompt_api_reuse as reuse

        releases, evidence = reuse.MERGED, reuse.RECEIPT
    else:
        releases, evidence = panel.RELEASES, panel.REPORT/"native_releases.json"
    gpu = 0
    with (panel.old.prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        run(plan, torch.device(f"cuda:{gpu}"), releases, evidence)
