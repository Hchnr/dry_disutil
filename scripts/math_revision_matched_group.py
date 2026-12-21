"""Write an equal-dose, equal-support control using exact BF16 midpoint ties."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights, _serialize, finalize
from scripts import math_delta_path_fold as groups
from scripts import math_revision_trajectory_fold as fit
from scripts import math_revision_trajectory_protocol as protocol
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_delta_matched_midpoints import movement, tie_bounds

ROLE = "matched-ties-code31"
LOCK = protocol.FOLDER / "matched_ties_plan.json"
TARGET = protocol.ARTIFACTS / ROLE
GEOMETRY = protocol.FOLDER / "matched_ties_geometry.json"
SEED = 2026121931


def freeze():
    manifest = protocol.receipt(fit.ROLES[0])
    datum = read_json(manifest)
    verify(protocol.LOCK, datum["lock_sha256"])
    verify(fit.FIT, datum["fit_sha256"])
    active = [i for i, state in enumerate(datum["chosen_states"]) if state]
    return fit.seal(LOCK, {"source_sha256": sha(Path(__file__)), "protocol_sha256": sha(protocol.LOCK),
                          "fit_sha256": sha(fit.FIT), "guarded_reference_sha256": sha(manifest), "support": active,
                          "target_movement": sum(datum["actual_group_squared_movement"]), "relative_tolerance": .005,
                          "continuum": 0.5, "seed": SEED, "weight_only": True,
                          "question": "Post-fit comparison on the same selected groups and BF16 movement."})


@torch.inference_mode()
def export(plan, device):
    frozen = protocol.freeze()
    for role in protocol.MODELS:
        protocol.verify_checkpoint(role, frozen)
    models = [Weights(protocol.MODELS[r]) for r in ("code", "math", "legacy")]
    source = models[0]
    selected = {k for k, g in groups.task_groups().items() if g in plan["support"]}
    bounds = torch.zeros(4, dtype=torch.float64, device=device)
    total = torch.zeros(3, dtype=torch.float64, device=device)
    rng = torch.Generator(device=device).manual_seed(SEED)
    with ExitStack() as files:
        opened = [{s: files.enter_context(safe_open(w.path / s, framework="pt", device="cpu"))
                   for s in sorted(set(w.mapping.values()))} for w in models]

        def tensor(index, key):
            return opened[index][models[index].mapping[key]].get_tensor(key)

        for key in sorted(selected):
            point, _, even, low, high, tie = tie_bounds(tensor(0, key).to(device), tensor(1, key).to(device))
            bounds += torch.stack((movement(low, point), movement(high, point), movement(even, point), tie.sum()))
        lower, upper, even_energy, count = bounds.tolist()
        probability = (plan["target_movement"] - lower) / (upper - lower) if upper > lower else -1
        summary = {"minimum": lower, "maximum": upper, "nearest_even": even_energy, "exact_ties": int(count),
                   "probability_toward_math": probability, "plan_sha256": sha(LOCK), "projected_matrices": len(selected)}
        print(summary, flush=True)
        if not 0 <= probability <= 1:
            write_json(GEOMETRY, summary | {"has_candidate": False})
            return
        TARGET.mkdir(parents=True, exist_ok=True)
        manifest = TARGET / "fusion.json"
        if manifest.exists():
            verify(LOCK, read_json(manifest)["match_plan_sha256"])
            return
        record = {"method": ROLE, "lock_sha256": sha(protocol.LOCK), "match_plan_sha256": sha(LOCK), "shards": {},
                  "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}}}
        for name, original in opened[0].items():
            keys = original.keys()
            saved = {}
            for key in keys:
                if key not in selected:
                    saved[key] = tensor(0, key)
                    continue
                point, target, even, low, high, tie = tie_bounds(tensor(0, key).to(device), tensor(1, key).to(device))
                prefer_high = torch.rand(even.shape, generator=rng, device=device) < probability
                actual = torch.where(prefer_high, high, low)
                if not torch.equal((target - actual.float()).abs(), (target - even.float()).abs()):
                    raise ValueError(f"Non-tie rounding error changed in {key}")
                upgrade = point - tensor(2, key).to(device).float()
                total += torch.stack((movement(actual, point), ((actual.float() - point) * upgrade).sum(dtype=torch.float64),
                                      (tie & (actual != even)).sum()))
                saved[key] = actual.cpu()
            shared = None if selected.intersection(keys) else (source.path / name, source.source["weights"][name])
            written, _ = _serialize(TARGET, name, saved, record, shared=shared)
            with safe_open(written, framework="pt", device="cpu") as check:
                if any(not torch.equal(w, check.get_tensor(k)) for k, w in saved.items()):
                    raise ValueError(f"Reload differs from computed BF16 in {name}")
    norm, dot, flips = total.tolist()
    relative = norm / plan["target_movement"] - 1
    qualified = abs(relative) <= plan["relative_tolerance"]
    if record["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("The equal-dose control must preserve the physical parameter count")
    result = summary | {"actual_movement": norm, "dot_with_upgrade": dot, "actual_relative_error": relative,
                        "flips_from_nearest_even": int(flips), "has_candidate": qualified}
    if qualified:
        finalize(ROLE, source, TARGET, {"results": str(protocol.WORK)}, record | result)
    write_json(GEOMETRY, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    torch.set_num_threads(4)
    export(freeze(), args.device)
