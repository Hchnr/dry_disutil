"""Interchange one learned role coordinate in otherwise native generation."""

import argparse
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_order_role_depth as depth
from scripts.ifeval_run import sha, write_json

study, REPORT = depth.study, depth.REPORT
LOCK = REPORT / "intervention_protocol.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    plan = depth.freeze()
    result = REPORT / "layer_pairs.json"
    refs = (Path(__file__), depth.LOCK, result, Path(plan["source"]), Path(plan["blind"]))
    settings = {"pins": {str(p): sha(p) for p in refs}, "seed": 202612201344,
                "arms": ["native", "swap", "reinforce", "orthogonal"],
                "scope": "At each source-selected layer and position, transplant the scalar coordinate from "
                         "the valid counterfactual. Reflect the dose away from the opposite or apply it in "
                         "a fixed orthogonal direction. This paired oracle experiment audits the actual next "
                         "cache token and does not export or select a checkpoint."}
    write_json(LOCK, settings)
    return settings


def vectors(axis, seed):
    main = torch.from_numpy(axis).to(dtype=torch.float64)
    unit = main / main.norm()
    random = torch.randn(len(main), dtype=main.dtype, generator=torch.Generator().manual_seed(seed))
    residual = random - (random @ unit) * unit
    return unit, residual / residual.norm()


def counterpart(cases):
    indexed = {(q["family"], q["style"], q["mode"]): i for i, q in enumerate(cases)}
    return [indexed[q["family"], q["style"], "scan" if q["mode"] == "index" else "index"] for q in cases]


def observe(model, site, layer, tasks, capture, batch, stops, direction, doses):
    down = model.model.layers[layer].mlp.down_proj
    records, realized = [], []
    for i in range(0, len(tasks), batch):
        group = tasks[i:i + batch]
        width = max(len(q["input_ids"]) for q in group)
        columns = ([width - len(q["input_ids"]) + capture["instruction_token_indices"][i+j]
                    for j, q in enumerate(group)] if site == "instruction" else [-1] * len(group))
        indices = torch.arange(len(group), device=model.device)

        def modify(_, args):
            original = args[0][indices, columns]
            changed = (original.float() + doses[i:i + len(group), None] * direction).bfloat16()
            realized.extend((changed.float() - original.float()).norm(dim=1).cpu().tolist())
            adjusted = args[0].clone()
            adjusted[indices, columns] = changed
            return (adjusted, *args[1:])

        handle = None if direction is None else down.register_forward_pre_hook(modify)
        try:
            observed, _ = depth.native.probe(model, group, stops)
            records.extend(observed)
        finally:
            if handle is not None:
                handle.remove()
    return {"records": records, "realized_displacement": realized}


@torch.inference_mode()
def run(site, cohort, gpu):
    target = REPORT / f"{site}_{cohort}_intervention.json"
    if target.exists():
        return study.leases.pinned(target)
    plan, geometry, design = freeze(), study.leases.pinned(REPORT / "layer_pairs.json"), depth.freeze()
    layer = geometry["selected_from_source"][site]
    key = f"{layer}_{site}"
    refs = (LOCK, depth.capture_path("fixed_masked", cohort), Path(geometry["axes"]))
    captured = study.leases.pinned(refs[1])
    tasks = study.READ(Path(design[cohort]))
    if captured["ids"] != [q["id"] for q in tasks]:
        raise ValueError("Intervention task identities differ from captured pair states")
    with np.load(geometry["axes"], allow_pickle=False) as bank:
        unit, control = vectors(bank[key], plan["seed"])
    with np.load(captured["states"], allow_pickle=False) as bank:
        state = torch.from_numpy(bank[key]).view(torch.bfloat16).double()
    coordinate = state @ unit
    delta = coordinate[counterpart(tasks)] - coordinate
    config = study.freeze()
    results = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(config, "fixed_masked", device)
        with olmo_layer_rope(model):
            for arm in plan["arms"]:
                direction = {"native": None, "swap": unit, "reinforce": unit, "orthogonal": control}[arm]
                if direction is not None:
                    direction = direction.to(device=device, dtype=torch.float32)
                doses = (-delta if arm == "reinforce" else delta).to(device=device, dtype=torch.float32)
                results[arm] = observe(model, site, layer, tasks, captured, design["batch"], config["stops"],
                                       direction, doses)
    baseline = results["native"]["records"]
    if [q["native"] for q in baseline] != captured["native"]:
        raise ValueError("Native context recreation did not reproduce the captured winners")
    for arm, v in results.items():
        shifts = [x["pair_margin"] - y["pair_margin"] for x, y in zip(v["records"], baseline, strict=True)]
        v["median_margin_change"] = float(np.median(shifts))
        v["canonical"] = {m: sum(q["strict_choice"] for q in v["records"] if q["mode"] == m)
                          for m in depth.design.MODES}
        print(site, cohort, arm, round(v["median_margin_change"], 5), v["canonical"], flush=True)
    scored = {"pins": {str(p): sha(p) for p in refs}, "site": site, "cohort": cohort, "layer": layer, "results": results}
    write_json(target, scored)
    return scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=("freeze", *depth.SITES))
    parser.add_argument("--cohort", choices=("source", "blind"), default="blind")
    parser.add_argument("--gpu", type=int, default=0)
    options = parser.parse_args()
    if options.site == "freeze":
        freeze()
    else:
        run(options.site, options.cohort, options.gpu)
