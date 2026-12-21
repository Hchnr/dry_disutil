"""Check overlap of physical donor deltas and attenuation coordinates in both source pairs."""

from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import eval_native_fusion_trajectories as native
from scripts import eval_olmo31_donor_topology_factorial as study
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


def tensors(stack, folder):
    index = folder / "model.safetensors.index.json"
    if not index.is_file():
        view = stack.enter_context(safe_open(folder / "model.safetensors", framework="pt", device="cpu"))
        return dict.fromkeys(view.keys(), view)
    entries = read_json(index)["weight_map"]
    files = {p: stack.enter_context(safe_open(folder / p, framework="pt", device="cpu"))
             for p in dict.fromkeys(entries.values())}
    return {k: files[p] for k, p in entries.items()}


def verify_code(folder):
    source = folder / "source.json"
    for entry in read_json(source)["entries"]:
        if entry["path"].endswith(".safetensors"):
            verify(folder / entry["path"], entry["lfs"]["oid"])
    return sha(source)


def assess(stock, merge, masks):
    if stock.keys() != merge.keys():
        raise ValueError("Nonmatching stock tensor inventories")
    total, subset, displacements, stock_energy = 0., 0., 0, 0.
    layers = []
    gain_matches = 0
    for layer, selected in enumerate(masks):
        k = f"model.layers.{layer}.mlp.down_proj.weight"
        a, b = (files[k].get_tensor(k).float() for files in (stock, merge))
        diff = (b - a).square()
        all_down = diff.sum(dtype=torch.float64).item()
        picked = diff[:, selected].sum(dtype=torch.float64).item()
        total += all_down
        subset += picked
        displacements += (a != b).count_nonzero().item()
        stock_energy += a.square().sum(dtype=torch.float64).item()
        layers.append({"layer": layer + 1, "all_down_delta_square": all_down,
                       "inside_attenuation_mask_delta_square": picked})
        for kind in ("q", "k"):
            name = f"model.layers.{layer}.self_attn.{kind}_norm.weight"
            gain_matches += int(torch.equal(stock[name].get_tensor(name), merge[name].get_tensor(name)))
    return {"down_delta_square": total, "inside_attenuation_mask_delta_square": subset,
            "fraction_inside_mask": subset / total, "down_coefficients_changed": displacements,
            "relative_down_frobenius": (total / stock_energy) ** 0.5, "identical_gain_tensors": gain_matches,
            "gain_tensor_count": 2 * len(masks), "layers": layers}


def run():
    plan = study.freeze()
    parent = Path(plan["parent"])
    old = native.PARENTS["lift_legacy"]
    verify(parent / "model.safetensors", plan["parent_weights"])
    native.check_parent(old, old / "fusion.json")
    choices = [r["removed"] for r in read_json(native.MASKS)["ffn"]]
    previous = read_json(study.parent_formal.donor.LOCK)["primary_sweep"]["coordinates"]
    if any(set(a) != set(b) for a, b in zip(choices, previous, strict=True)):
        raise ValueError("Donor construction and attenuation have different protected FFN coordinates")
    scores = {}
    inputs = {}
    for role, teacher, anchor in (("legacy", "olmo-code", old), ("code31", "olmo-code31", parent)):
        folder = Path("data/models") / teacher
        inputs[role] = {"original_source_sha256": verify_code(folder), "merge": str(anchor)}
        with ExitStack() as stack:
            a, b = (tensors(stack, x) for x in (folder, anchor))
            scores[role] = assess(a, b, choices)
    if scores["code31"]["inside_attenuation_mask_delta_square"] != 0 or scores["code31"]["identical_gain_tensors"] != 64:
        raise ValueError("The current donor unexpectedly touches the attenuation coordinates")
    result = {"protocol_sha256": sha(study.LOCK), "script_sha256": sha(Path(__file__)),
              "masks_sha256": sha(native.MASKS), "inputs": inputs, "scores": scores, "calibration_tokens": 0}
    write_json(study.REPORT / "donor_support_audit.json", result)
    print({name: {k: v for k, v in s.items() if k != "layers"} for name, s in scores.items()}, flush=True)


if __name__ == "__main__":
    run()
