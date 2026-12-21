"""Recover physical in-subspace and protected-readout energy from the cold BF16 matrices."""

from pathlib import Path

import torch
from safetensors import safe_open

from scripts import eval_olmo31_numeric_body_recheck as study
from scripts.ifeval_run import sha, verify, write_json


def physical_tensor(spec, key):
    root = Path(spec["path"])
    mapping = study.READ(root / study.INDEX)["weight_map"]
    shard = root / mapping[key]
    verify(shard, spec["shards"][shard.name])
    with safe_open(shard, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


@torch.no_grad()
def audit():
    torch.set_num_threads(8)
    p = study.freeze()
    models = study.sources(p)
    _, _, a = study.reader(models[study.ANCHOR])
    space, basis_facts = study.vector_space(a, p, torch.device("cpu"))
    gain = a[study.FINAL_NORM].double() * a[study.POST_NORM].double()
    average = (a[study.HEAD][list(p["numeric_ids"].values())].double() * gain).mean(0)
    guard = torch.cat((a[study.HEAD][p["guard_ids"]].double() * gain, average[None]))
    guard /= guard.norm(dim=1, keepdim=True)
    anchor = a[study.KEY].double()
    delta = physical_tensor(models[study.DONOR], study.KEY).double() - anchor
    ideal = space @ (space.T @ delta)
    evidence = {}
    for role, update in (
        ("full_donor_delta", delta),
        ("ideal_projection", ideal),
        (study.FORWARD, physical_tensor(models[study.FORWARD], study.KEY).double() - anchor),
        (study.REVERSE, physical_tensor(models[study.REVERSE], study.KEY).double() - anchor),
    ):
        energy = update.square().sum()
        components = space.T @ update
        evidence[role] = {
            "total_weight_change_squared_energy": float(energy),
            "weight_change_in_numeric_span_energy_fraction": float(components.square().sum() / energy),
            "normalized_guard_output_squared_energies": (guard @ update).square().sum(dim=1).tolist(),
        }
    refs = {str(path): sha(path) for path in (study.LOCK, study.BUILD)}
    out = {"pins": refs, "scorer_sha256": sha(Path(__file__)), "guard_ids": [*p["guard_ids"], "numeric_centroid"],
           "boundary": "Direct gain-weighted linear score geometry, without normalization derivatives or native states.",
           "reconstructed_basis": basis_facts, "recomputed_physical_geometry": evidence}
    write_json(study.REPORT / "geometry_audit.json", out)
    print(evidence, flush=True)


if __name__ == "__main__":
    audit()
