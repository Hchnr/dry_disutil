"""Export the frozen OV head guard and a per-head BF16 dose control."""

import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.audit_olmo3_coupled_ov_head_guard import STEPS, guard, squared_distance
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_coupled_ov_fusion import REPORT, WORK, Checkpoint, pack, read, unpack

REPORT = REPORT / "guarded_fresh"
WORK = WORK / "guarded_fresh"
ARTIFACT_ROLES = ("guarded", "matched")
CONTROL_SEED = 202612206974


def matched_boundary(product, reference, wanted, seed):
    """Select only enough coordinates from the first rejected BF16 transition."""
    coefficient, low_o, low_v = guard(product, reference, wanted)
    step = (coefficient + 2 ** -STEPS).clamp_max(1)[..., None, None]
    high = [torch.lerp(p, g, step).bfloat16() for p, g in zip(reference, product, strict=True)]
    balance = wanted - squared_distance(low_o, low_v, *reference)
    low = torch.cat((low_o.flatten(1), low_v.flatten(1)), dim=1)
    high = torch.cat([x.flatten(1) for x in high], dim=1)
    zero = torch.cat([x.flatten(1) for x in reference], dim=1)
    increase = (high.float() - zero).square() - (low.float() - zero).square()
    if (increase < 0).any():
        raise ValueError("BF16 guard path must be coordinatewise monotone")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(low.shape[1], generator=generator).to(low.device)
    permitted = increase[:, order].cumsum(dim=-1, dtype=torch.float64) <= balance[:, None]
    merged = low.clone()
    merged[:, order] = torch.where(permitted, high[:, order], low[:, order])
    cutoff = low_o[0].numel()
    return merged[:, :cutoff].reshape(low_o.shape), merged[:, cutoff:].reshape(low_v.shape)


def export(device):
    prior = REPORT.parent
    guard_plan = prior / "head_guard_protocol.json"
    audit_file = prior / "head_guard_weight_audit.json"
    origin = prior / "construction_protocol.json"
    refs = {role: prior / f"{role}.json" for role in ("product", "gauge")}
    plan, audit = read(origin), read(audit_file)
    verify(guard_plan, audit["protocol_sha256"])
    for path, checksum in read(guard_plan)["pins"].items():
        verify(path, checksum)
    models = {r: read(f)["model"] for r, f in refs.items()} | {"plain": plan["sources"]["plain"]}
    protected = {role: WORK / role for role in ARTIFACT_ROLES}
    canonical = models["plain"]
    frozen = {"guard_rule": sha(guard_plan), "prior_weight_audit": sha(audit_file), "inputs": models,
              "script_sha256": sha(Path(__file__)), "matched_boundary_seed": CONTROL_SEED,
              "control": "Apply the identical physical BF16 16-step radius solver to the prior gauge-only "
                         "direction around interpolate_75, with the guarded product's actual squared writeback "
                         "as the per-head radius. Within the first rejected physical increment, choose a seeded "
                         "prefix of changed coordinates that fits the remaining radius. Keep the original gauge "
                         "endpoint when already within radius."}
    REPORT.mkdir(exist_ok=True, parents=True)
    write_json(REPORT / "export_protocol.json", frozen)
    receipt = {r: {"path": str(protected[r]), "shards": {}} for r in ARTIFACT_ROLES}
    changes = {r: set() for r in ARTIFACT_ROLES}
    estimates = {r: [] for r in ARTIFACT_ROLES}
    for root in protected.values():
        root.mkdir(exist_ok=True, parents=True)
        for source in Path(canonical["path"]).iterdir():
            if source.is_file() and source.suffix != ".safetensors":
                shutil.copy2(source, root / source.name)
    axes = plan["attention_axes"]
    heads, kv, hidden = axes["num_attention_heads"], axes["num_key_value_heads"], axes["hidden_size"]
    dim, fanout = axes["head_dim"] or hidden // heads, heads // kv
    audited = {(r["layer"], r["group"]): r for r in audit["clipped_groups"]}
    replacements = {r: {} for r in ARTIFACT_ROLES}
    with ExitStack() as stack:
        checkpoints = {r: Checkpoint(stack, s) for r, s in models.items()}
        plain = checkpoints["plain"]
        for layer in range(axes["num_hidden_layers"]):
            first = f"model.layers.{layer}.self_attn"
            keys = (f"{first}.o_proj.weight", f"{first}.v_proj.weight")
            arrays = {r: pack(*(c.tensor(k) for k in keys), kv, fanout, dim) for r, c in checkpoints.items()}
            po, pv = (x.float() for x in arrays["plain"])
            out, val = (x.clone() for x in arrays["product"])
            clipped = [k for k in range(kv) if (layer, k) in audited]
            if clipped:
                scale = torch.tensor([audited[layer, k]["coefficient"] for k in clipped], dtype=torch.float32)
                factor = scale[:, None, None]
                out[clipped] = torch.lerp(po[clipped], out[clipped].float(), factor).bfloat16()
                val[clipped] = torch.lerp(pv[clipped], val[clipped].float(), factor).bfloat16()
            target = squared_distance(out, val, po, pv)
            go, gv = arrays["gauge"]
            gauge_radius = squared_distance(go, gv, po, pv)
            if not torch.all(target <= gauge_radius):
                raise ValueError(f"Frozen guarded radius exceeded in layer {layer}")
            for k in clipped:
                if abs(target[k].item() - audited[layer, k]["after_dose"]) > 1e-9:
                    raise ValueError(f"Physical guard differs from the frozen audit in layer {layer}, group {k}")
            use_match = gauge_radius > target
            matched_o, matched_v = go.clone(), gv.clone()
            if use_match.any():
                device_values = tuple(x[use_match].float().to(device) for x in (go, gv, po, pv))
                no, nv = matched_boundary(device_values[:2], device_values[2:], target[use_match].to(device),
                                          CONTROL_SEED + layer)
                matched_o[use_match], matched_v[use_match] = no.cpu(), nv.cpu()
            actual = squared_distance(matched_o, matched_v, po, pv)
            if not torch.all(actual <= target + 1e-12):
                raise ValueError(f"Matched gauge exceeds the guarded radius at layer {layer}")
            for role, arr, dose in (("guarded", (out, val), target), ("matched", (matched_o, matched_v), actual)):
                replacements[role].update(zip(keys, unpack(*arr, kv, fanout, dim), strict=True))
                estimates[role].append(dose.tolist())
            print("guarded/matched radii", layer, target.sum().item(), actual.sum().item(), flush=True)
        total_params = 0
        for shard in sorted(plain.files):
            tensors = {key: plain.tensor(key) for key, part in plain.index.items() if part == shard}
            total_params += sum(x.numel() for x in tensors.values())
            for role, root in protected.items():
                destination = root / shard
                temporary = destination.with_suffix(".creating")
                edited = tensors | {k: replacements[role][k] for k in tensors if k in replacements[role]}
                save_file(edited, str(temporary), metadata={"format": "pt"})
                with safe_open(temporary, framework="pt", device="cpu") as physical:
                    if set(physical.keys()) != set(tensors):
                        raise ValueError(f"Tensor inventory changed in {role}/{shard}")
                    for key, orig in tensors.items():
                        new = physical.get_tensor(key)
                        if new.dtype != torch.bfloat16 or new.shape != orig.shape:
                            raise ValueError(f"Nonstandard dtype or shape at {role}/{key}")
                        if not torch.equal(new.view(torch.int16), orig.view(torch.int16)):
                            if key not in replacements[role] or not torch.equal(new, edited[key]):
                                raise ValueError(f"Unregistered edit at {role}/{key}")
                            changes[role].add(key)
                temporary.replace(destination)
                receipt[role]["shards"][shard] = sha(destination)
                print("exported and checked", role, shard, flush=True)
        if total_params != plan["parameters"]:
            raise ValueError("Checkpoint parameter count changed")
    for role, output in receipt.items():
        write_json(REPORT / f"{role}.json",
                   {"model": output, "parameters": total_params, "modified": sorted(changes[role]),
                    "exact_nonchanged": len(plain.index) - len(changes[role]),
                    "safetensors_bytes": sum((protected[role] / shard).stat().st_size for shard in output["shards"]),
                    "squared_dose": sum(map(sum, estimates[role])), "group_dose": estimates[role],
                    "protocol_sha256": sha(REPORT / "export_protocol.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    with torch.inference_mode():
        export(parser.parse_args().device)
