"""Fuse the actual value/output operators of two OLMo3 sources at fixed rank."""

import argparse
import json
import math
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from scripts.ifeval_run import sha, write_json
from scripts.olmo3_think_row_transport import LOCK as SOURCE_LOCK
from scripts.olmo3_think_row_transport import REPORT as SOURCE_REPORT
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = SOURCE_REPORT.parent / "coupled_ov_fusion"
WORK = Path("/tmp/dry_disutil_20261218/olmo3_think_complementarity/coupled_ov_fusion")
ALIAS_RECEIPT = SOURCE_REPORT / "anchor_alias_rows" / "interpolate_75.json"
ALPHA = 0.75
ROLES = ("product", "gauge")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def transpose(matrix):
    return matrix.transpose(-2, -1)


def norm(matrix):
    return torch.linalg.matrix_norm(matrix)[..., None, None]


def aligned(output, value, reference_output, reference_value, balance):
    """Pick a shared, function-preserving gauge closest to the reference directions."""
    no, nv = norm(output), norm(value)
    nref_o, nref_v = norm(reference_output), norm(reference_value)
    scale = ((nref_v / nv) / (nref_o / no)).sqrt() if balance else 1.0
    cross = (transpose(reference_output) @ output) / (nref_o * no)
    cross += (reference_value @ transpose(value)) / (nref_v * nv)
    u, _, vh = torch.linalg.svd(cross, full_matrices=False)
    rotation = u @ vh
    return (output @ transpose(rotation)) / scale, (rotation @ value) * scale


def refine_gauge(output, value, reference_output, reference_value):
    """Reduce writeback movement by a product-preserving invertible change of basis."""
    out_scale = norm(reference_output).square()
    val_scale = norm(reference_value).square()
    identity = torch.eye(value.shape[-2], dtype=value.dtype, device=value.device)
    for _ in range(3):
        # Model the gauge as I + E. The first-order joint fit solves A E + E B = C.
        a = (transpose(output) @ output) / out_scale
        b = (value @ transpose(value)) / val_scale
        c = (transpose(output) @ (output - reference_output)) / out_scale
        c += ((reference_value - value) @ transpose(value)) / val_scale
        da, ua = torch.linalg.eigh(a)
        db, ub = torch.linalg.eigh(b)
        denominator = da.unsqueeze(-1) + db.unsqueeze(-2)
        step = ua @ ((transpose(ua) @ c @ ub) / denominator.clamp_min(torch.finfo(value.dtype).eps)) @ transpose(ub)
        best_cost = norm(output - reference_output).square() / out_scale
        best_cost += norm(value - reference_value).square() / val_scale
        best_o, best_v = output, value
        for dose in (1, 0.5):
            gauge = identity + dose * step
            new_t, info = torch.linalg.solve_ex(transpose(gauge), transpose(output))
            new_o, new_v = transpose(new_t), gauge @ value
            cost = norm(new_o - reference_output).square() / out_scale
            cost += norm(new_v - reference_value).square() / val_scale
            good = (info[..., None, None] == 0) & (cost < best_cost)
            best_cost = torch.where(good, cost, best_cost)
            best_o = torch.where(good, new_o, best_o)
            best_v = torch.where(good, new_v, best_v)
        output, value = best_o, best_v
    return output, value


def rank_product(left, right, dim):
    """Return balanced rank-d factors and the squared norm of the discarded tail."""
    ql, rl = torch.linalg.qr(left)
    qr, rr = torch.linalg.qr(transpose(right))
    u, s, vh = torch.linalg.svd(rl @ transpose(rr), full_matrices=False)
    scale = s[..., :dim].sqrt()
    output = (ql @ u[..., :dim]) * scale.unsqueeze(-2)
    value = scale.unsqueeze(-1) * (vh[..., :dim, :] @ transpose(qr))
    return output, value, s[..., dim:].square().sum(dim=-1), s.square().sum(dim=-1)


def operator_residual(left, right, output, value):
    """Compute a full product residual without forming a hidden-by-hidden matrix."""
    out = torch.cat((left, output), dim=-1).double()
    val = torch.cat((right, -value), dim=-2).double()
    return ((transpose(out) @ out) * (val @ transpose(val))).sum(dim=(-2, -1)).clamp_min(0)


def merge_group_outputs(anchor, think, plain, alpha=ALPHA):
    ao, av = anchor
    to, tv = think
    po, pv = plain
    left = torch.cat((ao * math.sqrt(1 - alpha), to * math.sqrt(alpha)), dim=-1)
    right = torch.cat((av * math.sqrt(1 - alpha), tv * math.sqrt(alpha)), dim=-2)
    output, value, floor, energy = rank_product(left, right, dim=pv.shape[-2])
    output, value = aligned(output, value, po, pv, balance=True)
    orthogonal = (output.bfloat16().float(), value.bfloat16().float())
    output, value = refine_gauge(output, value, po, pv)
    gauge_output, gauge_value = aligned(to, tv, ao, av, balance=False)
    physical = {
        "product": (output.bfloat16(), value.bfloat16()),
        "gauge": (torch.lerp(ao, gauge_output, alpha).bfloat16(), torch.lerp(av, gauge_value, alpha).bfloat16()),
    }
    exact = {role: (o.float(), v.float()) for role, (o, v) in physical.items()}
    exact.update({"plain": plain, "product_orthogonal": orthogonal})
    residuals = {role: operator_residual(left, right, o, v) for role, (o, v) in exact.items()}
    distance = {role: norm(o - po).square() + norm(v - pv).square() for role, (o, v) in exact.items()}
    metrics = {"energy": energy, "rank_floor": floor}
    metrics.update({f"{role}_residual": r for role, r in residuals.items()})
    metrics.update({f"{role}_weight_distance": d.flatten() for role, d in distance.items() if role != "plain"})
    return physical, metrics


def pack(output, value, kv, fanout, dim):
    hidden = output.shape[0]
    output = output.reshape(hidden, kv, fanout, dim).permute(1, 2, 0, 3).reshape(kv, -1, dim)
    return output, value.reshape(kv, dim, hidden)


def unpack(output, value, kv, fanout, dim):
    hidden = value.shape[-1]
    output = output.reshape(kv, fanout, hidden, dim).permute(2, 0, 1, 3).reshape(hidden, -1)
    return output.contiguous(), value.reshape(kv * dim, hidden).contiguous()


def freeze():
    path = REPORT / "construction_protocol.json"
    previous = read(SOURCE_LOCK)
    base = read(ALIAS_RECEIPT)
    artifacts = {"plain": base["model"], **{r: previous["sources"][r] for r in ("anchor", "think")}}
    files = [Path(__file__), SOURCE_LOCK, ALIAS_RECEIPT]
    structure = ("hidden_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers", "head_dim")
    configs = {}
    for role, spec in artifacts.items():
        config = Path(spec["path"]) / "config.json"
        files.append(config)
        data = read(config)
        configs[role] = {k: data.get(k) for k in structure}
        if data["attention_bias"]:
            raise ValueError(f"{role} uses an attention bias")
    if any(config != configs["plain"] for config in configs.values()):
        raise ValueError("The three attention shapes differ")
    record = {"pins": {str(f): sha(f) for f in files}, "sources": artifacts, "alpha": ALPHA,
              "parameters": base["parameters"], "attention_axes": configs["plain"], "variants": list(ROLES),
              "inputs": "Native unmodified Think and fixed math anchor weights only. Interpolate75 supplies "
                        "all non-OV tensors and the latent gauge reference. No prompts, activations or feedback.",
              "product_gauge": "Match parent with a norm-balanced orthogonal gauge followed by three local "
                               "Sylvester steps with full and half trials, each retaining exact operator "
                               "identity before BF16 casting. Report the original orthogonal gauge as a "
                               "weight-space diagnostic."}
    REPORT.mkdir(exist_ok=True, parents=True)
    if path.is_file():
        if read(path) != record:
            raise ValueError("Construction protocol changed")
    else:
        write_json(path, record)
    return record, sha(path)


def sum_metrics(metrics):
    return {key: sum(item[key] for item in metrics) for key in metrics[0]}


def construct(device):
    plan, protocol_sha = freeze()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    axes = plan["attention_axes"]
    heads, kv, hidden = axes["num_attention_heads"], axes["num_key_value_heads"], axes["hidden_size"]
    dim, fanout = axes["head_dim"] or hidden // heads, heads // kv
    if heads % kv:
        raise ValueError("GQA must divide query heads among value groups evenly")
    destinations = {role: WORK / role for role in ROLES}
    for dest in destinations.values():
        dest.mkdir(parents=True, exist_ok=True)
        for entry in Path(plan["sources"]["plain"]["path"]).iterdir():
            if entry.is_file() and entry.suffix != ".safetensors":
                shutil.copy2(entry, dest / entry.name)

    names = [(f"model.layers.{i}.self_attn.o_proj.weight", f"model.layers.{i}.self_attn.v_proj.weight")
             for i in range(axes["num_hidden_layers"])]
    print("verify source BF16 checkpoints", flush=True)
    replacements = {role: {} for role in ROLES}
    layers = []
    with ExitStack() as stack:
        sources = {role: Checkpoint(stack, spec) for role, spec in plan["sources"].items()}
        plain = sources["plain"]
        if any(set(m.index) != set(plain.index) for m in sources.values()):
            raise ValueError("Native checkpoint key sets differ")
        for layer, (o_key, v_key) in enumerate(names):
            factors = {}
            for role, source in sources.items():
                output, value = source.tensor(o_key), source.tensor(v_key)
                if output.shape != (hidden, heads * dim) or value.shape != (kv * dim, hidden):
                    raise ValueError(f"Unexpected OV tensors at {layer}/{role}")
                factors[role] = pack(output.to(device, torch.float32), value.to(device, torch.float32), kv, fanout, dim)
            updated, group_metrics = merge_group_outputs(factors["anchor"], factors["think"], factors["plain"])
            if not torch.all(group_metrics["energy"] > 0):
                raise ValueError(f"Degenerate value/output operator at layer {layer}")
            metrics = {key: group.sum().item() for key, group in group_metrics.items()}
            groups = {key: group.tolist() for key, group in group_metrics.items()}
            layers.append(metrics | {"groups": groups, "layer": layer})
            for role, (output, value) in updated.items():
                output, value = unpack(output, value, kv, fanout, dim)
                replacements[role][o_key] = output.cpu()
                replacements[role][v_key] = value.cpu()
            print("layer", layer, {r: metrics[f"{r}_residual"] / metrics["energy"]
                                   for r in ("plain", *ROLES)}, flush=True)

        shard_receipts = {role: {} for role in ROLES}
        changed = {role: [] for role in ROLES}
        exact = {role: [] for role in ROLES}
        parameters = 0
        for shard in sorted(plain.files):
            originals = {key: plain.tensor(key) for key, location in plain.index.items() if location == shard}
            parameters += sum(t.numel() for t in originals.values())
            for role, dest in destinations.items():
                tensors = originals | {key: replacements[role][key] for key in originals if key in replacements[role]}
                temporary = dest / (shard + ".creating")
                save_file(tensors, str(temporary), metadata={"format": "pt"})
                with safe_open(temporary, framework="pt", device="cpu") as exported:
                    for key, tensor in originals.items():
                        actual = exported.get_tensor(key)
                        if actual.dtype != tensor.dtype or actual.shape != tensor.shape:
                            raise ValueError(f"Physical shape or dtype changed: {role}/{key}")
                        if torch.equal(actual.view(torch.int16), tensor.view(torch.int16)):
                            exact[role].append(key)
                        elif key in replacements[role] and torch.equal(actual, replacements[role][key]):
                            changed[role].append(key)
                        else:
                            raise ValueError(f"Unregistered byte changes: {role}/{key}")
                final = dest / shard
                temporary.replace(final)
                shard_receipts[role][shard] = sha(final)
                print("physical shard", role, final, flush=True)

    if parameters != plan["parameters"]:
        raise ValueError("BF16 checkpoint parameter count changed")
    totals = sum_metrics([{k: v for k, v in layer.items() if k not in ("layer", "groups")} for layer in layers])
    for role, dest in destinations.items():
        other = set(plain.index) - set(replacements[role])
        if not other.issubset(exact[role]):
            raise ValueError(f"Non-OV weight changed for {role}")
        write_json(REPORT / f"{role}.json", {
            "protocol_sha256": protocol_sha, "parameters": parameters, "tensors": len(plain.index),
            "safetensors_bytes": sum((dest / s).stat().st_size for s in shard_receipts[role]),
            "model": {"path": str(dest), "shards": shard_receipts[role]},
            "modified": sorted(changed[role]), "bitwise_equal": sorted(exact[role]),
        })
    write_json(REPORT / "operator_statistics.json", {"protocol_sha256": protocol_sha, "totals": totals,
                                                     "layers": layers})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    with torch.inference_mode():
        construct(parser.parse_args().device)
