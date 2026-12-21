"""Improve a fixed multilingual FFN budget with bounded, joint channel exchanges."""

import argparse
import gc
import shutil
import tempfile
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_head_transport import read_json
from olmo_bpe_vocab_body_exchange import folded_down, training_batches, verify_structure, write_fold
from olmo_bpe_weight_trim import source_plan
from safetensors.torch import save_file
from torch.nn import functional

from drydistill.bpe_visibility import VisibleBPE
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def probe_error(activation, original, keep, norm, truth):
    down = original.index_select(1, keep)
    after = norm(functional.linear(activation.index_select(-1, keep), down)).float()
    return (truth - after).square().sum((-2, -1)) / truth.square().sum((-2, -1)).clamp_min(1e-30)


def revise(activation, layer, current, fit_rows, fit_groups, probe_rows, names, settings):
    current = current.to(activation.device)
    dimension = activation.shape[-1]
    retained = torch.ones(dimension, device=activation.device, dtype=torch.bool)
    retained[current] = False
    deleted = retained.nonzero().flatten()
    swaps = len(deleted) // settings["max_swap_divisor"]
    if not swaps:
        return current, {"swapped": 0, "proposed": 0}
    norm = layer.post_feedforward_layernorm
    down = layer.mlp.down_proj.weight
    f = activation[fit_rows]
    response = functional.linear(f, down).float()
    precision = (response.square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt()
    scaled = f.float() * precision
    weighted_output = down.float() * norm.weight.float()[:, None]
    output_energy = weighted_output.square().sum(0)
    sequence_weight = norm(response.to(f.dtype)).float().square().sum((-2, -1))
    grouped = []
    for subset in fit_groups:
        grouped.append(scaled[subset].square().sum((0, 1)) / sequence_weight[subset].sum().clamp_min(1e-30))
    shortlist_cost = torch.stack(grouped).amax(dim=0) * output_energy
    shortlist = current[shortlist_cost[current].argsort(stable=True)[:settings["shortlist_factor"] * swaps]]
    physical = torch.cat((deleted, shortlist))
    projected = weighted_output[:, physical]
    directions = projected.T @ projected
    features = scaled.index_select(-1, physical)
    interaction = []
    for subset in fit_groups:
        a = features[subset].flatten(0, 1)
        interaction.append((a.T @ a) * directions / sequence_weight[subset].sum().clamp_min(1e-30))
    gram = torch.stack(interaction).double()
    k = len(deleted)
    dropped = torch.arange(len(physical), device=activation.device) < k
    active_recover = torch.arange(k, device=activation.device)
    active_delete = torch.arange(k, len(physical), device=activation.device)
    reference = gram[:, :k, :k].sum((1, 2)).clamp_min(1e-16)
    current_energy = reference.clone()
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    for _ in range(swaps):
        cross = gram[:, dropped].sum(1)
        r, d = active_recover, active_delete
        trial = (current_energy[:, None, None] + 2 * (cross[:, d, None] - cross[:, None, r])
                 + diagonal[:, d, None] + diagonal[:, None, r] - 2 * gram[:, d[:, None], r[None, :]])
        ratios = trial / reference[:, None, None]
        objective = ratios.amax(0) + ratios.mean(0) / 2
        current_ratio = current_energy / reference
        index = int(objective.argmin())
        if objective.flatten()[index] + 1e-8 >= current_ratio.max() + current_ratio.mean() / 2:
            break
        i, j = divmod(index, len(r))
        dropped[d[i]], dropped[r[j]] = True, False
        current_energy = trial[:, i, j]
        active_delete = d[d != d[i]]
        active_recover = r[r != r[j]]
    proposed = k - int(dropped[:k].sum())
    if not proposed:
        return current, {"swapped": 0, "proposed": 0}
    revised = torch.ones(dimension, dtype=torch.bool, device=activation.device)
    revised[physical[dropped]] = False
    revised = revised.nonzero().flatten()
    held = activation[probe_rows]
    truth = norm(functional.linear(held, down)).float()
    before = probe_error(held, down, current, norm, truth)
    after = probe_error(held, down, revised, norm, truth)
    accept = bool(after.mean() < before.mean() and (after <= before * settings["swap_probe_ratio"] + 1e-12).all())
    return revised if accept else current, {"swapped": proposed if accept else 0, "proposed": proposed,
            "fit_gram_ratio": dict(zip(names, (current_energy / reference).tolist(), strict=True)),
            "probe_before": dict(zip(names, before.tolist(), strict=True)),
            "probe_after_proposal": dict(zip(names, after.tolist(), strict=True))}


@torch.inference_mode()
def run_hooks(net, positions, roles, masks, plan, previous):
    device = net.device
    fit_ids = [i for i, (_, kind) in enumerate(roles) if kind == "fit"]
    probe_ids = [i for i, (_, kind) in enumerate(roles) if kind == "probe"]
    names = [roles[i][0] for i in probe_ids]
    group = [[j for j, i in enumerate(fit_ids) if roles[i][0] == name] for name in names]
    fit = torch.tensor(fit_ids, device=device)
    probe = torch.tensor(probe_ids, device=device)
    updates, physical, reports, hooks = {}, {}, [], []
    for i, (layer, current) in enumerate(zip(net.model.layers, masks, strict=True)):
        def hook(module, args, block=layer, original=current, index=i):
            if len(reports) != index:
                raise ValueError("The full-width captures did not run in order")
            features = args[0]
            selected, evidence = revise(features, block, original, fit, group, probe, names, plan)
            repaired, record = folded_down(features, block, selected, fit, probe, names, previous)
            prefix = f"model.layers.{index}.mlp."
            if evidence["swapped"]:
                for name, dimension in (("gate", 0), ("up", 0), ("down", 1)):
                    tensor = getattr(block.mlp, name + "_proj").weight
                    physical[prefix + f"{name}_proj.weight"] = tensor.index_select(dimension, selected).cpu()
            if repaired is not None:
                updates[prefix + "down_proj.weight"] = repaired
            reports.append({"layer": index, "channel_swap": evidence, "residual_fold": record})

        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(hook))
    try:
        with olmo_layer_rope(net):
            net.model(input_ids=torch.tensor(positions, device=device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return physical, updates, reports


def write_slice(anchor, output, physical, record):
    with tempfile.TemporaryDirectory(prefix=".channel-swap-", dir=output.parent) as scratch:
        staged = Path(scratch) / output.name
        staged.mkdir()
        for name in ("config.json", "generation_config.json", "merge_graph.json", "visibility.json"):
            shutil.copyfile(anchor / name, staged / name)
        checkpoint = staged / "model.safetensors"
        save_file(physical, checkpoint, metadata={"format": "pt"})
        digest = file_hash(checkpoint)
        dump(staged / "mapping.json", read_json(anchor / "mapping.json") | record | {"model_sha256": digest})
        staged.rename(output)
        return digest


@torch.inference_mode()
def export(path, device):
    started = time.perf_counter()
    plan = source_plan(path)
    previous = read_json(Path(plan["previous_construction"]))
    old_base = Path(previous["body"])
    old_narrow = Path(previous["narrow"])
    old_checkpoint = Path(previous["direct"])
    sliced = Path(plan["sliced_output"])
    folded = Path(plan["output"])
    if sliced.exists() or folded.exists():
        raise FileExistsError("The registered output already exists")
    if any(file_hash(folder / "model.safetensors") != plan["source_weights"][key]
           for key, folder in (("full", old_base), ("narrow", old_narrow), ("direct", old_checkpoint))):
        raise ValueError("The actual frozen parent changed")
    config = read_json(old_base / "config.json")
    narrow_cfg = read_json(old_narrow / "config.json")
    full_state = read_weights(old_base)
    narrow_state = read_weights(old_narrow)
    masks, _ = verify_structure(full_state, narrow_state, config, narrow_cfg)
    del full_state
    tokenizer = VisibleBPE.from_pretrained(old_checkpoint)
    positions, roles, witness = training_batches(previous, tokenizer)
    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(old_base, device)
    physical, updates, details = run_hooks(net, positions, roles, masks, plan, previous)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    revised = narrow_state | physical
    mapping = read_json(old_checkpoint / "mapping.json")
    vocabulary = mapping["student_to_teacher_ids"]
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        revised[name] = revised[name].index_select(0, torch.tensor(vocabulary)).contiguous()
    if sum(t.numel() for t in revised.values()) != mapping["parameters"]:
        raise ValueError("The same-width swap must keep the physical budget")
    fingerprint = file_hash(path)
    record = {"parameters": mapping["parameters"], "original_parameters": mapping["original_parameters"],
              "plan_sha256": fingerprint, "arm": "channel_swap", "calibration_positions": previous["new_positions"],
              "backward_steps": 0, "forward_passes": 1}
    digest = write_slice(old_checkpoint, sliced, revised, record)
    fitted = write_fold(sliced, folded, updates, revised, fingerprint)
    dump(path.parent / "construction.json", {**record, "sliced_model_sha256": digest, "folded_model_sha256": fitted,
         "swapped_channels": sum(d["channel_swap"]["swapped"] for d in details), "layers": details,
         "edited_down_tensors": len(updates), "training_receipts": witness, "seconds": time.perf_counter() - started})
    print(digest, fitted, sum(d["channel_swap"]["swapped"] for d in details), "effective swaps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    export(args.plan, args.device)
