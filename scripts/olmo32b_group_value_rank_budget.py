"""Allocate the same physical grouped-value budget with a post-attention RMS proxy."""

import argparse
import fcntl
import gc
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import export_olmo32b_quartet_standalone as release
import numpy as np
import olmo32b_group_value_metric as base
import torch
from safetensors.torch import load_file, save_file
from score_olmo32b_gqa_frontier import compare
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

ROLES = ("postnorm_fixed", "postnorm_allocated")
OPTIONS = (128, 120, 112, 104, 96)
STRIDE = 8
EXPOSURE_WEIGHT = 0.5
HISTORICAL_112_SOURCE = "5d0009cefb680478c7666763fe695d8b0e46431ee582e8ec87f1ff1aaa6b9e60"


def report_path(rank):
    return base.REPORT / ("postnorm_rank_budget" if rank == base.RANK else f"postnorm_rank_budget_{rank}")


def freeze(devices, rank, report):
    original = base.REPORT / "protocol.json"
    old = release.read(original)
    groups = len(old["local_zero_based_layers"]) * base.VALUE_HEADS
    coordinates = groups * (base.HEAD_DIM - rank)
    parameters_per_axis, remainder = divmod(old["extra_removed_parameters"], groups * (base.HEAD_DIM - base.RANK))
    if remainder:
        raise ValueError("Expected constant physical V/O cost per axis")
    plan = {"parent_protocol_sha256": sha256(original), "devices": [str(x) for x in devices],
            "source_files_sha256": {str(x): sha256(x) for x in (Path(__file__), Path(base.__file__))},
            "rank_options": OPTIONS, "stride": STRIDE, "max_document_weight": EXPOSURE_WEIGHT,
            "calibration": old["calibration"],
            "same_physical_parameters": old["parent_parameters"] - coordinates * parameters_per_axis,
            "paid_value_coordinates": coordinates,
            "roles": ROLES,
            "method": "Collect document-level attended-head moments after dividing by the actual native attention "
                      "branch RMS. Include the RMS affine gain in each output metric. Use the same oblique basis "
                      f"per group for the fixed-{rank} role and the budgeted role. Allocate nested rank tails by "
                      "dynamic programming at the same total 8-axis block count. For each tail axis use mean "
                      "document loss plus half of its maximum, then sum over the nested suffix. Ignore the "
                      "normalization rank-one term and cross-output terms for this static allocation proxy.",
            "gate": "Same 2K development and 2K/8K gates, frozen original teacher rows. Compare both physical "
                    "roles by document, including equal structure and no extra weight count."}
    if rank != base.RANK:
        plan["fixed_rank"] = rank
        plan["pressure_tier_result_sha256"] = sha256(report_path(base.RANK) / "result.json")
        plan["budget_choice"] = "Remove half as many V/O coordinates as the failed mean-112 development tier."
    report.mkdir(exist_ok=True)
    lock = report / "protocol.json"
    if lock.exists():
        archived = release.read(lock)
        expected = plan | {"roles": list(ROLES), "rank_options": list(OPTIONS)}
        runner = str(Path(__file__))
        if rank == base.RANK and archived["source_files_sha256"].get(runner) == HISTORICAL_112_SOURCE:
            # The historical runner used the same allocation, fixed rank and artifact destinations.
            expected["source_files_sha256"][runner] = HISTORICAL_112_SOURCE
        if archived != expected:
            raise ValueError("The frozen equal-budget value allocation changed")
    else:
        save(lock, plan)
    return old, plan


def allocate(costs, paid):
    """Choose a suffix independently in each group, with an exact total block count."""
    if not 0 <= paid <= len(costs) * (len(OPTIONS) - 1):
        raise ValueError("Unreachable value rank budget")
    total = np.full(paid + 1, np.inf)
    total[0] = 0
    parents = np.full((len(costs), paid + 1), -1, dtype=np.int8)
    for i, values in enumerate(costs):
        updated = np.full_like(total, np.inf)
        for steps, cost in enumerate(values):
            if steps > paid:
                break
            option = total[:paid + 1 - steps] + cost
            block = updated[steps:]
            improved = option < block
            block[improved] = option[improved]
            parents[i, steps:][improved] = steps
        total = updated
    chosen, remaining = [], paid
    for i in reversed(range(len(costs))):
        step = int(parents[i, remaining])
        if step < 0:
            raise ValueError("The optimizer failed the exact global rank budget")
        chosen.append(OPTIONS[step])
        remaining -= step
    return chosen[::-1], float(total[paid])


def collect_document_cov(model, plan, device):
    collected = {i: [] for i in plan["local_zero_based_layers"]}
    inputs = {}
    with ExitStack() as hooks:
        def remember(i, _module, args):
            inputs[i] = args[0]

        def weighted(i, norm, args):
            x = inputs.pop(i)
            radius = (args[0].float().square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt()
            per_head = base.covariances(x.float() * radius, base.VALUE_HEADS * base.QUERIES_PER_VALUE)
            shape = (base.VALUE_HEADS, base.QUERIES_PER_VALUE, base.HEAD_DIM, base.HEAD_DIM)
            collected[i].append(per_head.view(shape).mean(1))

        for i in collected:
            layer = model.model.layers[i]
            hooks.callback(layer.self_attn.o_proj.register_forward_pre_hook(partial(remember, i)).remove)
            hooks.callback(layer.post_attention_layernorm.register_forward_pre_hook(partial(weighted, i)).remove)
        for ids in plan["calibration"]["frozen_input_tokens"]:
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
            if inputs:
                raise ValueError("The actual O-output and post-normalization hooks did not pair")
    return collected


def basis_and_risk(covs, metric):
    avg = covs.mean(0)
    values, vectors = torch.linalg.eigh(avg)
    ridge = base.RTOL * avg.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-12)
    scales = (values.clamp_min(0) + ridge[..., None]).sqrt()
    root = (vectors * scales.unsqueeze(-2)) @ vectors.mT
    inverse = (vectors / scales.unsqueeze(-2)) @ vectors.mT
    contribution = root @ metric @ root
    energy, directions = torch.linalg.eigh((contribution + contribution.mT) * 0.5)
    directions = base.fixed_sign(directions.flip(-1))
    encode = directions.mT @ inverse
    decode = root @ directions
    per_document = (encode[None] @ covs @ encode.mT[None]).diagonal(dim1=-1, dim2=-2).clamp_min(0)
    per_document = per_document * energy.flip(-1)[None].clamp_min(0)
    risk = per_document.mean(0) + EXPOSURE_WEIGHT * per_document.amax(0)
    return encode, decode, risk


def original_vo(model, i):
    layer = model.model.layers[i]
    attn = layer.self_attn
    heads = base.VALUE_HEADS
    width = base.HEAD_DIM
    value = attn.v_proj.weight.view(heads, width, -1).double()
    output = attn.o_proj.weight.view(-1, heads, base.QUERIES_PER_VALUE, width).permute(1, 2, 0, 3).double()
    return layer, value, output


def export(model, plan, moment, rank, report):
    number = base.VALUE_HEADS
    layers = list(moment)
    directions, costs = {}, []
    for i in layers:
        layer, V, O = original_vo(model, i)
        weighted = O * layer.post_attention_layernorm.weight.double()[None, None, :, None]
        encode, decode, risk = basis_and_risk(torch.stack(moment[i]).to(V.device), (weighted.mT @ weighted).sum(1))
        directions[i] = encode.cpu(), decode.cpu()
        cost = torch.stack([risk[:, rank:].sum(-1) for rank in OPTIONS], dim=1).cpu().numpy()
        costs.extend(cost)
    allocated, estimated = allocate(costs, plan["paid_value_coordinates"] // STRIDE)
    fixed = float(sum(x[OPTIONS.index(rank)] for x in costs))
    ranks = {ROLES[0]: {i: [rank] * number for i in layers},
             ROLES[1]: {i: allocated[j * number:(j + 1) * number] for j, i in enumerate(layers)}}
    receipts = {}
    for role, placement in ranks.items():
        data = {}
        for i, widths in placement.items():
            _, V, O = original_vo(model, i)
            encode, decode = (d.to(V.device) for d in directions[i])
            a, b = [], []
            for j, width in enumerate(widths):
                if width == base.HEAD_DIM:
                    a.append(V[j].bfloat16().cpu())
                    b.append(O[j].transpose(0, 1).reshape(O.shape[-2], -1).bfloat16().cpu())
                else:
                    u, v = base.normalized_fold(encode[j:j + 1, :width], decode[j:j + 1, :, :width],
                                                V[j:j + 1], O[j:j + 1])
                    a.append(u[0].bfloat16().cpu())
                    b.append(v[0].transpose(0, 1).reshape(O.shape[-2], -1).bfloat16().cpu())
            prefix = f"model.layers.{i}.self_attn."
            data[prefix + "v_proj.weight"] = torch.cat(a, dim=0).contiguous()
            data[prefix + "o_proj.weight"] = torch.cat(b, dim=1).contiguous()
        target_name = role if rank == base.RANK else f"{role}_{rank}"
        target = base.OUT / f"{target_name}.safetensors"
        save_file(data, target, metadata={"format": "pt"})
        actual = load_file(target)
        if any(not weight.isfinite().all() or not weight.view(torch.uint16).equal(actual[k].view(torch.uint16))
               for k, weight in data.items()):
            raise ValueError("Budgeted factors failed the physical BF16 disk check")
        if sum(base.HEAD_DIM - w for row in placement.values() for w in row) != plan["paid_value_coordinates"]:
            raise ValueError("The ranked value candidate has a different physical budget")
        receipts[role] = {"path": str(target), "sha256": sha256(target), "widths": placement,
                          "tensors": len(actual), "student_parameters": plan["same_physical_parameters"]}
    save(report / "construction.json", {"roles": receipts, "allocated_surrogate_loss": estimated,
                                        "fixed_surrogate_loss": fixed})
    return receipts


@contextmanager
def installed(model, receipt):
    path = Path(receipt["path"])
    if sha256(path) != receipt["sha256"]:
        raise ValueError("A budgeted compact value tensor changed")
    data = load_file(path)
    with ExitStack() as scopes:
        for i, widths in receipt["widths"].items():
            attn = model.model.layers[i].self_attn
            device = attn.v_proj.weight.device
            query_widths = [width for width in widths for _ in range(base.QUERIES_PER_VALUE)]
            v = base.CompactValues(attn.v_proj.in_features, widths, base.HEAD_DIM,
                                   device=device, dtype=torch.bfloat16)
            o = base.CompactOutput(attn.o_proj.out_features, query_widths, base.HEAD_DIM,
                                   device=device, dtype=torch.bfloat16)
            for name, module in (("v_proj", v), ("o_proj", o)):
                module.weight.copy_(data.pop(f"model.layers.{i}.self_attn.{name}.weight"))
                module.keep = module.keep.to(device)
                scopes.enter_context(patch.object(attn, name, module.eval()))
        if data or sum(p.numel() for p in model.parameters()) != receipt["student_parameters"]:
            raise ValueError("Expected the exact common physical parameter count")
        yield


@torch.inference_mode()
def run(devices, rank):
    report = report_path(rank)
    parent, plan = freeze(devices, rank, report)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, [str(d) for d in devices], split_at=32)
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    results = {}
    with olmo_layer_rope(model):
        started = monotonic()
        moment = collect_document_cov(model, parent, devices[0])
        receipts = export(model, plan, moment, rank, report)
        del moment
        gc.collect()
        save(report / "construction_seconds.json", {"calibrate_and_export": monotonic() - started})
        for role in ROLES:
            with patch.object(base, "REPORT", report), installed(model, receipts[role]):
                dev = base.evaluate(model, tokenizer, parent, role, "development")
                save(report / role / "development_gate.json", dev)
                admitted = all(q["passes_2pct"] for q in dev.values())
                hold = base.evaluate(model, tokenizer, parent, role, "holdout") if admitted else None
            results[role] = {"development": dev, "holdout": hold, "holds_development": admitted,
                             "holds_language_gate": hold is not None and all(v["passes_2pct"] for v in hold.values())}
            paired = {} if role == ROLES[0] else {name: compare(
                report / ROLES[0] / "development" / f"{name}.jsonl", report / role / "development" / f"{name}.jsonl")
                for name in dev}
            save(report / "result.json", {"protocol_sha256": sha256(report / "protocol.json"), "roles": results,
                                          "allocated_vs_fixed": paired})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    parser.add_argument("--mean-rank", type=int, choices=(112, 120), default=112)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    devices = [torch.device(f"cuda:{index}") for index in args.devices]
    if len(set(devices)) != 2:
        parser.error("Use two distinct CUDA devices")
    if args.freeze_only:
        freeze(devices, args.mean_rank, report_path(args.mean_rank))
    else:
        with ExitStack() as locks:
            for index in sorted(args.devices):
                lease = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(devices, args.mean_rank)
