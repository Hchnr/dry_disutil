"""Pay for exact FFN channels with grouped value ranks at a fixed 32B budget."""

import argparse
import fcntl
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import export_olmo32b_quartet_standalone as release
import olmo32b_group_value_metric as base
import olmo32b_group_value_rank_budget as variable
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_olmo32b_gqa_frontier import compare
from score_sharded_olmo_qk import TensorShards, source_index
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope

REPORT = base.REPORT / "value_ffn_signed_exchange"
ARTIFACTS = base.OUT / "value_ffn_signed_exchange"
ROLES = ("native_label_vjp", "native_branch_rms")
SIDE = ("gate", "up", "down")
TILE, MAX_LAYER, CHANNELS = 16, 256, 6144
DEVICE_SPLIT = 32


def freeze(devices):
    parent_path = base.REPORT / "protocol.json"
    pressure = variable.report_path(112) / "construction.json"
    control = variable.report_path(120) / "result.json"
    mask = release.DEFAULT_PACKAGE.parent / "mask.safetensors"
    pressure_receipt = release.read(pressure)["roles"]["postnorm_allocated"]
    control_result = release.read(control)["roles"]["postnorm_allocated"]
    target = release.read(variable.report_path(120) / "protocol.json")["same_physical_parameters"]
    config = release.read(release.DEFAULT_PACKAGE / "config.json")
    if target - pressure_receipt["student_parameters"] != 3 * config["hidden_size"] * CHANNELS:
        raise ValueError("V/O payment must fund precisely the fixed number of exact FFN channels")
    if release.read(release.LANGUAGE / "construction.json")["mask_sha256"] != sha256(mask):
        raise ValueError("The student FFN mask is no longer the measured quartet mask")
    original_scores = {}
    for name, record in control_result["development"].items():
        file = control.parent / "postnorm_allocated/development" / f"{name}.jsonl"
        if sha256(file) != record["scores_sha256"]:
            raise ValueError("The equal-budget all-V/O control scores changed")
        original_scores[name] = str(file)
    pins = (parent_path, pressure, control, mask, release.DEFAULT_PACKAGE / "standalone.json",
            release.SOURCE / "source.json", release.SOURCE / "model.safetensors.index.json")
    plan = {"devices": [str(d) for d in devices], "layer_split": DEVICE_SPLIT,
            "inputs_sha256": {str(p): sha256(p) for p in pins}, "mask": str(mask),
            "value_receipt": pressure_receipt, "native_vjp_roles": list(ROLES),
            "common_parameters": target, "restored_channels": CHANNELS,
            "ffn_tile": TILE, "per_layer_channel_cap": MAX_LAYER, "control_scores": original_scores,
            "selection": "Use the four pinned 512-token training windows on the real 4.631% student. "
                         "Compute each absent FFN channel's native SwiGLU response using exact teacher rows. "
                         "Compare loss descent through the actual entire network to unsigned local output "
                         "magnitude through the analytic RMSNorm Jacobian. Both roles subtract half of the "
                         "across-window standard deviation from the mean score. Rank within each layer, "
                         "then select the best 384 descending 16-channel blocks across layers, capped at 16 "
                         "blocks per layer. Both roles use precisely the same already-fitted V/O factors.",
            "construction": "4 student forwards and 4 backwards against real next tokens, zero teacher "
                            "forwards, zero optimizer steps. Recover all three original BF16 tensors of "
                         "each selected channel. Store restored channels in an additive BF16 layer overlay "
                            "and merge with surviving channels in exact original index order. "
                            "No downstream weight update or evaluation driven search.",
            "gate": "Pinned teacher-paired development upper <=2% in both domains, followed by all three "
                    "original pinned holdouts for each admitted arm.",
            "runner_sha256": sha256(Path(__file__))}
    REPORT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = REPORT / "protocol.json"
    if path.exists() and release.read(path) != plan:
        raise ValueError("The frozen V/O–FFN exchange changed")
    if not path.exists():
        save(path, plan)
    return release.read(parent_path), plan


def name(layer, side):
    return f"model.layers.{layer}.mlp.{side}_proj.weight"


def removed_weights(mask, source):
    weights = []
    for i, row in enumerate(mask):
        ids = row.nonzero().flatten()
        weights.append(tuple(source.weight(name(i, side)).index_select(1 if side == "down" else 0, ids)
                             for side in SIDE))
    return weights


def branch_norm(x, w, rms):
    """Squared norm of the native post-RMSNorm Jacobian applied to each down column."""
    output = x.float()
    gain = rms.weight.float()
    radius = (output.square().mean(-1, keepdim=True) + rms.variance_epsilon).rsqrt()
    scaled_output = output * gain
    scaled_w = w * gain[:, None]
    overlap = (output @ w) * (radius.square() / output.shape[-1])
    distance = scaled_w.square().sum(0) - 2 * overlap * (scaled_output @ scaled_w)
    distance += overlap.square() * scaled_output.square().sum(-1, keepdim=True)
    return (radius.square() * distance).clamp_min(0)


def collect(model, input_windows, teacher_weights, device):
    observations = [{} for _ in input_windows]
    current = {}

    def capture(i, module, args, out):
        x, output = args[0].detach(), out.detach()
        if not out.requires_grad:
            raise ValueError(f"The true autograd path stopped before layer {i}")

        @torch.no_grad()
        def score(grad):
            device = x.device
            gate, up, down = (w.to(device) for w in teacher_weights[i])
            response = (module.act_fn(F.linear(x, gate)) * F.linear(x, up)).float().flatten(0, 1)
            columns = down.float()
            adjoint = grad.float().flatten(0, 1) @ columns
            signed = -(response * adjoint).sum(0)
            rms = model.model.layers[i].post_feedforward_layernorm
            local = (response.square() * branch_norm(output.flatten(0, 1), columns, rms)).mean(0).sqrt()
            if not torch.isfinite(signed).all() or not torch.isfinite(local).all():
                raise ValueError(f"Nonfinite exact-channel response in layer {i}")
            current[i] = (signed.cpu(), local.cpu())

        out.register_hook(score)

    with torch.enable_grad(), ExitStack() as scopes:
        for i, block in enumerate(model.model.layers):
            scopes.callback(block.mlp.register_forward_hook(partial(capture, i)).remove)
        for window, current in zip(input_windows, observations, strict=True):
            ids = torch.tensor([window], device=device)
            embed = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            logits = model(inputs_embeds=embed, use_cache=False).logits[0, :-1].float()
            loss = F.cross_entropy(logits, ids[0, 1:])
            torch.autograd.grad(loss, embed)
            if len(current) != len(teacher_weights):
                raise ValueError("Expected one actual response from all FFN layers")
            print("Restoration training window", len(current), float(loss.detach()), flush=True)
            del logits, loss, embed
    return observations


def choose(mask, observations):
    selections, diagnostics = {}, {}
    for j, role in enumerate(ROLES):
        blocks, scores = [], []
        for i, row in enumerate(mask):
            values = torch.stack([sample[i][j] for sample in observations])
            robust = values.mean(0) - 0.5 * values.std(0, unbiased=False)
            count = TILE * (min(MAX_LAYER, len(robust)) // TILE)
            picked = robust.argsort(descending=True, stable=True)[:count]
            scores.append((values, robust))
            for local_ids in picked.split(TILE) if len(picked) else ():
                blocks.append((float(robust[local_ids].sum()), i, local_ids))
        restore = torch.zeros_like(mask)
        predicted = torch.zeros((len(observations),), dtype=torch.float64)
        for _, i, chosen in sorted(blocks, key=lambda x: (-x[0], x[1]))[:CHANNELS // TILE]:
            restore[i, mask[i].nonzero().flatten()[chosen]] = True
            predicted += scores[i][0][:, chosen].sum(1)
        if int(restore.sum()) != CHANNELS or (restore & ~mask).any():
            raise ValueError("Restoration must come only from the exact paid absent channel budget")
        selections[role] = restore
        diagnostics[role] = {"channels_by_layer": restore.sum(1).tolist(),
                             "single_channel_scores_summed_by_training_document": predicted.tolist()}
    diagnostics["shared_channels"] = int((selections[ROLES[0]] & selections[ROLES[1]]).sum())
    return selections, diagnostics


def export(selections, source, diagnostics):
    receipts = {}
    for role, restore in selections.items():
        data = {}
        for i, row in enumerate(restore):
            if row.any():
                chosen = row.nonzero().flatten()
                for side in SIDE:
                    key = name(i, side)
                    data[key] = source.weight(key).index_select(1 if side == "down" else 0, chosen)
        file = ARTIFACTS / f"{role}.safetensors"
        save_file(data, file, metadata={"format": "pt"})
        restore_file = ARTIFACTS / f"{role}_mask.safetensors"
        save_file({"restore": restore}, restore_file)
        with safe_open(file, framework="pt", device="cpu") as f:
            if any(not data[key].view(torch.int16).equal(f.get_tensor(key).view(torch.int16)) for key in data):
                raise ValueError("The reloaded FFN export differs from the exact source BF16 slices")
        receipts[role] = {"path": str(file), "sha256": sha256(file), "restored_mask": str(restore_file),
                          "restored_mask_sha256": sha256(restore_file), "tensors": len(data)} | diagnostics[role]
    return receipts


@contextmanager
def install_ffn(model, mask, receipt, target):
    original = []
    if (sha256(Path(receipt["path"])) != receipt["sha256"]
            or sha256(Path(receipt["restored_mask"])) != receipt["restored_mask_sha256"]):
        raise ValueError("The restored FFN package changed on disk")
    restoration = load_file(receipt["restored_mask"])["restore"]
    with safe_open(receipt["path"], framework="pt", device="cpu") as ffns:
        keys = ffns.keys()
        if len(keys) != receipt["tensors"]:
            raise ValueError("The saved restoration has an unexpected physical tensor count")
        try:
            for key in keys:
                _, _, layer, _, projection, _ = key.split(".")
                i = int(layer)
                module = getattr(model.model.layers[i].mlp, projection)
                old = module.weight
                device = old.device
                original.append((module, device, old.detach().cpu(), module.in_features, module.out_features))
                extra = ffns.get_tensor(key).to(device)
                dim = 1 if projection == "down_proj" else 0
                is_extra = restoration[i, ~mask[i] | restoration[i]]
                shape = list(old.shape)
                shape[dim] += extra.shape[dim]
                new = old.new_empty(shape)
                new.index_copy_(dim, (~is_extra).nonzero().flatten().to(device), old)
                new.index_copy_(dim, is_extra.nonzero().flatten().to(device), extra)
                module.weight = torch.nn.Parameter(new, requires_grad=False)
                module.out_features, module.in_features = new.shape
            if sum(p.numel() for p in model.parameters()) != target:
                raise ValueError("Actual installed value and FFN weights differ from the exact control budget")
            yield
        finally:
            for module, device, old, input_size, output_size in original:
                module.weight = torch.nn.Parameter(old.to(device), requires_grad=False)
                module.in_features, module.out_features = input_size, output_size


def run(devices):
    parent, plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, list(map(str, devices)), DEVICE_SPLIT)
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    mask = load_file(plan["mask"])["remove"]
    value_receipt = plan["value_receipt"] | {"widths": {int(i): w for i, w in plan["value_receipt"]["widths"].items()}}
    results = {}
    with torch.no_grad(), olmo_layer_rope(model), variable.installed(model, value_receipt):
        model.requires_grad_(False)
        start = monotonic()
        with TensorShards(release.SOURCE, source_index(release.SOURCE)) as source:
            weights = removed_weights(mask, source)
            observations = collect(model, parent["calibration"]["frozen_input_tokens"], weights, devices[0])
            selections, diagnostics = choose(mask, observations)
            del weights
            receipts = export(selections, source, diagnostics)
        save(REPORT / "construction.json", {"roles": receipts, "shared_channels": diagnostics["shared_channels"],
                                            "seconds": monotonic() - start})
        for role in ROLES:
            with torch.inference_mode(), patch.object(base, "REPORT", REPORT), \
                    install_ffn(model, mask, receipts[role], plan["common_parameters"]):
                dev = base.evaluate(model, tokenizer, parent, role, "development")
                admitted = all(cohort["passes_2pct"] for cohort in dev.values())
                hold = base.evaluate(model, tokenizer, parent, role, "holdout") if admitted else None
            matches = {name: compare(Path(plan["control_scores"][name]),
                                     REPORT / role / "development" / f"{name}.jsonl") for name in dev}
            results[role] = {"development": dev, "holdout": hold, "equal_budget_control_comparison": matches,
                             "passes_language_gate": hold is not None and all(x["passes_2pct"] for x in hold.values())}
            save(REPORT / "result.json", {"roles": results, "protocol_sha256": sha256(REPORT / "protocol.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs=2, default=(3, 7))
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(6)
    if len(set(args.devices)) != 2:
        parser.error("Use two distinct CUDA devices")
    devices = [torch.device(f"cuda:{i}") for i in args.devices]
    if args.freeze_only:
        freeze(devices)
    else:
        with ExitStack() as scopes:
            for i in sorted(args.devices):
                handle = scopes.enter_context((release.ROOT.parent / f"cuda{i}.lease").open("r+"))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(devices)
