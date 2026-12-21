"""Fold the fixed OLMo 2 physical FFN mask using robust native response regression."""

import argparse
from contextlib import ExitStack, contextmanager
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import olmo2_ffn_native_window_allocation as study
from drydistill.eval_data import sha256
from drydistill.eval_run import save


REPORT = study.REPORT.with_name("olmo2_ffn_window_donor_response")
WORK = study.WORK.with_name("ffn_window_donor_response")
OUT = WORK / "ffn_window_donor_response_1024"
DONORS = 512
RIDGE = 0.025
CAP = 0.10
ROLE = "allocated"


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    original = study.read(study.REPORT / "protocol.json")
    chosen = study.read(study.REPORT / "fit_selection.json")
    if (chosen["winner"] is not None or chosen["results"][ROLE]["passed"]
            or len(set(chosen["allocated_doses"])) < 2):
        raise ValueError("This intervention only applies to the frozen failed nonuniform FIT mask")
    orders = [study.read(study.REPORT / f"scopes_{i}.json")["channel_order"] for i in (0, 1)]
    masks = study.actual_masks(orders[0] | orders[1], chosen["allocated_doses"])
    links = (Path(__file__), Path(study.__file__), study.REPORT / "protocol.json",
             study.REPORT / "fit_selection.json", study.REPORT / "outcome.json",
             study.REPORT / "scopes_0.json", study.REPORT / "scopes_1.json")
    plan = {"source_sha256": {str(p): sha256(p) for p in links},
            "removed": {str(key): value for key, value in masks.items()}, "doses": chosen["allocated_doses"],
            "parameters": original["parameters"], "donors_per_layer": DONORS, "ridge": RIDGE, "maximum_update": CAP,
            "fit_bounds": original["gate_bounds"], "archive_bounds": original["gate_bounds"],
            "rule": "Exactly the failed adaptive 1024-channel mask, no pruning re-selection. On the original FIT only, "
            "each retained donor predicts deleted SwiGLU activations at real parent states with relative output scaling. "
            "Select 512 donors by maximum-domain normalized correlation to removed directions; a ridge solve then a "
            "single document-tail reweighted solve, with the result folded into their existing down columns. Clamp "
            "relative down-column motion to 10% before BF16. Replay this single complete model against both the parent "
            "and the recorded exact uncorrected counterpart. Always write this research checkpoint once to verify its "
            "physical size; the locked original independent TRAIN and held language/utility open only if FIT passes."}
    study.stable_save(REPORT / "protocol.json", plan)
    return plan, original, chosen


def native_capture(model, windows):
    samples = [[] for _ in model.model.layers]
    references = {}
    domain = None

    def collect(i, args, output):
        rms = output[0].float().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        samples[i].append((args[0][0].detach(), rms, domain))

    with ExitStack() as stack:
        for depth, layer in enumerate(model.model.layers):
            handle = layer.mlp.down_proj.register_forward_hook(lambda _, args, output, d=depth: collect(d, args, output))
            stack.callback(handle.remove)
        for row in windows:
            domain = row["domain"]
            references[row["id"]], _ = study.logits(model, row)
    return samples, references


def normalized_correlation(x, y):
    link = (x.T @ y).square()
    xnorm = x.square().sum(0)[:, None]
    ynorm = y.square().sum(0)[None, :]
    return (link / (xnorm * ynorm).clamp_min(1e-12)).mean(-1)


def ridge(x, y, row_weight):
    factor = row_weight.sqrt()
    x, y = x * factor, y * factor
    gram = x.T @ x
    gram.diagonal().add_(RIDGE * gram.diagonal().mean().clamp_min(1e-12))
    return torch.linalg.solve(gram, x.T @ y)


def fold_layer(layer, samples, mask):
    device = samples[0][0].device
    removed = torch.tensor(mask, device=device)
    kept = study.keep_channels(mask, device)
    full = torch.cat([a.float() / s for a, s, _ in samples])
    y = full[:, removed]
    counts = [len(a) for a, _, _ in samples]
    which = [dom for _, _, dom in samples]
    domain_source = torch.repeat_interleave(torch.tensor([study.DOMAINS.index(d) for d in which], device=device),
                                           torch.tensor(counts, device=device))
    correlations = []
    for i in range(len(study.DOMAINS)):
        on = domain_source == i
        correlations.append(normalized_correlation(full[on][:, kept], y[on]))
    donor = kept[torch.stack(correlations).amax(0).argsort(descending=True, stable=True)[:DONORS]]
    donor = donor.sort().values
    x = full[:, donor]
    scale = x.square().mean(0).clamp_min(1e-8).sqrt()
    x = x / scale
    domains = {dom: which.count(dom) for dom in study.DOMAINS}
    weight = torch.tensor([1.0/(n*domains[dom]) for n, dom in zip(counts, which, strict=True)], device=device)
    row_weight = torch.repeat_interleave(weight, torch.tensor(counts, device=device))[:, None]
    first = ridge(x, y, row_weight)
    raw_down = layer.mlp.down_proj.weight
    dropped_down = raw_down[:, removed].float()
    gamma = layer.post_feedforward_layernorm.weight.float()
    scaled_down = dropped_down * gamma[:, None]
    metric = scaled_down.T @ scaled_down

    def risks(remaining):
        energy = ((remaining @ metric) * remaining).sum(-1)
        return torch.stack([part.mean() for part in energy.split(counts)])

    before = risks(y)
    first_risk = risks(y - x @ first)
    multiplier = (first_risk / first_risk.median().clamp_min(1e-12)).sqrt().clamp(0.5, 3.0)
    new_weight = torch.repeat_interleave(weight * multiplier, torch.tensor(counts, device=device))[:, None]
    final = ridge(x, y, new_weight)
    correction = dropped_down @ (final / scale[:, None]).T
    initial = raw_down[:, donor].float()
    cap = (CAP * initial.norm(dim=0) / correction.norm(dim=0).clamp_min(1e-12)).clamp_max(1.0)
    updated = (initial + correction * cap).bfloat16()
    down = raw_down[:, kept].contiguous()
    offsets = torch.searchsorted(kept, donor)
    down[:, offsets] = updated
    after = risks(y - (x @ (final * cap[:, None])))
    if not torch.isfinite(down).all() or max(before).item() <= 0:
        raise ValueError("The real parent response must be finite and active")
    ratios = [(a / b).item() for a, b in zip(after, before.clamp_min(1e-12), strict=True)]
    return down, {"donors": donor.tolist(), "donor_offsets": offsets.tolist(), "nll_not_used_for_local_regression": True,
                  "active_bf16_update_columns": int((updated.view(torch.int16) != raw_down[:, donor].view(torch.int16)).any(0).sum()),
                  "column_ratio_max": float(((updated.float()-initial).norm(dim=0) / initial.norm(dim=0).clamp_min(1e-12)).max()),
                  "local_residual_energy_ratio_worst": max(ratios), "document_energy_ratio": ratios,
                  "local_risk_mean_retained": float(after.mean() / before.mean())}


@contextmanager
def installed(model, masks, weights):
    with study.narrowed(model, masks), ExitStack() as stack:
        for depth, down in weights.items():
            mlp = model.model.layers[depth].mlp
            stack.enter_context(patch.object(mlp.down_proj, "weight", torch.nn.Parameter(down, requires_grad=False)))
        yield


@torch.inference_mode()
def fit(plan, original, previous, device):
    rows = original["fit"]
    model = study.native.load_checkpoint(study.PARENT, str(device))
    samples, reference = native_capture(model, rows)
    masks = {int(d): ids for d, ids in plan["removed"].items()}
    weights, records = {}, {}
    for depth, channels in masks.items():
        weights[depth], records[str(depth)] = fold_layer(model.model.layers[depth], samples[depth], channels)
        samples[depth] = []
        print("Folded native FFN layer", depth, records[str(depth)]["local_risk_mean_retained"], flush=True)
    with installed(model, masks, weights):
        docs = study.measure(model, rows, reference)
    result = study.summarize(docs, plan["fit_bounds"]) | {"documents": docs, "layers": records,
             "protocol_sha256": sha256(REPORT / "protocol.json"), "direct_control": previous["results"][ROLE]}
    study.stable_save(REPORT / "fit_response.json", result)
    print("Native folded combined-width FIT", result["passed"], result["domains"], flush=True)
    return result, {d: weight.cpu() for d, weight in weights.items()}


def export(plan, original, revised):
    partial = OUT.with_name(OUT.name + ".partial")
    partial.mkdir()
    masks = plan["removed"]
    before_path = study.PARENT / "model.safetensors"
    if sha256(before_path) != original["parent_files"]["model.safetensors"]["sha256"]:
        raise ValueError("The inherited physical parent hash changed")
    expect, adjusted = {}, {}
    with safe_open(before_path, framework="pt", device="cpu") as source:
        for d, gone in masks.items():
            kept = study.keep_channels(gone)
            for name, axis in (("gate", 0), ("up", 0), ("down", 1)):
                key = f"model.layers.{d}.mlp.{name}_proj.weight"
                expect[key] = source.get_tensor(key).index_select(axis, kept).bfloat16()
                if name == "down":
                    adjusted[key] = revised[int(d)]
        state = {key: (expect[key] if key in expect else source.get_tensor(key).bfloat16()) for key in source.keys()}
    state.update(adjusted)
    parameters = sum(t.numel() for t in state.values())
    if parameters != plan["parameters"] or not adjusted:
        raise ValueError("Wrong narrowed FFN physical count")
    model_file = partial / "model.safetensors"
    save_file(state, model_file, metadata={"format": "pt"})
    layers = study.read(REPORT / "fit_response.json")["layers"]
    audit = {"unchanged_native_bf16_non_ffn": 0, "bitwise_inherited_gate_and_up_slices": 0,
             "changed_existing_down_columns": 0, "maximum_bf16_column_change_ratio": 0.0}
    with safe_open(model_file, framework="pt", device="cpu") as result:
        for key in result.keys():
            disk = result.get_tensor(key)
            if disk.dtype != torch.bfloat16 or not torch.equal(disk.view(torch.int16), state[key].view(torch.int16)):
                raise ValueError("Physical native BF16 tensors changed during write")
            if key in adjusted:
                layer = layers[key.split(".")[2]]
                parent = expect[key]
                changed = (disk.view(torch.int16) != parent.view(torch.int16)).any(0).nonzero().flatten()
                donors = torch.tensor(layer["donor_offsets"])
                if not torch.isin(changed, donors).all() or changed.numel() != layer["active_bf16_update_columns"]:
                    raise ValueError("The native donor fold modified an out-of-budget column")
                x = parent[:, donors].float()
                relative = ((disk[:, donors].float()-x).norm(dim=0) / x.norm(dim=0).clamp_min(1e-12)).max().item()
                if relative > CAP + 0.004:
                    raise ValueError("The BF16 roundtrip exceeded the accepted donor bound")
                audit["changed_existing_down_columns"] += changed.numel()
                audit["maximum_bf16_column_change_ratio"] = max(relative, audit["maximum_bf16_column_change_ratio"])
            elif key in expect:
                audit["bitwise_inherited_gate_and_up_slices"] += 1
            else:
                audit["unchanged_native_bf16_non_ffn"] += 1
    del expect, state
    widths = [study.SOURCE_WIDTH - len(masks[str(d)]) for d in range(32)]
    for item in study.PARENT.iterdir():
        if item.is_file() and item.name not in ("model.safetensors", "mapping.json", "config.json"):
            (partial / item.name).hardlink_to(item)
    config = study.read(study.PARENT / "config.json") | {"intermediate_sizes": widths}
    save(partial / "config.json", config)
    audit |= {"parameters": parameters, "removed_parameters": study.PARENT_PARAMS - parameters,
              "weights_payload_bytes_removed_from_bf16_parent": 2 * (study.PARENT_PARAMS - parameters),
              "actual_safetensors_bytes": model_file.stat().st_size, "widths": widths, "candidate": str(OUT),
              "model_sha256": sha256(model_file), "protocol_sha256": sha256(REPORT / "protocol.json"),
              "fit_sha256": sha256(REPORT / "fit_response.json")}
    save(partial / "mapping.json", {"parameters": parameters, "model_sha256": audit["model_sha256"], "widths": widths,
         "changed_layers": list(masks), "frozen_physical_selection": audit["fit_sha256"]})
    audit["mapping_sha256"] = sha256(partial / "mapping.json")
    partial.rename(OUT)
    study.stable_save(REPORT / "physical_audit.json", audit)
    print("Written folded native BF16 checkpoint", parameters, audit["weights_payload_bytes_removed_from_bf16_parent"],
          flush=True)
    return audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=4)
    args = cli.parse_args()
    plan, original, previous = freeze()
    device = torch.device("cuda", args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(device)
    with study.lease(device):
        if (REPORT / "physical_audit.json").exists():
            audit = study.read(REPORT / "physical_audit.json")
            result = study.read(REPORT / "fit_response.json")
        else:
            result, revised = fit(plan, original, previous, device)
            gc.collect()
            torch.cuda.empty_cache()
            audit = export(plan, original, revised)
        admitted = False
        status = "FIT rejected"
        if result["passed"]:
            with patch.multiple(study, REPORT=REPORT, OUT=OUT):
                admitted = study.archive(original, device, audit)["passed"]
            status = "eligible for original language and utility" if admitted else "independent TRAIN rejected"
        study.stable_save(REPORT / "outcome.json", {"fit_pass": result["passed"], "archive_pass": admitted, "status": status})


if __name__ == "__main__":
    main()
