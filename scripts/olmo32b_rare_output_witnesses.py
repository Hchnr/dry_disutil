"""Keep localized rare-word peaks while preserving calibration probability mass."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import olmo32b_rare_output_anchors as anchored
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

first = anchored.first
REPORT = anchored.REPORT / "synthetic_witnesses"
OUT = anchored.OUT / "synthetic_witnesses"
PARENT = anchored.OUT / "transferred_input_ancestors"
ROLES = "paired_witnesses", "permuted_witness_update"
FIT = (("The key is", ". The key is"), ("Name:", "\nName:"))
CHECK = (("Repeat exactly:", "\nRepeat:"), ("A code:", ". Its value was"))
MAX_RMS = 1.25
SEED = 5871204


def freeze():
    initial, _ = anchored.freeze()
    package = first.base.read(PARENT / first.accepted.MANIFEST)
    files = (Path(__file__), Path(anchored.__file__), Path(first.__file__), anchored.REPORT / "protocol.json",
             anchored.REPORT / "construction.json", PARENT / first.accepted.MANIFEST, first.PARENT / first.INDEX)
    plan = {"source_sha256": {str(path): first.shared.sha256(path) for path in files},
            "tail": initial["tail"], "natural_fit": initial["fit"], "natural_check": initial["check"],
            "rendered_fit": [list(pair) for pair in FIT], "rendered_check": [list(pair) for pair in CHECK],
            "parameters": package["physical_parameters"], "per_row_output_rms_limit": MAX_RMS, "seed": SEED,
            "fit": "Prefix, one raw rare token, and repeated descriptor. Correct the same token's native logit in "
                   "two such prompts. Freeze basis and exact atoms. Solve a two-constraint centered Gram ridge, "
                   "weight residuals using the teacher's witness probability and bound ordinary logit variation.",
            "controls": "Use the identical row layout and coefficient shapes. Reassign updates by seeded token-ID "
                        "groups of 256 and preserve their per-row centered covariance norm. Independently recalibrate "
                        "both biases to the original anchored head's probability mass on the same real fit text.",
            "gate": initial["gate"]}
    path = REPORT / "protocol.json"
    if path.exists() and first.base.read(path) != plan:
        raise ValueError("The witness comparison was frozen before opening it")
    if not path.exists():
        first.shared.save(path, plan)
    return plan, package


def stored_head(folder, device):
    manifest = first.base.read(folder / first.accepted.MANIFEST)
    idx = first.base.read(folder / first.INDEX)["weight_map"]
    head_name = idx["lm_head.weight"]
    for name in (head_name, first.LAYOUT):
        if first.shared.sha256(folder / name) != manifest["files"][name]:
            raise ValueError(f"The frozen output file changed: {name}")
    layout = load_file(folder / first.LAYOUT, device=str(device))["output_logical_rows"].long()
    rows, parents = layout[:manifest["vocab_size"]], layout[manifest["vocab_size"]:].reshape(-1, 4)
    return anchored.AnchoredReadout(load_file(folder / head_name, device=str(device)), rows, parents).eval()


def prompt_table(tokenizer, motifs, tail):
    dev = tail.device
    for left, right in motifs:
        a, b = (torch.tensor(tokenizer.encode(s, add_special_tokens=False).ids, device=dev) for s in (left, right))
        yield torch.cat((a.expand(len(tail), -1), tail[:, None], b.expand(len(tail), -1)), -1)


def probe(model, heads, tokenizer, motifs, tail, basis):
    by_motif = []
    for inputs in prompt_table(tokenizer, motifs, tail):
        features, reference, log_prob = [], [], []
        outputs = {name: [] for name in heads}
        for x, target in zip(inputs.split(256), tail.split(256), strict=True):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[:, -1, :]
            features.append(F.linear(h, basis).float())
            logits = model.lm_head(h).float()
            target = target[:, None]
            peak = logits.gather(-1, target).flatten()
            reference.append(peak)
            log_prob.append(peak - logits.logsumexp(-1))
            for name, head in heads.items():
                outputs[name].append(head(h).gather(-1, target).flatten().float())
        by_motif.append({"features": torch.cat(features), "reference": torch.cat(reference),
                         "log_prob": torch.cat(log_prob), "outputs": {name: torch.cat(items) for name, items in outputs.items()},
                         "sequence_length": inputs.shape[1]})
        print("synthetic probe", inputs.shape[1], "positions per row, complete", flush=True)
    return by_motif


def compute_gram(frames, basis):
    features = {domain: F.linear(value, basis).float() for domain, value in frames.items()}
    mean = torch.stack([z.mean(0) for z in features.values()]).mean(0)
    matrix = torch.zeros((len(mean), len(mean)), device=mean.device, dtype=torch.float32)
    for z in features.values():
        centered = z - mean
        matrix.addmm_(centered.T, centered, alpha=1 / (len(z) * len(features)))
    matrix.diagonal().add_(0.25 * matrix.diagonal().mean().item())
    return mean, matrix


def row_norm(update, matrix):
    return ((update @ matrix * update).sum(-1)).clamp_min(0).sqrt()


def solve(displacements, mean, matrix):
    targets = torch.stack([(x["reference"] - x["outputs"]["prior"]).clamp(-12, 12) for x in displacements], 1)
    scale = torch.stack([(0.1 + 0.9 * (256 * x["log_prob"].exp()).clamp_max(1)).sqrt() for x in displacements], 1)
    rows = torch.stack([x["features"] - mean for x in displacements], 1) * scale[..., None]
    chol = torch.linalg.cholesky(matrix)
    metric_inv = torch.cholesky_solve(rows.flatten(0, 1).T, chol).T.reshape_as(rows)
    product = rows @ metric_inv.transpose(-1, -2)
    ridge = product.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-8) * 0.2
    product.diagonal(dim1=-1, dim2=-2).add_(ridge[:, None])
    coefficients = torch.linalg.solve(product, (targets * scale).unsqueeze(-1))
    update = (metric_inv.transpose(-1, -2) @ coefficients).squeeze(-1)
    return update * (MAX_RMS / row_norm(update, matrix).clamp_min(1e-8)).clamp_max(1)[:, None]


def log_mass(head, frames, z, tail):
    masses = []
    for key, value in frames.items():
        column = [head(x).index_select(-1, tail).float() for x in value.split(256)]
        normalized = torch.cat(column) - z[key][:, None]
        masses.append(normalized.logsumexp(0) - normalized.new_tensor(len(value)).log())
    return torch.stack(masses).logsumexp(0)


def describe(probes):
    values = []
    for record in probes:
        log_prob = record["log_prob"]
        difference = {name: pred - record["reference"] for name, pred in record["outputs"].items()}
        item = {"prompts": len(log_prob), "positions_per_prompt": record["sequence_length"],
                "mean_teacher_target_probability": float(log_prob.exp().mean())}
        for name, errors in difference.items():
            item[name] = {"mean_absolute_target_logit_error": float(errors.abs().mean()),
                          "posterior_weighted_absolute_target_logit_error": float(
                              (errors.abs() * log_prob.softmax(0)).sum())}
        high = log_prob >= log_prob.new_tensor(0.01).log()
        item["teacher_target_probability_ge_1pct"] = int(high.sum())
        if high.any():
            for name, errors in difference.items():
                item[name]["mean_absolute_error_when_p_ge_1pct"] = float(errors[high].abs().mean())
        values.append(item)
    return values


@torch.inference_mode()
def build(plan, manifest, devices):
    device = devices[0]
    tokenizer = Tokenizer.from_file(str(first.PARENT / "tokenizer.json"))
    tail = torch.tensor(plan["tail"], device=device)
    with patch.object(first.multi, "ROLE", "static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    baseline = stored_head(PARENT, device)
    if not baseline.logical_rows.argsort()[-len(tail):].equal(tail):
        raise ValueError("The frozen masks and ordered physical rows do not agree")
    with first.shared.olmo_layer_rope(model):
        fit, _ = first.capture(model, plan["natural_fit"])
        _, fit_z = first.posterior(fit, model.lm_head.weight)
        mean, matrix = compute_gram(fit, baseline.basis)
        probes = probe(model, {"prior": baseline}, tokenizer, FIT, tail, baseline.basis)
        original = {name: getattr(baseline, name).detach() for name in
                    ("weight", "basis", "coefficients", "bias", "anchor_gains")}
        displacement = solve(probes, mean, matrix)
        shuffle = torch.cat(
            [off + torch.randperm(min(256, len(tail) - off), generator=torch.Generator().manual_seed(SEED + off))
             for off in range(0, len(tail), 256)]).to(device)
        size = row_norm(displacement, matrix)
        control = displacement[shuffle] * (size / size[shuffle].clamp_min(1e-8))[:, None]
        target_mass = log_mass(baseline, fit, fit_z, tail)
        layout = torch.cat((baseline.logical_rows, baseline.ancestors.flatten())).int()
        heads, details = {"prior": baseline}, {}
        for role, update in zip(ROLES, (displacement, control), strict=True):
            local = original.copy()
            local["coefficients"] = (baseline.coefficients.float() + update).bfloat16()
            actual = local["coefficients"].float() - baseline.coefficients.float()
            local["bias"] = (baseline.bias.float() - actual @ mean).bfloat16()
            assets = {"lm_head." + key: value for key, value in local.items()}
            module = anchored.AnchoredReadout(assets, baseline.logical_rows, baseline.ancestors)
            correction = (target_mass - log_mass(module, fit, fit_z, tail)).clamp(-2, 2)
            module.bias.copy_((module.bias.float() + correction).bfloat16())
            assets["lm_head.bias"] = module.bias.detach()
            if not all(bool(t.isfinite().all()) for t in (actual, module.bias)):
                raise ValueError("The calibrated readout contains a nonfinite parameter")
            with patch.object(first, "OUT", OUT):
                details[role] = first.export(role, manifest, assets, layout, plan["parameters"])
            details[role]["mean_coefficient_rms_after_bf16"] = float(row_norm(actual, matrix).mean())
            details[role]["mean_abs_mass_bias_correction"] = float(correction.abs().mean())
            heads[role] = module
        diagnostic = probe(model, heads, tokenizer, CHECK, tail, baseline.basis)
        fit_measure = describe(probes)
        check_measure = describe(diagnostic)
    result = {"fit": fit_measure, "synthetic_check": check_measure, "roles": details,
              "fit_synthetic_input_tokens": sum(x["positions_per_prompt"] * x["prompts"] for x in fit_measure),
              "check_synthetic_input_tokens": sum(x["positions_per_prompt"] * x["prompts"] for x in check_measure),
              "protocol_sha256": first.shared.sha256(REPORT / "protocol.json")}
    first.shared.save(REPORT / "construction.json", result)
    print(result, flush=True)


@torch.inference_mode()
def score(role, devices):
    plan, _ = freeze()
    if first.base.read(REPORT / "construction.json")["protocol_sha256"] != first.shared.sha256(REPORT / "protocol.json"):
        raise ValueError("The source bundle does not match the constructed factors")
    (REPORT / role).mkdir(parents=True, exist_ok=True)
    model = anchored.load(OUT / role, devices)
    with first.shared.olmo_layer_rope(model), patch.object(first, "REPORT", REPORT):
        first.score(model, role, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--devices", type=int, nargs=2, default=(0, 2))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Two distinct cards are needed")
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(args.devices):
            lock = locks.enter_context((first.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        devices = [torch.device(f"cuda:{i}") for i in args.devices]
        if args.stage == "build":
            build(*freeze(), devices)
        elif args.role:
            score(args.role, devices)
        else:
            parser.error("Supply --role for scoring")
