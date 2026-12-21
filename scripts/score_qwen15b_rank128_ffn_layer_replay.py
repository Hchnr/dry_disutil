"""Conservative sequential BF16 block replay with a fixed Qwen FFN deletion mask."""

import argparse
import gc
import shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
import score_qwen15b_rank128_ffn_calibrated as calibrated
import score_qwen15b_rank128_ffn_capacity as capacity
import score_qwen15b_rank96_weight_parent as screen
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import ASSETS, FILES, read

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = calibrated.REPORT.with_name("qwen15b_rank128_ffn_layer_replay")
OUT = REPORT / "fresh_capacity_screen"
WORK = calibrated.WORK.with_name("qwen15b_rank128_ffn_layer_replay")
ARM = "rank128_weight_parent_ffn192_layer_replay"
ANCHOR, LAYERS, DEVICE = calibrated.ANCHOR, calibrated.LAYERS, calibrated.DEVICE
SUPPORT, RANK, LIMIT, RIDGE = 64, 8, .015, .05


def freeze():
    anchor, training, docs, counts = calibrated.inputs()
    old_plan = read(calibrated.REPORT / "plan.json")
    if old_plan["training_only_documents"] != docs or old_plan["training_body_tokens_by_role"] != counts:
        raise ValueError("The proposed layer replay changed pre-existing training-only documents")
    start = read(calibrated.REPORT / "construction.json")
    check_files(Path(start["path"]), start["files"])
    files = (Path(__file__), Path(calibrated.__file__), Path(capacity.__file__), Path(screen.__file__),
             ANCHOR / "construction.json", calibrated.REPORT / "plan.json", calibrated.REPORT / "construction.json",
             calibrated.REPORT / "static_rank_transfer.json", capacity.OUT / "protocol.json",
             calibrated.OUT / "protocol.json", RECEIPT)
    return {"anchor": anchor, "physical_start": start, "teacher": old_plan["teacher"],
            "parameters": start["parameters"], "additional_parameters_removed": old_plan["additional_parameters_removed"],
            "teacher_parameters": old_plan["teacher_parameters"], "source_sha256": {str(p): sha256(p) for p in files},
            "new_training_positions": 0, "unique_existing_training_positions_by_role": counts,
            "training_only_documents": docs, "fixed_one_indexed_layers": [i + 1 for i in LAYERS],
            "fixed_mask": "Load the already fixed calibrated BF16 body, preserving all 192 removed coordinates, "
                          "all widths and all vocabulary parameters and existing permitted folded coefficients.",
            "fit": {"algorithm": "For each actual native decoder block, replay all samples with updated upstream states. "
                                  "Fit the rank-8 target basis of the complete block BF16 output error to the unchanged anchor. "
                                  "Use equally domain-weighted, anchor-residual-norm-scaled contexts. Choose the 64 retained "
                                  "SwiGLU columns with highest squared normalized cross covariance into that target basis. "
                                  "Fit feature-normalized ridge coefficients, then add their projection into the actual down "
                                  "weight in BF16 after the fixed column norm cap. Keep the previous body in unaccepted blocks.",
                    "support_max": SUPPORT, "target_residual_rank": RANK, "ridge": RIDGE,
                    "max_column_delta_pre_BF16_ratio": LIMIT,
                    "probe": "Every independent training-only domain must reduce real BF16 block-output error. Also "
                             "require equal-domain mean relative error reduction of at least 1%. No evaluation feedback.",
                    "min_proposals_accepted_to_export": 1},
            "strict_gate": "Same fresh RU and ZH +0.50%, ordinary AR and C4 +0.25% upper bounds "
                           "versus qualified rank128, then original ten complete-teacher +2% panels."}, training


@torch.inference_mode()
def trace_anchor(model, sequences):
    targets = {}
    document = None

    def attach(layer_id, stack):
        def hook(_module, args, kwargs, output):
            if len(args) != 1 or kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
                raise ValueError("Training decoder blocks require the original native no-cache context")
            if not isinstance(output, torch.Tensor) or output.dtype != torch.bfloat16:
                raise ValueError("Expected an intact BF16 block output")
            if layer_id == LAYERS[0]:
                targets[document] = (args[0], kwargs, {})
            _, meta, before = targets[document]
            if kwargs["position_embeddings"] is not meta["position_embeddings"]:
                raise ValueError("Qwen replay requires the native RoPE pair to be shared across these layers")
            mask, ref = kwargs["attention_mask"], meta["attention_mask"]
            if mask is not ref and not (mask is not None and ref is not None and torch.equal(mask, ref)):
                raise ValueError("Selected decoder layers do not have the same native causal mask")
            before[layer_id] = output

        stack.enter_context(model.model.layers[layer_id].register_forward_hook(hook, with_kwargs=True))

    with ExitStack() as stack:
        for layer_id in LAYERS:
            attach(layer_id, stack)
        for document, ids in sequences.items():
            model.model(input_ids=torch.tensor(ids, device=DEVICE)[None], use_cache=False)
    if any(set(record[2]) != set(LAYERS) for record in targets.values()):
        raise ValueError("A full frozen BF16 anchor block was omitted")
    return targets


@torch.inference_mode()
def verify_native_replay(model, ids, exact):
    baseline = {}
    x = None

    def save_at(index, stack):
        def observe(_module, _args, output):
            baseline[index] = output
        stack.enter_context(model.model.layers[index].register_forward_hook(observe))

    with ExitStack() as stack:
        for index in LAYERS:
            save_at(index, stack)
        model.model(input_ids=torch.tensor(ids, device=DEVICE)[None], use_cache=False)
    x, kwargs, _ = exact
    for index in LAYERS:
        x = model.model.layers[index](x, **kwargs)
        if not torch.equal(x.view(torch.int16), baseline[index].view(torch.int16)):
            raise ValueError(f"Direct BF16 replay differs from the standard physical model at layer {index + 1}")


@torch.inference_mode()
def outputs(layer, documents, states, reference, capture):
    actual, swiglu = {}, {}
    label = None

    def remember(_module, args):
        swiglu[label] = args[0][0, :-1].detach()

    with ExitStack() as stack:
        if capture:
            stack.enter_context(layer.mlp.down_proj.register_forward_pre_hook(remember))
        for label in documents:
            actual[label] = layer(states[label], **reference[label][1])
    return actual, swiglu


def scaled_residual(x, predicted, target, n):
    response = (target[0, :-1].float() - predicted[0, :-1].float())
    inverse = target[0, :-1].float().square().sum(-1).clamp_min(1e-12).rsqrt()
    factor = inverse[:, None] / n ** .5
    return x.float() * factor, response * factor


@torch.inference_mode()
def propose(layer, documents, reference, current, features):
    fit = [key for key in documents if key[1] == "fit"]
    domains = sorted({key[0] for key in fit})
    counts = {domain: sum(len(documents[key]) - 1 for key in fit if key[0] == domain) for domain in domains}
    training = [scaled_residual(features[key], current[key], reference[key], counts[key[0]]) for key in fit]
    x = torch.cat([row[0] for row in training])
    y = torch.cat([row[1] for row in training])
    _, axes = torch.linalg.eigh(y.T @ y)
    head = axes[:, -RANK:]
    labels = y @ head
    feature_norm = x.square().sum(0).sqrt().clamp_min(1e-10)
    impact = ((x.T @ labels) / feature_norm[:, None]).square().sum(-1)
    support = impact.argsort(descending=True, stable=True)[:SUPPORT].sort().values
    features = x[:, support] / feature_norm[support]
    kernel = features.T @ features
    kernel.diagonal().add_(RIDGE)
    coeff = torch.linalg.solve(kernel, features.T @ labels) / feature_norm[support, None]
    delta = head @ coeff.T
    original = layer.mlp.down_proj.weight[:, support].detach().clone()
    limit = LIMIT * original.float().norm(dim=0)
    delta *= (limit / delta.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
    proposed = (original.float() + delta).to(torch.bfloat16)
    if not proposed.isfinite().all():
        raise ValueError("The bounded true-block fit generated invalid BF16 weights")
    share = float(labels.square().sum() / y.square().sum().clamp_min(1e-20))
    return original, proposed, support, share


def squared_error(reference, actual):
    delta = (reference[0, :-1].float() - actual[0, :-1].float()).square().sum(-1)
    normalizer = reference[0, :-1].float().square().sum(-1).clamp_min(1e-12)
    return (delta / normalizer).sum()


@torch.inference_mode()
def calibrate_one(layer, documents, states, anchored, index):
    current, arcs = outputs(layer, documents, states, anchored, True)
    reference = {key: record[2][index] for key, record in anchored.items()}
    original, proposed, supports, share = propose(layer, documents, reference, current, arcs)
    probe = [key for key in documents if key[1] == "probe"]
    layer.mlp.down_proj.weight[:, supports] = proposed
    compared, _ = outputs(layer, probe, states, anchored, False)
    domains = {}
    for domain in sorted({key[0] for key in probe}):
        selected = [key for key in probe if key[0] == domain]
        before = float(torch.stack([squared_error(reference[key], current[key]) for key in selected]).sum())
        after = float(torch.stack([squared_error(reference[key], compared[key]) for key in selected]).sum())
        domains[domain] = {"baseline": before, "proposal": after, "change_pct": 100 * (after / max(before, 1e-20) - 1)}
    change = [x["change_pct"] for x in domains.values()]
    passed = all(d < 0 for d in change) and sum(change) / len(change) <= -1
    if passed:
        fit = [key for key in documents if key[1] == "fit"]
        updated, _ = outputs(layer, fit, states, anchored, False)
        current = {**compared, **updated}
    else:
        layer.mlp.down_proj.weight[:, supports] = original
    actual_columns = int((original.view(torch.int16) != proposed.view(torch.int16)).any(0).sum()) if passed else 0
    return current, {"accepted": passed, "changed_existing_columns": actual_columns, "fit_error_rank8_capture_ratio": share,
                     "probe_mean_delta_pct": sum(change) / len(change), "probe_worst_delta_pct": max(change),
                     "probe_each_domain": domains, "support_physical_kept_columns": supports.tolist()}


@torch.inference_mode()
def export(plan, training):
    sequences = {(domain, role, j): ids for domain, groups in training.items() for role, rows in groups.items()
                 for j, ids in enumerate(rows)}
    intact = prepared_student(plan["anchor"], DEVICE)
    anchored = trace_anchor(intact, sequences)
    del intact
    gc.collect()
    torch.cuda.empty_cache()
    model = calibrated.native(DEVICE)
    check = next(key for key in sequences if key[1] == "fit")
    verify_native_replay(model, sequences[check], anchored[check])
    states = {key: record[0] for key, record in anchored.items()}
    audit = {}
    for index in LAYERS:
        states, audit[str(index + 1)] = calibrate_one(model.model.layers[index], sequences, states, anchored, index)
        print("True BF16 sequential layer probe", index + 1, audit[str(index + 1)]["accepted"],
              audit[str(index + 1)]["probe_mean_delta_pct"], audit[str(index + 1)]["probe_worst_delta_pct"], flush=True)
    accepted = [i for i in LAYERS if audit[str(i + 1)]["accepted"]]
    width = [layer.mlp.gate_proj.out_features for layer in model.model.layers]
    before = Path(plan["physical_start"]["path"])
    save(REPORT / "static_rank_transfer.json", {"intermediate_sizes_after": width,
         "by_layer": audit, "fixed_deletion_mask_from": sha256(calibrated.REPORT / "static_rank_transfer.json"),
         "one_indexed_accepted_layers": [i + 1 for i in accepted], "direct_BF16_replay_bitwise_native_layers": len(LAYERS),
         "verification_extra_reused_training_positions": len(sequences[check]), "unique_existing_positions": sum(map(len, sequences.values())),
         "sequential_training_no_change": not accepted})
    if not accepted:
        raise ValueError("No layer admits an actual seven-domain robust fold; no candidate is exported")
    state = load_file(before / "model.safetensors")
    for layer in accepted:
        key = f"model.layers.{layer}.mlp.down_proj.weight"
        state[key] = model.model.layers[layer].mlp.down_proj.weight.cpu().contiguous()
    path = WORK / ARM
    path.mkdir(parents=True, exist_ok=True)
    for name in (*ASSETS, "vocabulary.safetensors", "config.json", "mapping.json"):
        shutil.copyfile(before / name, path / name)
    temporary = path / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(path / "model.safetensors")
    files = {name: sha256(path / name) for name in (*FILES, "vocabulary.safetensors")}
    old = plan["physical_start"]
    if any(files[key] != old["files"][key] for key in files if key != "model.safetensors"):
        raise ValueError("Only existing BF16 down weights may change")
    if files["model.safetensors"] == old["files"]["model.safetensors"]:
        raise ValueError("The rank-8 calibration needs to alter at least one BF16 coefficient")
    save(REPORT / "construction.json", {**old, "path": str(path), "files": files,
         "plan_sha256": sha256(REPORT / "plan.json")})


def native(device):
    with patch.object(capacity, "REPORT", REPORT):
        return capacity.load_native(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "freeze", "run"))
    action = parser.parse_args().action
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    if action == "export":
        plan, training = freeze()
        lock = REPORT / "plan.json"
        if lock.exists() and read(lock) != plan:
            raise ValueError("The sole replay candidate rule changed")
        if not lock.exists():
            save(lock, plan)
        if (REPORT / "construction.json").exists():
            raise ValueError("The completed new candidate cannot be changed")
        export(plan, training)
    else:
        with patch.object(capacity, "REPORT", REPORT):
            capacity.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-rank128-ffn192-layer-replay-v1",
                            HISTORY=[*screen.HISTORY, capacity.OLD_CAPACITY, capacity.OUT/"protocol.json",
                                     calibrated.OUT/"protocol.json"]):
            screen.prepare() if action == "freeze" else screen.run()
