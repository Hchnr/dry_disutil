"""Fixed-width Qwen compression with joint activation selection and sparse down-projection folding."""

import argparse
import gc
import shutil
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn.functional import linear

from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
import score_qwen15b_rank128_ffn_capacity as capacity
import score_qwen15b_rank96_weight_parent as screen
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_rank512_target_pca import ENGLISH, EXCHANGE, old_training
from score_qwen15b_vocab_subspace import ASSETS, FILES, read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = capacity.REPORT.with_name("qwen15b_rank128_ffn_calibrated")
OUT = REPORT / "fresh_capacity_screen"
WORK = capacity.WORK.with_name("qwen15b_rank128_ffn_calibrated")
ARM = "rank128_weight_parent_ffn192_calibrated"
ANCHOR, LAYERS, DEVICE = capacity.ANCHOR, capacity.LAYERS, capacity.DEVICE
MAX_TOKENS, SHORTLIST, PREDICTORS = 8192, 128, 128
RIDGE, COLUMN_LIMIT = .05, .03


def inputs():
    anchor = read(ANCHOR / "construction.json")
    tok = Tokenizer.from_file(str(Path(anchor["path"]) / "tokenizer.json"))
    groups = old_training(read(EXCHANGE / "plan.json"), tok)
    earlier = read(REPORT.parent / "qwen15b_late_ffn_exchange/plan.json")["training_only"]
    if {name: token_hash(rows) for name, rows in groups.items()} != {
        name: fields["token_sha256"] for name, fields in earlier.items()
    }:
        raise ValueError("Training-only replay data differ from the identified original records")
    training = {domain: {"fit": rows[::2], "probe": rows[1::2]} for domain, rows in groups.items()}
    counts = {role: sum(len(row) for split in training.values() for row in split[role]) for role in ("fit", "probe")}
    if sum(counts.values()) > MAX_TOKENS or any(len(split["fit"]) != len(split["probe"]) for split in training.values()):
        raise ValueError("Training budget or held-aside document split changed")
    docs = {domain: {role: [{"tokens": len(row), "token_sha256": token_hash(row)} for row in rows]
                     for role, rows in split.items()} for domain, split in training.items()}
    all_hashes = [row["token_sha256"] for d in docs.values() for split in d.values() for row in split]
    if len(set(all_hashes)) != len(all_hashes):
        raise ValueError("A sequence would be shared across fit and probe")
    return anchor, training, docs, counts


def freeze():
    original = capacity.locked_plan()
    anchor, training, docs, counts = inputs()
    refs = (Path(__file__), Path(capacity.__file__), Path(screen.__file__), ANCHOR / "construction.json",
            ANCHOR / "strict_prior_natural/decision.json", RECEIPT, EXCHANGE / "plan.json", ENGLISH / "plan.json",
            REPORT.parent / "qwen15b_late_ffn_exchange/plan.json", capacity.REPORT / "static_rank_transfer.json",
            capacity.REPORT / "construction.json", capacity.OUT / "protocol.json", capacity.OLD_CAPACITY)
    recipe = {"anchor": anchor, "teacher": original["teacher"], "teacher_parameters": original["teacher_parameters"],
              "parameters": original["parameters"], "additional_parameters_removed": capacity.DELTA,
              "one_indexed_layers": [i + 1 for i in LAYERS], "removed_per_layer": capacity.REMOVED,
              "source_sha256": {str(p): sha256(p) for p in refs}, "training_only_documents": docs,
              "training_body_tokens_by_role": counts, "maximum_training_body_tokens": MAX_TOKENS,
              "training_forwards": "One original native BF16 rank128 body forward per frozen training-only sequence. "
                                   "No head, no gradient, no scores or prompts from evaluation in worker.",
              "fixed_selection": "For each domain, scale true native SwiGLU by the inverse anchor layer output norm and by "
                                 "inverse sqrt of the domain count. Relative risk is normalized by the sum of the "
                                 "individual activation/output-column risks in that domain. Retain the 128 lowest "
                                 "worst-domain individual risks as the deletion shortlist. The exact projected squared "
                                 "joint error is the activation Gram times the matching down-column Gram elementwise. "
                                 "Greedily add the least worst-domain cost until 16 channels are removed; physical ID tie.",
              "fixed_fold": {"max_kept_features": PREDICTORS, "relative_ridge": RIDGE,
                             "max_column_weight_change_ratio": COLUMN_LIMIT,
                             "fit_method": "Select retained features by maximum absolute normalized activation correlation "
                                           "against a discarded feature, stable physical index ties. Equal-domain "
                                           "residual-scaled predictors with unit RMS solve the closed-form ridge. "
                                           "Multiply by original removed down columns, clip and fold into existing BF16 columns.",
                             "probe_guard": "Proposed folded BF16 down output must reduce equally weighted domain-normalized "
                                            "probe residual mean by ≥8%, improve ≥4/7 domains, and no domain may worsen >2%. "
                                            "Otherwise use the same trained physical cut without fold in that layer."},
              "native_gate": "Original paired non-inferiority screen against qualified rank128: new RU/ZH whole-doc upper "
                             "≤0.5%, ordinary AR/C4 ≤0.25%; only if all pass can use original 800-doc gate. No retuning."}
    return recipe, training


@torch.inference_mode()
def capture(model, training):
    activations = {i: {} for i in LAYERS}
    pending = {}
    label = None

    def add_hooks(index, layer, stack):
        def before(_module, args):
            pending[index] = args[0][0, :-1].detach().contiguous()

        def after(_module, _args, result):
            result = result[0] if isinstance(result, tuple) else result
            inverse = result[0, :-1].float().square().sum(-1).clamp_min(1e-12).rsqrt()
            value = pending.pop(index)
            if value.dtype != torch.bfloat16 or value.shape[0] != len(inverse) or value.shape[1] != 8896:
                raise ValueError("Wrong actual native SwiGLU feature shape")
            activations[index].setdefault(label, []).append((value, inverse))

        stack.enter_context(layer.mlp.down_proj.register_forward_pre_hook(before))
        stack.enter_context(layer.register_forward_hook(after))

    with ExitStack() as stack:
        for index in LAYERS:
            add_hooks(index, model.model.layers[index], stack)
        for domain, roles in training.items():
            for role, docs in roles.items():
                label = domain, role
                for row in docs:
                    model.model(input_ids=torch.tensor(row, device=DEVICE)[None], use_cache=False)
                print("Captured training-only native activations", domain, role, sum(len(row) for row in docs), flush=True)
    return activations


def scaled(rows):
    x = torch.cat([value for value, _ in rows])
    inverse = torch.cat([inverse for _, inverse in rows])
    return x, inverse


def choose_and_fold(layer, traces, physical_down, old_removed):
    domains = [domain for domain, role in traces if role == "fit"]
    fit = [scaled(traces[domain, "fit"]) for domain in domains]
    down = physical_down.to(DEVICE)
    norms = down.float().square().sum(0)
    energy = torch.stack([(x.float() * inv[:, None]).square().mean(0) * norms for x, inv in fit])
    domain_scale = energy.sum(-1).clamp_min(1e-20)
    shortlist = (energy / domain_scale[:, None]).amax(0).argsort(stable=True)[:SHORTLIST].sort().values
    shortlist_down = down[:, shortlist].float()
    output_gram = shortlist_down.T @ shortlist_down
    gram = []
    for (x, inv), risk in zip(fit, domain_scale, strict=True):
        z = x[:, shortlist].float() * inv[:, None]
        gram.append((z.T @ z) * output_gram / (len(z) * risk))
    gram = torch.stack(gram)
    diagonal = gram.diagonal(dim1=1, dim2=2)
    cost = torch.zeros(len(domains), device=DEVICE)
    cross = torch.zeros_like(diagonal)
    available = torch.ones(len(shortlist), dtype=torch.bool, device=DEVICE)
    selected = []
    for _ in range(capacity.REMOVED):
        candidate = cost[:, None] + diagonal + 2 * cross
        pick = candidate.amax(0).masked_fill(~available, float("inf")).argmin()
        cost = candidate[:, pick]
        cross += gram[:, pick]
        available[pick] = False
        selected.append(pick)
    remove = shortlist[torch.stack(selected)].sort().values
    kept = torch.ones(len(norms), dtype=torch.bool, device=DEVICE)
    kept[remove] = False
    keep = kept.nonzero().flatten()
    original = down[:, keep].contiguous()
    features = torch.cat([x.float() * (inv[:, None] / len(x) ** .5) for x, inv in fit])
    targets = features[:, remove]
    feature_norm = features.square().sum(0).sqrt().clamp_min(1e-10)
    target_norm = feature_norm[remove]
    correlations = ((features.T @ targets).abs() / feature_norm[:, None] / target_norm).amax(1)
    supports = correlations.masked_fill(~kept, -float("inf")).argsort(descending=True, stable=True)[:PREDICTORS]
    x = features[:, supports] / feature_norm[supports]
    kernel = x.T @ x
    kernel.diagonal().add_(RIDGE)
    regression = torch.linalg.solve(kernel, x.T @ targets) / feature_norm[supports, None]
    delta = down[:, remove].float() @ regression.T
    original_selected = down[:, supports]
    limit = COLUMN_LIMIT * original_selected.float().norm(dim=0)
    delta *= (limit / delta.norm(dim=0).clamp_min(1e-20)).clamp_max(1)
    slots = torch.searchsorted(keep, supports)
    folded = original.clone()
    folded[:, slots] = (original_selected.float() + delta).to(torch.bfloat16)
    if not folded.isfinite().all():
        raise ValueError(f"Invalid BF16 fold at layer {layer + 1}")
    old_keep = torch.ones(len(norms), dtype=torch.bool, device=DEVICE)
    old_keep[torch.tensor(old_removed, device=DEVICE)] = False
    probe = {}
    for domain in domains:
        z, inv = scaled(traces[domain, "probe"])
        reference = linear(z, down).float()
        raw = linear(z[:, keep], original).float()
        new = linear(z[:, keep], folded).float()
        previous = linear(z[:, old_keep], down[:, old_keep]).float()
        errors = {name: float(((reference - arm) * inv[:, None]).square().mean())
                  for name, arm in (("zero_data_cut", previous), ("activation_cut", raw), ("proposed_fold", new))}
        errors["fold_change_ratio"] = errors["proposed_fold"] / max(errors["activation_cut"], 1e-30) - 1
        probe[domain] = errors
    change = [values["fold_change_ratio"] for values in probe.values()]
    passed = (sum(change) / len(change) <= -.08 and sum(x < 0 for x in change) >= 4 and max(change) <= .02)
    result = folded if passed else original
    return remove.cpu(), keep.cpu(), result.cpu(), {
        "physical_anchor_row_ids_removed": remove.cpu().tolist(),
        "same_indices_as_zero_data_cut": len(set(remove.cpu().tolist()).intersection(old_removed)),
        "probe_residuals": probe, "fit_worst_domain_relative_joint_cost": float(cost.max()),
        "probe_mean_fold_error_change_pct": 100 * sum(change) / len(change),
        "probe_worst_fold_error_change_pct": 100 * max(change), "accepted_fold": passed,
        "actual_fold_columns_changed": int((result != original).any(dim=0).sum())}


@torch.inference_mode()
def export(frozen, training):
    anchor = frozen["anchor"]
    parent = Path(anchor["path"])
    check_files(parent, anchor["files"])
    model = prepared_student(anchor, DEVICE)
    traces = capture(model, training)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    state = load_file(parent / "model.safetensors")
    config = read(parent / "config.json")
    widths = config["intermediate_sizes"].copy()
    zero_data = read(capacity.REPORT / "static_rank_transfer.json")["physical_FFN_change"]
    audit = {}
    for i in LAYERS:
        prefix = f"model.layers.{i}.mlp."
        d = prefix + "down_proj.weight"
        _, keep, replaced, audit[str(i + 1)] = choose_and_fold(
            i, traces.pop(i), state[d], zero_data[str(i + 1)]["physical_anchor_row_ids_removed"])
        for projection in ("gate", "up"):
            key = prefix + f"{projection}_proj.weight"
            state[key] = state[key].index_select(0, keep).contiguous()
        state[d] = replaced
        widths[i] -= capacity.REMOVED
        print("Fitted physical FFN layer", i + 1, audit[str(i + 1)]["accepted_fold"],
              audit[str(i + 1)]["probe_mean_fold_error_change_pct"], flush=True)
    count = sum(w.numel() for w in state.values()) + sum(
        w.numel() for w in load_file(parent / "vocabulary.safetensors").values())
    if count != frozen["parameters"] or anchor["parameters"] - count != frozen["additional_parameters_removed"]:
        raise ValueError("Parameter ledger differs from true physically loaded capacity")
    output = WORK / ARM
    output.mkdir(parents=True, exist_ok=True)
    for asset in (*ASSETS, "vocabulary.safetensors"):
        shutil.copyfile(parent / asset, output / asset)
    save(output / "config.json", {**config, "intermediate_sizes": widths})
    mapping = read(parent / "mapping.json")
    save(output / "mapping.json", {**mapping, "parameters": count})
    temporary = output / "model.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(output / "model.safetensors")
    files = {name: sha256(output / name) for name in (*FILES, "vocabulary.safetensors")}
    if any(files[key] != anchor["files"][key] for key in ("tokenizer.json", "vocabulary.safetensors")):
        raise ValueError("The qualified vocabulary or tokenizer changed")
    save(REPORT / "static_rank_transfer.json", {"intermediate_sizes_after": widths, "by_layer": audit,
         "fit_and_probe_body_tokens": frozen["training_body_tokens_by_role"], "vocabulary_rank_unchanged": 128,
         "folded_layers": sum(val["accepted_fold"] for val in audit.values()),
         "source_plan_sha256": sha256(REPORT / "plan.json")})
    save(REPORT / "construction.json", {"path": str(output), "files": files, "parameters": count,
         "native_BF16_logical_logits": mapping["logical_size"], "native_output_cache_bytes": anchor["native_output_cache_bytes"],
         "cache_bytes_by_name": anchor["cache_bytes_by_name"], "original_staged_runtime_sha256": read(RECEIPT)["state_sha256"],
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
        path = REPORT / "plan.json"
        if path.exists() and read(path) != plan:
            raise ValueError("The single candidate's frozen rule differed")
        if not path.exists():
            save(path, plan)
        if (REPORT / "construction.json").exists():
            raise ValueError("The single frozen physical entity already exists")
        export(plan, training)
    else:
        with patch.object(capacity, "REPORT", REPORT):
            capacity.locked_plan()
        with patch.multiple(screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-rank128-ffn192-calibrated-v1",
                            HISTORY=[*screen.HISTORY, capacity.OLD_CAPACITY, capacity.OUT / "protocol.json"]):
            screen.prepare() if action == "freeze" else screen.run()
