"""Exchange English vocabulary rows for a fixed FFN cut and fit a native residual fold."""

import argparse
import gc
import hashlib
import json
import shutil
import tempfile
import time
import unicodedata
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import source_plan
from prepare_olmo_bpe_context_rebalanced import retained_ffn_rows
from prepare_olmo_bpe_visibility import slice_weights, write_student
from safetensors.torch import save_file
from torch.nn import functional

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import read_jsonl
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def training_batches(plan, tokenizer):
    bundle = read_json(Path(plan["opus_training_manifest"]))
    blocked = {}
    for source in plan["exclusion_dirs"]:
        for path in sorted(Path(source).glob("*.jsonl")):
            language = path.stem.split("_", 1)[0]
            blocked.setdefault(language, set()).update(
                normalize(line) for row in read_jsonl(path) for line in row["text"].splitlines()
            )
    positions, roles, receipts = [], [], []
    length = plan["block_tokens"]

    def add(text, document, label, role, blocks):
        visible = tokenizer.encode(text, add_special_tokens=False).ids[:blocks * length]
        if len(visible) != blocks * length:
            raise ValueError(f"Insufficient candidate-context tokens for {label}/{document}")
        tokens = [tokenizer.student_to_graph_ids[i] for i in visible]
        positions.extend(tokens[i:i + length] for i in range(0, len(tokens), length))
        roles.extend([(label, role)] * blocks)
        receipts.append({"document": document, "language_or_domain": label, "role": role,
                         "tokens": len(tokens), "ids_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()})

    for language, pair in bundle["language_pairs"].items():
        source = bundle["sources"][pair]
        path = Path(source["path"])
        if file_hash(path) != source["sha256"]:
            raise ValueError("A registered API response changed")
        records = read_json(path)["rows"]
        for role, group, blocks in (("fit", records[:64], 2), ("probe", records[64:], 1)):
            usable = [r for r in group if normalize(r["row"]["translation"][language])
                      and normalize(r["row"]["translation"][language]) not in blocked.get(language, ())]
            text = "\n".join(normalize(r["row"]["translation"][language]) for r in usable)
            add(text, [r["row_idx"] for r in usable], language, role, blocks)
    for role, spec in plan["english_training"].items():
        for language, (path, document) in spec.items():
            contents = {r["id"]: r["text"] for r in read_jsonl(Path(path)) if r["id"] == document}
            add(contents[document], document, language, role, 1)
    if len(positions) * length != plan["new_positions"]:
        raise ValueError("The training budget changed")
    return positions, roles, receipts


def verify_structure(full, slim, full_cfg, slim_cfg):
    ffn = {f"model.layers.{i}.mlp.{kind}_proj.weight"
           for i in range(full_cfg["num_hidden_layers"]) for kind in ("gate", "up", "down")}
    if set(full) != set(slim) or slim_cfg.keys() - full_cfg.keys() != {"intermediate_sizes"}:
        raise ValueError("The physical anchor changed tensor names or configuration fields")
    if {k: v for k, v in slim_cfg.items() if k != "intermediate_sizes"} != full_cfg:
        raise ValueError("The FFN anchor changed the configuration outside per-layer widths")
    if not all(torch.equal(full[k], slim[k]) for k in full.keys() - ffn):
        raise ValueError("The narrowed anchor changed a non-FFN tensor")
    kept = []
    for i, width in enumerate(slim_cfg["intermediate_sizes"]):
        prefix = f"model.layers.{i}.mlp."
        name = prefix + "gate_proj.weight"
        keep = retained_ffn_rows(full[name], slim[name])
        if len(keep) != width or keep.unique().numel() != width:
            raise ValueError(f"Cannot recover the exact channel IDs: {i}")
        for kind, dim in (("gate", 0), ("up", 0), ("down", 1)):
            name = prefix + f"{kind}_proj.weight"
            if not torch.equal(full[name].index_select(dim, keep), slim[name]):
                raise ValueError(f"The same channel subset was not used for {name}")
        kept.append(keep)
    return kept, len(full) - len(ffn)


def folded_down(activation, layer, kept, fit_rows, probe_rows, roles, plan):
    """Rewrite existing down columns using only matched sparse donors and a train-only guard."""
    device = activation.device
    kept = kept.to(device)
    deleted = (~torch.isin(torch.arange(activation.shape[-1], device=device), kept)).nonzero().flatten()
    if not len(deleted):
        return None, {"deleted_channels": 0, "accepted": False}
    fit = activation[fit_rows].flatten(0, 1).float()
    used, lost = fit[:, kept], fit[:, deleted]
    scale_after = used.square().mean(0).clamp_min(1e-20).sqrt()
    scale_before = lost.square().mean(0).clamp_min(1e-20).sqrt()
    used /= scale_after
    lost /= scale_before
    matches = (lost.T @ used).abs().topk(plan["donors"], dim=1).indices
    basis = used[:, matches].permute(1, 0, 2).contiguous()
    system = basis.transpose(1, 2) @ basis / len(used)
    system.diagonal(dim1=-2, dim2=-1).add_(plan["ridge"])
    cross = (basis.transpose(1, 2) @ lost.T.contiguous().unsqueeze(2)) / len(used)
    standardized = torch.linalg.solve(system, cross).squeeze(2)
    multiplier = standardized * scale_before[:, None] / scale_after[matches]
    original = layer.mlp.down_proj.weight
    direct = original.index_select(1, kept)
    deleted_columns = original[:, deleted].float()
    update = torch.zeros_like(direct, dtype=torch.float32)
    update.index_add_(1, matches.flatten(), (deleted_columns[:, :, None] * multiplier).flatten(1))
    update *= plan["strength"]
    cap = plan["relative_column_cap"] * direct.float().norm(dim=0) / update.norm(dim=0).clamp_min(1e-30)
    alternative = (direct.float() + update * cap.clamp_max(1)[None, :]).to(direct.dtype)

    held = activation[probe_rows]
    bare = held.index_select(-1, kept)
    norm = layer.post_feedforward_layernorm
    teacher = norm(functional.linear(held, original)).float()
    base = norm(functional.linear(bare, direct)).float()
    new = norm(functional.linear(bare, alternative)).float()
    denominator = teacher.square().sum((-2, -1)).clamp_min(1e-30)
    before = (teacher - base).square().sum((-2, -1)) / denominator
    after = (teacher - new).square().sum((-2, -1)) / denominator
    positive = bool(after.mean() < before.mean() and (after <= before * plan["max_probe_ratio"] + 1e-12).all())
    details = {"deleted_channels": len(deleted), "accepted": positive,
               "probe_bare": dict(zip(roles, before.tolist(), strict=True)),
               "probe_folded": dict(zip(roles, after.tolist(), strict=True)),
               "changed_columns_if_accepted": int((direct != alternative).any(dim=0).sum()) if positive else 0}
    return alternative.cpu() if positive else None, details


@torch.inference_mode()
def capture(model, positions, roles, keeps, plan):
    fit_rows = torch.tensor([i for i, (_, kind) in enumerate(roles) if kind == "fit"], device=model.device)
    probe_index = [i for i, (_, kind) in enumerate(roles) if kind == "probe"]
    probe_names = [roles[i][0] for i in probe_index]
    probe_rows = torch.tensor(probe_index, device=model.device)
    repairs, details, hooks = {}, [], []
    ids = torch.tensor(positions, device=model.device, dtype=torch.long)
    for i, (layer, kept) in enumerate(zip(model.model.layers, keeps, strict=True)):
        def hook(module, args, index=i, block=layer, keep=kept):
            if len(details) != index:
                raise ValueError("FFN hooks did not run in layer order")
            update, report = folded_down(args[0], block, keep, fit_rows, probe_rows, probe_names, plan)
            details.append({"layer": index, **report})
            if update is not None:
                repairs[f"model.layers.{index}.mlp.down_proj.weight"] = update

        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(hook))
    try:
        with olmo_layer_rope(model):
            model.model(input_ids=ids, use_cache=False)
    finally:
        for handle in hooks:
            handle.remove()
    return repairs, details


def write_fold(direct, folded, repairs, state, plan_hash):
    with tempfile.TemporaryDirectory(prefix=".vocab-body-", dir=folded.parent) as tmp:
        staged = Path(tmp) / folded.name
        staged.mkdir()
        for filename in ("config.json", "generation_config.json", "merge_graph.json", "visibility.json"):
            shutil.copyfile(direct / filename, staged / filename)
        if not all(name.endswith(".mlp.down_proj.weight") and value.shape == state[name].shape
                   and value.dtype == state[name].dtype for name, value in repairs.items()):
            raise ValueError("The fold changed shape/dtype or moved outside the allocated columns")
        path = staged / "model.safetensors"
        save_file(state | repairs, path, metadata={"format": "pt"})
        original = read_json(direct / "mapping.json")
        checksum = file_hash(path)
        dump(staged / "mapping.json", original | {"arm": "folded", "model_sha256": checksum,
             "plan_sha256": plan_hash, "direct_model_sha256": original["model_sha256"],
             "changed_down_tensors": len(repairs), "unchanged_tensors": len(state) - len(repairs)})
        staged.rename(folded)
        return checksum


def export(plan_path, device):
    started = time.perf_counter()
    plan = source_plan(plan_path)
    prior, full, slim, direct, folded = (Path(plan[k]) for k in ("reference", "body", "narrow", "direct", "folded"))
    if direct.exists() or folded.exists():
        raise FileExistsError("Use the frozen separate destination")
    original = read_json(prior / "mapping.json")
    config, narrow_cfg, graph, generation = [read_json(p) for p in (full / "config.json", slim / "config.json",
                                                                      full / "tokenizer.json", full / "generation_config.json")]
    removed = original["removed_teacher_ids"]
    if len(removed) != 21_248 or plan["vocab_rows_to_restore"] != 3072:
        raise ValueError("The frozen budget exchange changed")
    mask = removed[:-plan["vocab_rows_to_restore"]]
    keep_vocab = sorted(set(range(config["vocab_size"])) - set(mask))
    tokenizer = VisibleBPE(graph, keep_vocab)
    positions, roles, receipts = training_batches(plan, tokenizer)
    now = read_weights(full)
    narrower = read_weights(slim)
    keeps, shared = verify_structure(now, narrower, config, narrow_cfg)
    del now
    state, anchor_parameters = slice_weights(narrower, narrow_cfg, keep_vocab, original["parameters"])
    removed_ffn = sum(config["intermediate_size"] - len(row) for row in keeps)
    credit = plan["vocab_rows_to_restore"] * 2 * config["hidden_size"]
    if credit != removed_ffn * 3 * config["hidden_size"] or removed_ffn != plan["ffn_to_remove"]:
        raise ValueError("The vocabulary/FFN exchange is not exactly parameter matched")

    torch.set_float32_matmul_precision("high")
    model = load_checkpoint(full, device)
    with torch.inference_mode():
        repairs, details = capture(model, positions, roles, keeps, plan)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    plan_hash = file_hash(plan_path)
    record = {"parameters": original["parameters"], "body_before_vocabulary": anchor_parameters,
              "original_parameters": plan["dense_parameters"], "plan_sha256": plan_hash, "arm": "exchange",
              "removed_rules": 0, "restored_vocabulary_rows": plan["vocab_rows_to_restore"],
              "new_removed_ffn_channels": removed_ffn, "moved_parameters": credit, "verified_non_ffn_tensors": shared,
              "inherited_token_selection_positions": 4096, "calibration_positions": plan["new_positions"],
              "forward_passes": 1, "backward_steps": 0}
    direct_id = write_student(state, slim, direct, narrow_cfg, generation, keep_vocab, mask, record, started)
    folded_id = write_fold(direct, folded, repairs, state, plan_hash)
    dump(plan_path.parent / "construction.json", {**record, "direct_model_sha256": direct_id,
         "folded_model_sha256": folded_id, "training_receipts": receipts, "layers": details,
         "edited_down_tensors": len(repairs), "seconds": time.perf_counter() - started})
    print(direct_id, folded_id, "edited layers", len(repairs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    export(args.plan, args.device)
