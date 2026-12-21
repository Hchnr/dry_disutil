"""Fold a masked BPE distribution into the native head on a few training contexts."""

import argparse
import gc
import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import expected_logit_mass, source_plan
from prepare_olmo_bpe_context_risk import calibration_inputs, context_risk, deletion_risk, forced_splits
from prepare_olmo_bpe_semantic_guard import normalized_log_mass
from prepare_olmo_bpe_visibility import (
    merge_index,
    non_ascii_byte_ids,
    protected_ids,
    slice_weights,
    write_student,
)
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump

HEAD = "lm_head.weight"


def read_json(path):
    return json.loads(path.read_text())


def contexts(tokenizer_path, path, ids, length):
    candidates = set(ids)
    rows = {row["id"]: row["text"] for row in read_jsonl(path) if row["id"] in candidates}
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    sequences, witness = [], []
    for name in ids:
        text = rows[name]
        tokens = tokenizer.encode(text, add_special_tokens=False).ids[:length]
        if len(tokens) != length:
            raise ValueError(f"The pinned training document is too short: {name}")
        sequences.append(tokens)
        witness.append({"id": name, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "input_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()})
    return sequences, witness


def ranking(plan, graph, protected, ranks, dependencies, device):
    spec = source_plan(Path(plan["ranking_spec"]))
    source = Path(spec["teacher"])
    if file_hash(source / "model.safetensors") != spec["anchor_weights_sha256"]:
        raise ValueError("The original ranking teacher changed")
    baseline = read_json(Path(spec["ascii45_control"]) / "mapping.json")["removed_teacher_ids"]
    sequences, witness = calibration_inputs(source / "tokenizer.json", spec["calibration"])
    model = load_checkpoint(source, device)
    analytic = normalized_log_mass(expected_logit_mass(model, spec))
    maximum = max(analytic[index] for index in baseline) + math.log(spec["maximum_analytic_mass_ratio"])
    eligible = {index for index, rank in ranks.items()
                if rank >= spec["first_rank"] and index not in protected and analytic[index] <= maximum}
    first_and_length = forced_splits(graph, dependencies, set(baseline), eligible)
    ids = sorted(eligible)
    first, lengths = zip(*(first_and_length[i] for i in ids), strict=True)
    extra = [length - 1 for length in lengths]
    empirical, _, _ = context_risk(model, sequences, ids, first, extra, spec["calibration"]["head_chunk"], device)
    a = torch.tensor(analytic, dtype=torch.float64)
    expected = deletion_risk(a[ids], a[list(first)], torch.tensor(extra), -(a.exp() * a).sum())
    score = (empirical[0] + empirical[1]) * (expected[0] + expected[1])
    ordered = [ids[i] for i in score.argsort(stable=True).tolist()]
    old = read_json(Path(plan["verified_parent"]) / "mapping.json")["removed_teacher_ids"]
    if ordered[:len(old)] != old or len(ordered) < plan["removed"] or plan["removed"] <= len(old):
        raise ValueError("The extension must preserve the established contextual prefix")
    return ordered[:plan["removed"]], witness


def collect(model, sequences, removed, roots, destinations, device):
    with olmo_layer_rope(model):
        ids = torch.tensor(sequences, device=device, dtype=torch.long)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state.flatten(0, 1)
    parent, child = [], []
    for batch in hidden.split(128):
        probability = model.lm_head(batch).float().softmax(dim=-1)
        p = probability.index_select(1, roots)
        c = torch.zeros_like(p).index_add_(1, destinations, probability.index_select(1, removed))
        parent.append(p)
        child.append(c)
    return hidden, torch.cat(parent), torch.cat(child)


def regress(hidden, parent, child, weights, rank, ridge, cap, block_size):
    """Solve a curvature-weighted linear readout fit in a shared low-rank feature space."""
    hidden = hidden.float()
    _, singular, vectors = torch.pca_lowrank(hidden, q=rank, center=False, niter=4)
    basis = vectors * (hidden.shape[0] ** 0.5 / singular.clamp_min(1e-4))
    features = hidden @ basis
    eye = torch.eye(rank, dtype=features.dtype, device=features.device)
    rows = []
    for i in range(0, len(weights), block_size):
        selected = slice(i, i + block_size)
        p = parent[:, selected].T
        c = child[:, selected].T
        total = p + c
        target = torch.log1p(c / p.clamp_min(1e-30)).clamp_max(2)
        curvature = total * (1 - total)
        curvature = curvature / curvature.sum(dim=1, keepdim=True).clamp_min(1e-30)
        weighted = features.T.unsqueeze(0) * curvature.unsqueeze(1)
        gram = weighted @ features + ridge * eye
        moment = (weighted @ target.unsqueeze(-1)).squeeze(-1)
        rows.append(torch.linalg.solve(gram, moment.unsqueeze(-1)).squeeze(-1) @ basis.T)
    update = torch.cat(rows)
    scale = cap * weights.float().norm(dim=1) / update.norm(dim=1).clamp_min(1e-12)
    result = (weights.float() + scale.clamp(max=1)[:, None] * update).to(weights.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("The readout solution is nonfinite")
    return result


def distribution_diagnostic(hidden, parent, child, active, old, new):
    retained_mass = 1 - child.sum(dim=1)
    total = parent + child
    grouped_term = (total * torch.log1p(child / parent.clamp_min(1e-30))).sum(dim=1)
    delta = (hidden @ new.T).float() - (hidden @ old.T).float()
    change = (parent[:, active] * delta.expm1()).sum(dim=1)
    base = grouped_term + retained_mass.log()
    folded = grouped_term + (retained_mass + change).log() - (total[:, active] * delta).sum(dim=1)
    return {"positions": len(hidden), "mean_removed_mass": float(child.sum(dim=1).mean()),
            "direct_kl_nats": float(base.mean()), "folded_kl_nats": float(folded.mean()),
            "changed_logits": int(torch.count_nonzero(delta)), "max_abs_delta_logits": float(delta.abs().max())}


def write_transport(direct, path, weights, local_rows, plan_hash):
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(prefix=".head-transport-", dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        staged.mkdir()
        for name in ("config.json", "merge_graph.json", "visibility.json", "generation_config.json"):
            shutil.copyfile(direct / name, staged / name)
        original = read_weights(direct)
        head = original[HEAD].clone()
        head[local_rows] = weights
        state = original | {HEAD: head}
        save_file(state, staged / "model.safetensors", metadata={"format": "pt"})
        with safe_open(staged / "model.safetensors", framework="pt") as reader:
            if not all(torch.equal(tensor, reader.get_tensor(key)) for key, tensor in state.items()):
                raise ValueError("The reloaded checkpoint changed a tensor")
        mapping = read_json(direct / "mapping.json")
        result = {"direct_model_sha256": mapping["model_sha256"],
                  "model_sha256": file_hash(staged / "model.safetensors"),
                  "changed_rows": int((head != original[HEAD]).any(dim=1).sum()),
                  "changed_coordinates": int((head != original[HEAD]).sum()),
                  "unchanged_tensors": len(state) - 1, "plan_sha256": plan_hash}
        dump(staged / "mapping.json", mapping | result | {"arm": "folded"})
        staged.rename(path)
        return result


@torch.inference_mode()
def export(plan_path, device):
    started = time.perf_counter()
    plan = source_plan(plan_path)
    parent, body, direct, folded = (Path(plan[key]) for key in ("verified_parent", "body", "direct", "folded"))
    if direct.exists() or folded.exists():
        raise FileExistsError("A frozen output directory already exists")
    plan_hash = file_hash(plan_path)
    config, graph, generation, tokenizer = (read_json(body / name) for name in (
        "config.json", "tokenizer.json", "generation_config.json", "tokenizer_config.json"
    ))
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(plan["seed"])
    controls = protected_ids(graph, tokenizer, config, generation)
    ranks, dependencies = merge_index(graph["model"])
    removed, ranking_docs = ranking(plan, graph, controls | non_ascii_byte_ids(graph), ranks, dependencies, device)
    if len(removed) - len(read_json(parent / "mapping.json")["removed_teacher_ids"]) != plan["extra"]:
        raise ValueError("The new physical deletion count differs")
    gc.collect()
    torch.cuda.empty_cache()
    masked = set(removed)
    retained = set(range(config["vocab_size"])) - masked
    keep = sorted(retained)
    splits = forced_splits(graph, dependencies, masked, masked)
    if any(length < 2 or root not in retained for root, length in splits.values()):
        raise ValueError("A masked token lacks a retained decomposition")
    roots = sorted({root for root, length in splits.values()})
    slots = {root: i for i, root in enumerate(roots)}
    mask = torch.tensor(removed, device=device)
    root_tensor = torch.tensor(roots, device=device)
    destinations = torch.tensor([slots[splits[token][0]] for token in removed], device=device)
    settings = plan["fit"]
    sequences, receipts = contexts(body / "tokenizer.json", plan["data"], settings["documents"], settings["length"])
    validation, validation_receipts = contexts(body / "tokenizer.json", plan["data"], plan["probe_documents"], settings["length"])
    body_model = load_checkpoint(body, device)
    h, p, c = collect(body_model, sequences, mask, root_tensor, destinations, device)
    held_h, held_p, held_c = collect(body_model, validation, mask, root_tensor, destinations, device)
    per_doc = c.reshape(len(sequences), settings["length"], -1).sum(dim=1)
    active = (per_doc >= settings["document_mass_floor"]).sum(dim=0) >= settings["min_supporting_documents"]
    active &= torch.tensor([root not in controls for root in roots], device=device)
    if not active.any():
        raise ValueError("The fixed context-mass guard found no editable parent")
    old = body_model.lm_head.weight[root_tensor[active]]
    new = regress(h, p[:, active], c[:, active], old, settings["rank"], settings["ridge"],
                  settings["relative_row_cap"], 128)
    probe = {"fit": distribution_diagnostic(h, p, c, active, old, new),
             "held": distribution_diagnostic(held_h, held_p, held_c, active, old, new)}
    keep_lookup = {token: index for index, token in enumerate(keep)}
    local_rows = torch.tensor([keep_lookup[token] for token in root_tensor[active].tolist()])
    new = new.cpu()
    del old, body_model
    gc.collect()
    torch.cuda.empty_cache()
    state, source_parameters = slice_weights(read_weights(body), config, keep, plan["parameters"])
    record = {"parameters": plan["parameters"], "original_parameters": source_parameters,
              "plan_sha256": plan_hash, "arm": "direct", "removed_rules": 0,
              "calibration_tokens": sum(row["tokens"] for row in ranking_docs)}
    direct_hash = write_student(state, body, direct, config, generation, keep, removed, record, started)
    del state
    audit = write_transport(direct, folded, new, local_rows, plan_hash)
    dump(plan_path.parent / "construction.json", {"direct_model_sha256": direct_hash, "folded": audit,
         "fit_docs": receipts, "probe_docs": validation_receipts, "ranking_docs": ranking_docs,
         "parent_groups": len(roots), "active_parents": int(active.sum()), "probe": probe,
         "calibration_tokens": record["calibration_tokens"] + int(h.shape[0]),
         "held_probe_tokens": int(held_h.shape[0]), "backward_steps": 0, "seconds": time.perf_counter() - started})
    print(probe, audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    export(args.plan, args.device)
