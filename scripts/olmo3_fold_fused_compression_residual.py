"""Fold same-state compression residuals into a fixed-size OLMo fusion."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from scripts import eval_olmo3_kl_budget_fresh_holdout as fresh
from scripts import olmo3_compress_fused_teacher as physical
from scripts.ifeval_run import sha, verify, write_json

held, panel = fresh.held, fresh.base
REPORT = panel.REPORT / "physical_compression_fused_residual_fold"
WORK = panel.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
CANDIDATE = REPORT / "candidate.json"
DENSE, COMPACT, CANDIDATE_ROLE = "dense_parent", "compact_parent", "residual_fold"
RANK, CAP, RIDGE, O_BUDGET = 24, .015, .04, 8


def freeze():
    if LOCK.exists():
        result = panel.read(LOCK)
        for path, digest in result["pins"].items():
            verify(Path(path), digest)
        return result
    source = panel.read(fresh.SOURCE_LOCK)
    compact = panel.read(fresh.RECEIPT)
    verify(fresh.SOURCE_LOCK, compact["protocol_sha256"])
    held_plan = panel.read(fresh.LOCK)
    verify(fresh.CASES, held_plan["case_sha256"])
    histories, has_check = [], set()
    for q in source["histories"]:
        count = len(q["input_ids"])
        prompt = q["prompt_tokens"]
        positions = sorted(set(np.linspace(0, prompt - 1, 16, dtype=int).tolist() +
                               np.linspace(prompt - 1, count - 1, 48, dtype=int).tolist()))
        histories.append(q | {"positions": positions, "part": q["role"]})
        if q["role"] == "check":
            has_check.add(q["domain"])
    if has_check != {"math", "code"}:
        raise ValueError("Both domains require a source-only logged check")
    dense = source["dense"]
    path = Path(compact["path"])
    refs = (Path(__file__), Path(fresh.__file__), Path(held.__file__), Path(physical.__file__),
            fresh.SOURCE_LOCK, fresh.RECEIPT, fresh.LOCK, fresh.CASES, path / "mapping.json", path / "config.json",
            Path(dense["path"]) / "config.json", Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"))
    result = {"pins": {str(p): sha(p) for p in refs}, "source": {COMPACT: compact, DENSE: dense},
              "histories": histories, "rank": RANK, "relative_weight_cap": CAP, "relative_ridge": RIDGE,
              "attention_budget": O_BUDGET, "recorded_token_count": sum(len(q["input_ids"]) for q in histories),
              "source_forward_passes": len(histories), "workflow": "Three fit and one check history per domain. "
              "Use real compact hidden inputs for exact dense attention and exact missing SwiGLU slices. "
              "Reduced-rank ridge correction to O and down weights. Fit on source histories only. "
              "Use both source checks to select matrices with reduced post-RMS response error. Fold the "
              "updates into existing BF16 weights before any independent new generation. Compare the emitted "
              "checkpoint on the previous 64/36 held inventory using a cold same-card compact anchor."}
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, result)
    return result


def residual_fit(features, errors, row_scale, rank, ridge):
    """Solve the best rank-constrained ridge map via the dual Gram spectrum."""
    design = features * row_scale[:, None]
    target = errors * row_scale[:, None]
    gram = design @ design.T
    values, vectors = torch.linalg.eigh(gram)
    values = values.clamp_min(0)
    penalty = ridge * gram.diagonal().mean().clamp_min(1e-12)
    response = ((values / (values + penalty)).sqrt()[:, None]) * (vectors.T @ target)
    _, _, right = torch.linalg.svd(response, full_matrices=False)
    right = right[:rank]
    dual = vectors @ ((vectors.T @ (target @ right.T)) / (values + penalty)[:, None])
    return (right.T @ (dual.T @ design)).contiguous(), float(penalty)


def split_mlp_channels(student, dense, layer):
    original = dense.model.layers[layer].mlp
    compact = student.model.layers[layer].mlp
    keep = physical.sliced_indices(compact.gate_proj.weight.cpu(), original.gate_proj.weight.cpu())
    if not torch.equal(compact.up_proj.weight, original.up_proj.weight[keep]) or not torch.equal(
        compact.down_proj.weight, original.down_proj.weight[:, keep]
    ):
        raise ValueError(f"Expected an exact inherited FFN slice in layer {layer}")
    mask = torch.ones(original.gate_proj.weight.shape[0], device=student.device, dtype=torch.bool)
    mask[keep] = False
    return (original.gate_proj.weight[mask].contiguous(), original.up_proj.weight[mask].contiguous(),
            original.down_proj.weight[:, mask].contiguous())


def capture(student, teacher, histories, topics):
    measured = {name: {} for name in topics}
    inputs = {}

    def save(name, inputs_, base, target):
        measured[name][current["id"]] = tuple(q.cpu() for q in (inputs_[0, positions], base[0, positions], target))

    def record_inputs(name):
        def receive(_, args):
            inputs[name] = args[0]
        return receive

    def read_attn(name, dense):
        def receive(_, args, kwargs, output):
            actual, _ = dense(*args, **kwargs)
            save(name, inputs.pop(name), output[0], actual[0, positions])
        return receive

    def read_mlp(name, missing):
        def receive(_, args, output):
            hidden = args[0][0, positions]
            gate, up, down = missing
            dropped = F.linear(F.silu(F.linear(hidden, gate)) * F.linear(hidden, up), down)
            save(name, inputs.pop(name), output, output[0, positions].float() + dropped.float())
        return receive

    with olmo_layer_rope(student), ExitStack() as hooks:
        for name, (layer, branch) in topics.items():
            compact = student.model.layers[layer]
            if branch == "o":
                projected = compact.self_attn.o_proj
                h = compact.self_attn.register_forward_hook(read_attn(name, teacher.model.layers[layer].self_attn),
                                                           with_kwargs=True)
            else:
                projected = compact.mlp.down_proj
                h = compact.mlp.register_forward_hook(read_mlp(name, split_mlp_channels(student, teacher, layer)))
            hooks.callback(h.remove)
            hooks.callback(projected.register_forward_pre_hook(record_inputs(name)).remove)
        for current in histories:
            positions = torch.tensor(current["positions"], device=student.device)
            ids = torch.tensor([current["input_ids"]], device=student.device)
            student.model(input_ids=ids, use_cache=False)
            print("captured", current["id"], ids.shape[1], flush=True)
    return measured


def parameters(model, layer, branch):
    module = model.model.layers[layer]
    if branch == "o":
        return module.self_attn.o_proj.weight, module.post_attention_layernorm
    return module.mlp.down_proj.weight, module.post_feedforward_layernorm


def comparison(measured, before, positive, control, norm, histories, device):
    outcomes = {}
    for q in histories:
        features, native, goal = (t.to(device) for t in measured[q["id"]])
        target = norm(goal.bfloat16()).float()
        base = F.linear(features, before)
        if not torch.isfinite(target).all():
            raise ValueError("Non-finite dense output")
        def error(w, points=features, goal=target):
            return float((norm(F.linear(points, w)).float() - goal).square().mean().sqrt())

        outcomes[q["id"]] = {"domain": q["domain"], "part": q["part"],
                            "parent_error": error(before), "corrected_error": error(positive),
                            "opposite_direction_error": error(control),
                            "raw_native_parent_readback_rms": float((base.float() - native.float()).square().mean().sqrt())}
    return outcomes


def solve_one(weight, norm, examples, histories, device, rank, ridge, cap):
    fit = [examples[q["id"]] for q in histories if q["part"] == "fit"]
    features = torch.cat([x for x, _, _ in fit]).to(device).float()
    error = torch.cat([y.float() - base.float() for _, base, y in fit]).to(device)
    scales = [torch.full((len(y),), 1 / max(y.float().square().mean().sqrt().item(), 1e-5) / len(y)**.5)
              for _, _, y in fit]
    scale = torch.cat(scales).to(device)
    change, penalty = residual_fit(features, error, scale, rank, ridge)
    base = weight.float()
    multiplier = min(1., cap * float(base.norm()) / float(change.norm().clamp_min(1e-12)))
    delta = multiplier * change
    physical = (base + delta).bfloat16()
    anti = (base - delta).bfloat16()
    metrics = comparison(examples, weight, physical, anti, norm, histories, device)
    improvements = {q["domain"]: (metrics[q["id"]]["parent_error"] - metrics[q["id"]]["corrected_error"])
                    for q in histories if q["part"] == "check"}
    ranking = min(improvements.values())
    change = float((physical.float() - base).norm() / base.norm())
    anti_dose = float((anti.float() - base).norm() / base.norm())
    return physical.cpu(), {"response": metrics, "ranking": ranking, "check_rms_gain": improvements,
                            "relative_weight_change": change, "opposite_relative_weight_change": anti_dose,
                            "ridge": penalty, "cap_multiplier": multiplier}


def export(compact, changes):
    import os

    source = Path(compact["path"])
    final = WORK / CANDIDATE_ROLE
    staging = WORK / f"{CANDIDATE_ROLE}.part"
    if final.exists() or staging.exists():
        raise FileExistsError("Existing unregistered output; leave the previous artifact untouched")
    staging.mkdir(mode=0o700)
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as content:
        keys = content.keys()
        state = {key: changes[key] if key in changes else content.get_tensor(key) for key in keys}
        if set(changes) - state.keys():
            raise ValueError("Requested folded module missing from the checkpoint")
        save_file(state, staging / "model.safetensors", metadata={"format": "pt"})
        with safe_open(staging / "model.safetensors", framework="pt", device="cpu") as written:
            if set(written.keys()) != state.keys() or any(not torch.equal(written.get_tensor(k), v)
                                                         for k, v in state.items()):
                raise ValueError("Physical re-read of folded BF16 checkpoint failed")
    for name in compact["files"]:
        if name != "model.safetensors":
            os.link(source / name, staging / name)
    files = {name: sha(staging / name) for name in compact["files"]}
    model = {"path": str(final), "shards": {k: v for k, v in files.items() if k.endswith(".safetensors")}}
    if held.physical_parameters(model | {"path": str(staging)}, compressed=True) != compact["parameters"]:
        raise ValueError("The folded physical model has a different parameter budget")
    staging.replace(final)
    return model | {"files": files, "parameters": compact["parameters"], "changed_tensors": sorted(changes)}


@torch.inference_mode()
def build(plan, device):
    if CANDIDATE.exists():
        raise FileExistsError("The frozen candidate already exists")
    compact = plan["source"][COMPACT]
    dense = plan["source"][DENSE]
    for model, file_list in ((compact, compact["files"]), (dense, dense["shards"])):
        for name, digest in file_list.items():
            verify(Path(model["path"]) / name, digest)
    student = load_paired_parent_vocab(Path(compact["path"]), device)
    teacher, _ = held.original_loader.native.load_model(dense, device)
    cfg = panel.read(Path(compact["path"]) / "config.json")
    topics = {}
    for i in range(cfg["num_hidden_layers"]):
        if cfg["compact_query"][i] or cfg["compact_key"][i]:
            topics[f"model.layers.{i}.self_attn.o_proj.weight"] = (i, "o")
        if cfg["intermediate_sizes"][i] != cfg["intermediate_size"]:
            topics[f"model.layers.{i}.mlp.down_proj.weight"] = (i, "ffn")
    histories = plan["histories"]
    same_state = capture(student, teacher, histories, topics)
    del teacher
    torch.cuda.empty_cache()
    metrics, solutions = {}, {}
    for name, (layer, branch) in topics.items():
        weight, norm = parameters(student, layer, branch)
        physical_weight, checks = solve_one(weight, norm, same_state[name], histories, device,
                                            plan["rank"], plan["relative_ridge"], plan["relative_weight_cap"])
        metrics[name] = checks | {"layer": layer, "branch": branch}
        if checks["ranking"] > 0 and checks["relative_weight_change"] > 0:
            solutions[name] = physical_weight
        print("reduction", name, checks["check_rms_gain"], flush=True)
    chosen = [name for name in solutions if topics[name][1] == "ffn"]
    ranked = sorted((name for name in solutions if topics[name][1] == "o"),
                    key=lambda name: (-metrics[name]["ranking"], metrics[name]["layer"]))
    chosen.extend(ranked[:plan["attention_budget"]])
    source_check = REPORT / "source_response.json"
    write_json(source_check, {"protocol_sha256": sha(LOCK), "measure": "Post-RMS error RMS at fixed compact hidden states",
                              "selection": "Both source check errors must decrease. Retain all passing sliced FFN "
                                           "layers and up to eight passing attention layers ranked by minimum gain.",
                              "layers": metrics, "selected_matrices": chosen})
    if not chosen:
        return
    exported = export(compact, {name: solutions[name] for name in chosen})
    write_json(CANDIDATE, {"protocol_sha256": sha(LOCK), "same_state_check_sha256": sha(source_check),
                          "body": exported, "new_text_tokens": 0, "gradient_updates": 0,
                          "archived_token_rows": plan["recorded_token_count"], "source_full_forwards": len(histories),
                          "isolated_teacher_attention_calls": len(histories) * sum(b == "o" for _, b in topics.values()),
                          "isolated_teacher_ffn_complement_calls": len(histories) * sum(b == "ffn" for _, b in topics.values())})
    print("materialized", len(chosen), exported["parameters"], flush=True)


def eval_plan(role, gpu):
    """Reuse the registered native decoders and cases without touching their outputs."""
    old = panel.read(fresh.LOCK)
    verify(fresh.CASES, old["case_sha256"])
    trial = freeze()
    if role == CANDIDATE_ROLE:
        entry = panel.read(CANDIDATE)
        verify(LOCK, entry["protocol_sha256"])
        verify(REPORT / "source_response.json", entry["same_state_check_sha256"])
        model = entry["body"]
    else:
        base = trial["source"][COMPACT]
        model = base | {"shards": {k: v for k, v in base["files"].items() if k.endswith(".safetensors")}}
    role_card = f"{role}_card{gpu}"
    model_folder = Path(model["path"])
    for name, digest in model["files"].items():
        if not name.endswith(".safetensors"):
            verify(model_folder / name, digest)
    spec = old | {"models": {role_card: model}, "parameters": {role_card: model["parameters"]}}
    return spec, role_card


def evaluate(role, gpu):
    old, name = eval_plan(role, gpu)
    with (
        patch.multiple(held, REPORT=REPORT, WORK=WORK, CASES=fresh.CASES, LOCK=LOCK, GPUS={name: gpu}),
        patch.object(held.original_loader.native, "load_model",
                     lambda spec, device: (load_paired_parent_vocab(Path(spec["path"]), device), None)),
    ):
        held.evaluate(old, name)


def summarize(baseline_card, candidate_card):
    freeze()
    baseline = f"{COMPACT}_card{baseline_card}"
    candidate = f"{CANDIDATE_ROLE}_card{candidate_card}"
    if baseline_card != candidate_card:
        raise ValueError("Use same-device pairwise comparisons")
    trial = panel.read(fresh.LOCK)
    with patch.multiple(held, REPORT=REPORT, WORK=WORK, CASES=fresh.CASES, LOCK=LOCK,
                        SEED=202612204923, ROLES=(candidate, baseline)):
        held.summarize(trial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "build", "evaluate", "summarize"))
    parser.add_argument("--role", choices=(COMPACT, CANDIDATE_ROLE), default=CANDIDATE_ROLE)
    parser.add_argument("--gpu", type=int, choices=(4, 7), default=4)
    args = parser.parse_args()
    plan = freeze()
    if args.action in {"build", "evaluate"}:
        with (panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.action == "build":
                build(plan, device)
            else:
                evaluate(args.role, args.gpu)
    elif args.action == "summarize":
        summarize(args.gpu, args.gpu)
