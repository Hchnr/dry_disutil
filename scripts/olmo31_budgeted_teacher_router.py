"""Equal-size OLMo expert residuals funded by physically thinner FFN channels."""

import argparse
import gc
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_full_outcome_transfer as original
from scripts import olmo31_whole_teacher_null_merge as prior

io, trial, native = prior.io, prior.trial, prior.native
REPORT = prior.REPORT.parent / "budgeted_teacher_router"
WORK = prior.WORK.parent / "olmo31_budgeted_teacher_router"
LOCK = REPORT / "protocol.json"
LAYERS, RANK, SEED = (18, 22, 26, 30), 32, 202612212212
TEACHERS = ("math31", "code31")


class RoutedOutput(nn.Module):
    def __init__(self, weight, right, experts, mode="routed"):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.right = nn.Parameter(right, requires_grad=False)
        self.experts = nn.Parameter(experts, requires_grad=False)
        self.mode = mode
        # Compare squared output per teacher after its own isotropic latent-energy normalization.
        inverse = experts.float().square().sum((1, 2)).clamp_min(1e-20).reciprocal()
        self.register_buffer("inverse_energy", inverse, persistent=False)
        self.audit = None

    def forward(self, x):
        shared = F.linear(x, self.weight)
        if self.mode == "pruned":
            return shared
        rank = F.linear(x, self.right)
        experts = F.linear(rank, self.experts.flatten(0, 1))
        arms = experts.unflatten(-1, (2, self.weight.shape[0])).float()
        if self.mode == "constant":
            addition = arms.mean(-2)
        else:
            evidence = arms.square().sum(-1) * self.inverse_energy
            weights = (evidence + 1e-8) / (evidence.sum(-1, keepdim=True) + 2e-8)
            if self.audit is not None:
                self.audit.append(weights[..., 0].detach())
            addition = (arms * weights[..., None]).sum(-2)
        return (shared.float() + addition).to(shared.dtype)


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(Path(path), digest)
        return plan
    archived = prior.freeze()
    anchor_raw = prior.WORK / "anchor_author_raw.json"
    io.verify(prior.LOCK, trial.read(anchor_raw)["protocol_sha256"])
    unchanged_guards = Path(archived["originals"]["guard"])
    blind = prior.REPORT / "independent_protocol.json"
    if list(prior.WORK.glob("independent_*.json")):
        raise ValueError("Eligible independent panel has already been opened")
    assert not list((prior.WORK.parent / "olmo31_broad_response_null_merge").glob("independent_*.json"))
    pins = (
        Path(__file__), prior.LOCK, anchor_raw, unchanged_guards, blind,
        prior.REPORT / "disjointness.json", Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
    )
    plan = archived | {
        "pins": {str(p): io.sha(p) for p in pins}, "routed_layers": LAYERS, "rank": RANK, "route_seed": SEED,
        "anchor_author_raw": str(anchor_raw), "blind": str(blind),
        "candidate": (
            "Four fixed late attention-output modules receive a rank-32 shared input factor of the joint "
            "whole Math and Code teacher differences, and two separate output factors. One shared input "
            "matrix and two outputs use exactly 3*hidden*rank BF16 elements per layer. Physically remove "
            "exactly rank channels (gate/up/down) in that same layer to preserve total count."
        ),
        "basis": (
            "Teacher O-minus-anchor matrices normalized separately in Frobenius norm only for randomized "
            "joint rank selection, with a single power step. Raw output coefficient fit uses the actual "
            "BF16 right factor and both original unnormalized differences. No output-trajectory gradients."
        ),
        "pruning": (
            "Original shared FFN channel rank is output-column L2 energy times the maximum across three "
            "normalized population moments: verified math teacher completions, verified code teacher "
            "completions, and original ten verified successful guard trajectories, each author equally weighted."
        ),
        "route": (
            "Each actual attention output chooses a soft weighting from both teacher residual output energies "
            "relative to their own fixed parameter-derived isotropic energies. No task tags, learned router "
            "coefficients, external classifier, extra parameters, retained dense teacher or privileged outputs."
        ),
        "controls": (
            "The same physical checkpoint in width-only mode ignores its routed tensors, and constant mode "
            "uses the exact same parameters and arithmetic with a fixed 50/50 mixture, separately rebuilt "
            "native graphs. Parameter counts include both expert factors. Author gate identical to prior "
            "whole-donor guard, requiring successes in both tasks, no original author losses and all ten guards. "
            "The constant control must also keep all ten guards before fresh independent evaluation."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def prefix(layer, suffix):
    return f"model.layers.{layer}.{suffix}"


def donor_matrices(plan, device):
    result = {}
    for role in TEACHERS:
        spec = plan["models"][role]
        path = Path(spec["path"])
        index = trial.read(path / "model.safetensors.index.json")["weight_map"]
        requested = {i: prefix(i, "self_attn.o_proj.weight") for i in LAYERS}
        result[role] = {}
        for name in set(index[key] for key in requested.values()):
            io.verify(path / name, spec["shards"][name])
            with safe_open(path / name, framework="pt", device="cpu") as reader:
                for i, key in requested.items():
                    if index[key] == name:
                        x = reader.get_tensor(key)
                        if x.dtype != torch.bfloat16 or tuple(x.shape) != (4096, 4096):
                            raise ValueError("Unexpected teacher attention output physical shape")
                        result[role][i] = x.to(device)
    return result


@torch.inference_mode()
def channel_widths(model, plan, device):
    witness = prior.reach.read_pinned(Path(plan["originals"]["guard"]), original.LOCK)
    cohorts = {}
    for d, cases in plan["author_fit"].items():
        cohorts[d] = [(q["id"], q["input_ids"] + q["teacher_tokens"]) for q in cases]
    cohorts["guard"] = [
        (q["id"], q["input_ids"] + witness[d][q["id"]]["tokens"])
        for d, cases in plan["guard"].items() for q in cases if witness[d][q["id"]]["pass"]
    ]
    pooled, evidence = {i: {} for i in LAYERS}, {}
    signals = {}
    handles = []
    for i in LAYERS:
        def moments(_m, pieces, i=i):
            x = pieces[0].float()
            signals[i] = x.square().flatten(0, -2).mean(0)

        handles.append(model.model.layers[i].mlp.down_proj.register_forward_pre_hook(moments))
    try:
        with olmo_layer_rope(model):
            for domain, rows in cohorts.items():
                for key, seq in rows:
                    signals.clear()
                    model.model(input_ids=torch.tensor([seq], device=device), use_cache=False)
                    if set(signals) != set(LAYERS):
                        raise ValueError("Missing physical SwiGLU calibration state")
                    for i, s in signals.items():
                        if domain in pooled[i]:
                            pooled[i][domain] += s / len(rows)
                        else:
                            pooled[i][domain] = s / len(rows)
                evidence[domain] = {"cases": len(rows), "forward_input_positions": sum(len(t) for _, t in rows)}
                print("raw FFN author channel moments", domain, evidence[domain], flush=True)
    finally:
        for handle in handles:
            handle.remove()
    changes, low = {}, {}
    for i, stats in pooled.items():
        mlp = model.model.layers[i].mlp
        columns = mlp.down_proj.weight.float().square().sum(0)
        energy = torch.stack([stats[d] * columns for d in cohorts])
        fractions = energy / energy.sum(-1, keepdim=True).clamp_min(1e-20)
        choose = fractions.amax(0).argsort(stable=True)[:RANK]
        keep = torch.ones(mlp.down_proj.in_features, dtype=torch.bool, device=device)
        keep[choose] = False
        changes.update({
            prefix(i, "mlp.gate_proj.weight"): mlp.gate_proj.weight[keep].contiguous().cpu(),
            prefix(i, "mlp.up_proj.weight"): mlp.up_proj.weight[keep].contiguous().cpu(),
            prefix(i, "mlp.down_proj.weight"): mlp.down_proj.weight[:, keep].contiguous().cpu(),
        })
        low[str(i)] = {
            "dropped": sorted(choose.tolist()),
            "retained_width": int(keep.sum()),
            "removed_energy_fractions": {d: float(v) for d, v in zip(cohorts, fractions[:, choose].sum(-1), strict=True)},
        }
    return changes, evidence, low


@torch.inference_mode()
def low_rank(model, plan, device):
    teacher = donor_matrices(plan, device)
    rng = torch.Generator(device=device).manual_seed(SEED)
    changed, info = {}, {}
    for i in LAYERS:
        w = model.model.layers[i].self_attn.o_proj.weight.float()
        differences = [teacher[role][i].float() - w for role in TEACHERS]
        coeff = torch.cat([d / d.norm() for d in differences])
        probe = torch.randn((w.shape[1], RANK + 24), generator=rng, device=device)
        q, _ = torch.linalg.qr(coeff @ probe, mode="reduced")
        q, _ = torch.linalg.qr(coeff @ (coeff.T @ q), mode="reduced")
        _, s, v = torch.linalg.svd(q.T @ coeff, full_matrices=False)
        right = v[:RANK].to(torch.bfloat16).contiguous()
        right_f = right.float()
        inverse = torch.linalg.solve(right_f @ right_f.T, right_f)
        outs = torch.stack([(d @ inverse.T).to(torch.bfloat16) for d in differences])
        record = {}
        for j, d in enumerate(differences):
            projection = outs[j].float() @ right_f
            record[TEACHERS[j]] = {
                "complete_weight_difference_norm": float(d.norm()),
                "stored_low_rank_norm": float(projection.norm()),
                "relative_reconstruction": float((projection - d).norm() / d.norm()),
            }
        info[str(i)] = {"joint_rank_spectrum_head": s[:RANK].tolist(), "teachers": record}
        changed[prefix(i, "self_attn.o_proj.right")] = right.cpu()
        changed[prefix(i, "self_attn.o_proj.experts")] = outs.cpu()
    return changed, info


def export(plan, replacements, fit):
    path = WORK / "model"
    path.mkdir(exist_ok=False)
    source = Path(plan["anchor"]["path"])
    for f in source.iterdir():
        if f.suffix in (".json", ".jinja", ".txt") and f.name not in ("source.json", "fusion.json"):
            shutil.copyfile(f, path / f.name)
    config = trial.read(path / "config.json")
    config["intermediate_sizes"] = [
        config["intermediate_size"] - RANK if i in LAYERS else config["intermediate_size"]
        for i in range(config["num_hidden_layers"])
    ]
    config["budgeted_teacher_routes"] = {"layers": LAYERS, "rank": RANK}
    io.write_json(path / "config.json", config)
    first = source / "model.safetensors"
    io.verify(first, plan["anchor"]["shards"][first.name])
    file = path / "model.safetensors"
    with safe_open(first, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        state = {key: replacements[key] if key in replacements else f.get_tensor(key) for key in keys | set(replacements)}
        count = sum(x.numel() for x in state.values())
        if count != plan["parameters"] or set(replacements) - keys != {
            prefix(layer, f"self_attn.o_proj.{field}") for layer in LAYERS for field in ("right", "experts")
        }:
            raise ValueError("Physical FFN budget does not pay exactly for all expert parameters")
        save_file(state, file, metadata={"format": "pt"})
    receipt = {
        "protocol_sha256": io.sha(LOCK), "model": {"path": str(path), "shards": {file.name: io.sha(file)}},
        "parameters": count, "tensors": len(state), "bytes": file.stat().st_size,
        "removed_ffn_parameters": len(LAYERS) * RANK * 3 * 4096,
        "added_expert_parameters": sum(x.numel() for k, x in replacements.items() if k not in keys),
        "config_sha256": io.sha(path / "config.json"), "tokenizer_sha256": io.sha(path / "tokenizer.json"),
        "fit_sha256": io.sha(fit), "changed_names": sorted(replacements),
    }
    io.write_json(REPORT / "physical.json", receipt)
    print("physical equal budget", receipt, flush=True)
    return receipt


def load_artifact(receipt, device, mode="routed"):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    path = Path(receipt["model"]["path"])
    io.verify(path / "config.json", receipt["config_sha256"])
    io.verify(path / "tokenizer.json", receipt["tokenizer_sha256"])
    for name, digest in receipt["model"]["shards"].items():
        io.verify(path / name, digest)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    data = load_file(path / "model.safetensors")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for i in cfg.budgeted_teacher_routes["layers"]:
            layer = model.model.layers[i]
            width = cfg.intermediate_sizes[i]
            block = layer.mlp
            block.gate_proj = nn.Linear(cfg.hidden_size, width, bias=False, device="meta")
            block.up_proj = nn.Linear(cfg.hidden_size, width, bias=False, device="meta")
            block.down_proj = nn.Linear(width, cfg.hidden_size, bias=False, device="meta")
            block.intermediate_size = width
    for i in cfg.budgeted_teacher_routes["layers"]:
        key = prefix(i, "self_attn.o_proj.")
        model.model.layers[i].self_attn.o_proj = RoutedOutput(
            data[key + "weight"], data[key + "right"], data[key + "experts"], mode
        )
    model.load_state_dict(data, strict=True, assign=True)
    model = model.to(device).eval().requires_grad_(False)
    if sum(x.numel() for x in model.parameters()) != receipt["parameters"]:
        raise ValueError("Loaded decoder parameter count differs from physical checkpoint")
    return model, Tokenizer.from_file(str(path / "tokenizer.json"))


def write(plan, device):
    torch.set_float32_matmul_precision("highest")
    model, _ = native.load_model(plan["anchor"], device)
    changes, inputs, masks = channel_widths(model, plan, device)
    routes, details = low_rank(model, plan, device)
    changes.update(routes)
    fit = REPORT / "fit.json"
    io.write_json(fit, {"protocol_sha256": io.sha(LOCK), "calibration_positions": inputs,
                        "physical_ffn_masks": masks, "joint_low_rank": details})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    export(plan, changes, fit)


@torch.inference_mode()
def route_audit(model, plan, device):
    result = {}
    paths = {i: model.model.layers[i].self_attn.o_proj for i in LAYERS}
    for d, cases in plan["author_check"].items():
        for layer in paths.values():
            layer.audit = []
        with olmo_layer_rope(model):
            for q in cases:
                model.model(input_ids=torch.tensor([q["input_ids"]], device=device), use_cache=False)
        result[d] = {}
        for i, layer in paths.items():
            trace = torch.cat([x.flatten().cpu() for x in layer.audit])
            result[d][str(i)] = {
                "count": len(trace), "mean_math_route": float(trace.mean()),
                "p05_p95_math_route": torch.quantile(trace, torch.tensor([.05, .95])).tolist(),
                "fraction_prefers_math": float((trace > .5).float().mean()),
            }
            layer.audit = None
    return result


def score(plan, device):
    receipt = trial.read(REPORT / "physical.json")
    io.verify(LOCK, receipt["protocol_sha256"])
    model, tok = load_artifact(receipt, device)
    evidence = route_audit(model, plan, device)
    io.write_json(REPORT / "route_probe.json", {"protocol_sha256": io.sha(LOCK), "native_prefill_author_route": evidence})
    baseline = prior.reach.read_pinned(Path(plan["originals"]["guard"]), original.LOCK)
    anchor = trial.read(Path(plan["anchor_author_raw"]))["rows"]
    for mode in ("pruned", "constant", "routed"):
        for i in LAYERS:
            model.model.layers[i].self_attn.o_proj.mode = mode
        result = prior.free_run(model, tok, plan, "author_check")
        controls = prior.free_run(model, tok, plan, "guard")
        summary = prior.analyze(plan, baseline, anchor, result, controls)
        raw = WORK / f"{mode}_author_raw.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "validation": result, "guard": controls})
        io.write_json(REPORT / f"{mode}_author.json",
                      {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw), **summary})
        print("equal budget teacher routes", mode, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "write", "score", "run"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    plan = freeze()
    print("frozen equal-budget teacher routes", io.sha(LOCK), list(LAYERS), RANK, flush=True)
    if args.action in ("write", "run"):
        write(plan, args.device)
    if args.action in ("score", "run"):
        score(plan, args.device)
