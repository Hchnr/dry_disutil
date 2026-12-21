"""Fold a full-trajectory code preference into existing Math3.1 FFN/O matrices."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.generation import score
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_anchored_residual_map as packing
from scripts import math_attention_phase_map as decode
from scripts import math_code_revision as sources
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_qk_teacher_transfer as scoring
from scripts import math_qk_verified_transfer as verified
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

STEM = "math_full_sequence_dpo"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
FIT = REPORTS / f"{STEM}_fit.json"
SCORES = REPORTS / f"{STEM}_scores.json"
ROOT = Path(f"results/ifeval_fusion/{STEM}")
ART = Path(f"/tmp/dry_disutil_20261218/{STEM}")


def lock_protocol(cfg):
    old_cfg = read_json(verified.PLAN)
    predecessor = verified.lock_protocol(old_cfg)
    selection = verified.select(old_cfg)
    verify(verified.ROUTES, cfg["training_selection_sha256"])
    archive = {}
    for name, receipt in selection["source_trajectories_sha256"].items():
        path = verified.ROOT / f"pool_{name}.json"
        verify(path, receipt)
        archive[name] = {r["id"]: r for r in read_json(path)["rows"]}
        verify(sources.MODELS / name / "source.json", cfg["sources"][name])
    gen_path = sources.baseline.GENERATION
    gen = read_json(gen_path)
    paths = (
        PLAN,
        Path(__file__),
        Path(verified.__file__),
        Path(scoring.__file__),
        Path(decode.__file__),
        Path(packing.__file__),
        verified.LOCK,
        verified.ROUTES,
        gen_path,
        Path("src/drydistill/generation.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path(gen["tokenizer"]),
    )
    fixed = {
        "files_sha256": {str(p): sha(p) for p in paths},
        "sources_sha256": cfg["sources"],
        "screening_receipts": selection["source_trajectories_sha256"],
        "metric": "mean emitted-token log likelihood per full response; original Math log-ratio reference",
        "admission": predecessor["admission"],
    }
    if LOCK.exists():
        old = read_json(LOCK)
        if any(old[k] != v for k, v in fixed.items()):
            raise ValueError("frozen full-trajectory protocol changed")
        return old
    code_tk = Tokenizer.from_file(gen["tokenizer"])
    math_tk = Tokenizer.from_file(str(sources.MODELS / verified.MATH / "tokenizer.json"))
    pairs, guards = [], []
    for fit in selection["fit"]:
        row = fit["row"]
        key = row["id"]
        anchor = archive[verified.MATH][key]
        if row["task"] == "gsm_diag":
            if not anchor["correct"] or anchor["finish"] == "length":
                raise ValueError("Math protection must be naturally correct and nontruncated")
            guards.append(fit)
            continue
        code = archive[verified.CODE][key]
        if anchor["correct"] or not code["correct"] or code["finish"] == "length":
            raise ValueError("expected exactly a valid teacher trajectory and failed anchor")
        variants = {}
        for type_, r in (("positive", code), ("negative", anchor)):
            tokens = r["token_ids"]
            text = code_tk.decode(tokens, skip_special_tokens=False)
            if (
                len(tokens) != r["tokens"]
                or not tokens
                or text != r["text"]
                or score(row, text)["correct"] != r["correct"]
            ):
                raise ValueError(f"incorrect captured full token path {key}")
            start = len(fit["ids"])
            seq = fit["ids"] + tokens
            variants[type_] = {
                "row": row,
                "ref_ids": seq,
                "points": [list(range(start, len(seq)))],
                "generation_finish": r["finish"],
                "emitted_tokens": len(tokens),
            }
        pairs.append({"id": key, "task": row["task"], **variants})
    count = sum(len(p[mode]["ref_ids"]) for p in pairs for mode in ("positive", "negative"))
    count += sum(g["cost"] for g in guards)
    if len(pairs) != 6 or len(guards) != 3 or count > cfg["calibration_token_cap"]:
        raise ValueError("unexpected number of fixed trajectories or maximum token budget violation")
    evaluations = {
        s: verified.frozen_rows(cfg, s, code_tk, math_tk, gen) for s in ("development", "independent")
    }
    known = [e["row"] for p in (predecessor["pool"], *predecessor["evaluation"].values()) for e in p]
    previous = read_json(scoring.LOCK)
    known.extend(e["row"] for s in ("development", "independent") for e in previous["evaluation"][s])
    known.extend(e["row"] for e in previous["fit"])
    parts = {s: [e["row"] for e in items] for s, items in evaluations.items()}
    overlaps = {s: diagnostic.overlap_audit(known, rows) for s, rows in parts.items()}
    overlaps["development_vs_independent"] = diagnostic.overlap_audit(
        parts["development"], parts["independent"]
    )
    locked = {
        **fixed,
        "pairs": pairs,
        "guards": guards,
        "fit_unique_tokens": count,
        "evaluation": evaluations,
        "overlaps": overlaps,
        "cache_length": gen["cache_length"],
        "stop_ids": gen["stops"],
        "historical_screened_inputs": selection["screened_inputs"],
        "historical_screened_generated_tokens": selection["screened_total_generated_tokens"],
    }
    write_json(LOCK, locked)
    return locked


def packet(items, device):
    width = max(len(x["ref_ids"]) for x in items)
    seq = torch.zeros(len(items), width, dtype=torch.long, device=device)
    mask = torch.zeros_like(seq)
    at, labels = [], []
    for i, e in enumerate(items):
        ids = e["ref_ids"]
        seq[i, : len(ids)] = torch.tensor(ids, device=device)
        mask[i, : len(ids)] = 1
        for positions in e["points"]:
            at.extend((i, t - 1) for t in positions)
            labels.extend(ids[t] for t in positions)
    at = torch.tensor(at, device=device)
    return {
        "seq": seq,
        "mask": mask,
        "positions": at,
        "labels": torch.tensor(labels, device=device),
        "positions_per_sequence": at[:, 0].bincount(minlength=len(items)),
        "unpadded_tokens": sum(len(x["ref_ids"]) for x in items),
        "padded_tokens": seq.numel(),
    }


def batches(lock, device):
    return {
        "positive": packet([e["positive"] for e in lock["pairs"]], device),
        "negative": packet([e["negative"] for e in lock["pairs"]], device),
        "math": packet(lock["guards"], device),
    }


def likelihood(model, data):
    log_probs = scoring.projected(model, data)
    achieved = log_probs.gather(-1, data["labels"][:, None]).squeeze(-1)
    row = data["positions"][:, 0]
    totals = achieved.new_zeros(len(data["seq"])).scatter_add(0, row, achieved)
    return totals / data["positions_per_sequence"]


def matrices(cfg, model):
    groups = {}
    for i in cfg["ffn_layers"]:
        groups[f"model.layers.{i}.mlp.down_proj.weight"] = model.model.layers[i].mlp.down_proj
    for i in cfg["output_layers"]:
        groups[f"model.layers.{i}.self_attn.o_proj.weight"] = model.model.layers[i].self_attn.o_proj
    return groups


def adapters(cfg, model, groups):
    parts, hooks = {}, []
    for name, m in groups.items():
        out_dim, in_dim = m.weight.shape
        a = torch.nn.Parameter(torch.randn(cfg["rank"], in_dim, device=model.device) * 0.02)
        b = torch.nn.Parameter(torch.zeros(out_dim, cfg["rank"], device=model.device))
        parts[name] = (a, b)

        def update(_module, inputs, out, a=a, b=b):
            x = inputs[0]
            return out + cfg["adapter_scale"] * F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

        hooks.append(m.register_forward_hook(update))
    return parts, hooks


def try_fit(cfg, model, data, source, modules, preference):
    torch.manual_seed(cfg["seed"])
    weights, hooks = adapters(cfg, model, modules)
    trainable = [t for p in weights.values() for t in p]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"])
    trace = []
    try:
        with olmo_layer_rope(model):
            for epoch in range(cfg["epochs"]):
                optimizer.zero_grad(set_to_none=True)
                positive = likelihood(model, data["positive"])
                if preference:
                    negative = likelihood(model, data["negative"])
                    margin = positive - negative - source["gap"]
                    dpo = F.softplus(-cfg["preference_beta"] * margin).mean()
                    loss = dpo - cfg["positive_aux"] * positive.mean()
                else:
                    dpo = positive.new_tensor(0.0)
                    margin = positive.new_tensor(0.0)
                    loss = -positive.mean()
                loss.backward()
                protection = scoring.dl(scoring.projected(model, data["math"]), source["math"]).mean()
                (protection * cfg["math_weight"]).backward()
                if not torch.isfinite(loss + protection):
                    raise ValueError("non-finite full trajectory objective")
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                entry = {
                    "code_loss": float(loss.detach()),
                    "mean_positive_nll": float(-positive.mean().detach()),
                    "relative_preference_gap": float(margin.mean().detach()),
                    "dpo_loss": float(dpo.detach()),
                    "natural_math_kl": float(protection.detach()),
                }
                trace.append(entry)
                if epoch in (0, 5, 11, cfg["epochs"] - 1):
                    print("dpo fit", preference, epoch + 1, entry, flush=True)
    finally:
        for h in hooks:
            h.remove()
    return (
        {k: cfg["adapter_scale"] * b.detach() @ a.detach() for k, (a, b) in weights.items()},
        trace,
        sum(w.numel() for w in trainable),
    )


@torch.no_grad()
def fitted_metrics(model, data, source):
    with olmo_layer_rope(model):
        p, n = likelihood(model, data["positive"]), likelihood(model, data["negative"])
        return {
            "average_logp_positive": p.tolist(),
            "average_logp_negative": n.tolist(),
            "relative_gap": (p - n - source["gap"]).tolist(),
            "natural_math_kl": float(
                scoring.dl(scoring.projected(model, data["math"]), source["math"]).mean()
            ),
        }


@torch.no_grad()
def construct(cfg, device):
    locked = lock_protocol(cfg)
    torch.set_float32_matmul_precision("highest")
    model = load_model(sources.MODELS / verified.MATH, device).requires_grad_(False)
    groups = matrices(cfg, model)
    data = batches(locked, device)
    with olmo_layer_rope(model):
        anchor_p, anchor_n = likelihood(model, data["positive"]), likelihood(model, data["negative"])
        source = {"gap": anchor_p - anchor_n}
        logp = scoring.projected(model, data["math"])
        top = logp.topk(cfg["top_k"], dim=-1).indices
        source["math"] = (top, scoring.coarsen(logp, top))
    with torch.enable_grad():
        chosen, dpo_trace, nparams = try_fit(cfg, model, data, source, groups, True)
        plain, ce_trace, nparams_ce = try_fit(cfg, model, data, source, groups, False)
    if nparams != nparams_ce:
        raise ValueError("training adapter capacity changed")
    candidates = {cfg["candidate"]: {}, cfg["control"]: {}}
    physics = {}
    for key, m in groups.items():
        w = m.weight
        initial = w.float()
        a = (initial + chosen[key]).to(w.dtype)
        x = a.float() - initial
        energy = float(x.square().sum())
        b, scale = packing.apply_energy(w, plain[key], energy, 12)
        y = b.float() - initial
        physics[key] = {
            "dpo_E": energy,
            "sft_E": float(y.square().sum()),
            "scale": scale,
            "cosine": float(F.cosine_similarity(x.flatten(), y.flatten(), dim=0)),
            "dpo_changed": int(x.count_nonzero()),
            "sft_changed": int(y.count_nonzero()),
        }
        candidates[cfg["candidate"]][key], candidates[cfg["control"]][key] = a.cpu(), b.cpu()
    deployed = {}
    for name, weights in candidates.items():
        for key, tensor in weights.items():
            groups[key].weight.copy_(tensor)
        deployed[name] = fitted_metrics(model, data, source)
    shape = {
        k: {
            "count": len(batch["seq"]),
            "positions": len(batch["labels"]),
            "unpadded_tokens": batch["unpadded_tokens"],
            "padded_tokens": batch["padded_tokens"],
        }
        for k, batch in data.items()
    }
    write_json(
        FIT,
        {
            "lock_sha256": sha(LOCK),
            "trace": {cfg["candidate"]: dpo_trace, cfg["control"]: ce_trace},
            "reference": {"positive": anchor_p.tolist(), "negative": anchor_n.tolist()},
            "deployed_preference": deployed,
            "bf16": physics,
            "temporary_trainable_params": nparams,
            "train_epoch_batch_shape": shape,
            "optimizer_steps_each": cfg["epochs"],
        },
    )
    packing.ROOT, packing.ART, packing.LOCK = ROOT, ART, LOCK
    packing.export(cfg, locked, candidates)


def evaluate(cfg, name, device):
    lock_protocol(cfg)
    decode.ROOT, decode.ART, decode.LOCK = ROOT, ART, LOCK
    decode.lock_protocol = lock_protocol
    decode.evaluate(cfg, name, device)


def report(cfg):
    locked = lock_protocol(cfg)
    scoring.ROOT, scoring.ART, scoring.LOCK, scoring.SCORES = ROOT, ART, LOCK, SCORES
    scoring.lock_protocol = lambda _: locked
    scoring.report(cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "construct", "evaluate", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        locked = lock_protocol(cfg)
        print("frozen", sha(LOCK), "full calibration tokens", locked["fit_unique_tokens"], flush=True)
    elif args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "evaluate":
        evaluate(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
