"""Fit and fold a tiny two-teacher Q/K map for natural program entry and body completion."""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.generation import prompt, score
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_anchored_residual_map as packing
from scripts import math_attention_phase_map as decode
from scripts import math_code_revision as sources
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

STEM = "math_qk_teacher_transfer"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
FIT = REPORTS / f"{STEM}_fit.json"
SCORES = REPORTS / f"{STEM}_scores.json"
ROOT = Path(f"results/ifeval_fusion/{STEM}")
ART = Path(f"/tmp/dry_disutil_20261218/{STEM}")


def lock_protocol(cfg):
    gen_path = sources.baseline.GENERATION
    gen = read_json(gen_path)
    code_tk, math_tk = [
        Tokenizer.from_file(str(sources.MODELS / name / "tokenizer.json"))
        for name in ("olmo-code", "olmo-math31")
    ]
    for name, digest in cfg["sources"].items():
        verify(sources.MODELS / name / "source.json", digest)
    files = (
        PLAN,
        Path(__file__),
        Path(decode.__file__),
        Path(packing.__file__),
        gen_path,
        Path("src/drydistill/generation.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path(gen["tokenizer"]),
    )
    fixed = {
        "script_input_sha256": {str(path): sha(path) for path in files},
        "models_sha256": cfg["sources"],
        "admission": (
            "both new splits must beat Math3.1 on total genuine code execution, keep each code subset at least "
            "at Math3.1 execution, and preserve both noncap and original numeric math accuracy"
        ),
    }
    if LOCK.exists():
        old = read_json(LOCK)
        if any(old[k] != v for k, v in fixed.items()):
            raise ValueError("changed frozen Q/K transfer")
        return old

    def encode(text):
        ids = code_tk.encode(text, add_special_tokens=False).ids
        if ids != math_tk.encode(text, add_special_tokens=False).ids:
            raise ValueError("frozen prompt or reference disagrees across source tokenizers")
        return ids

    def ref_points(seed_ids, ids, task):
        start = next((i for i, (a, b) in enumerate(zip(seed_ids, ids)) if a != b), len(seed_ids))
        if task != "mbpp_diag":
            return [list(range(start, len(ids), cfg["body_stride"]))]
        split = min(start + cfg["head_positions"], len(ids) - 1)
        return [list(range(start, split)), list(range(split, len(ids), cfg["body_stride"]))]

    def items(split):
        rows = []
        entries = [
            (
                {"id": a[0], "question": a[1], "answer": a[-1], "task": "gsm_diag"},
                a[2] if split == "fit" else None,
            )
            for a in cfg[f"{split}_math"]
        ]
        for case in cfg[f"{split}_code"]:
            sig = case["signature"]
            text, body = case["description"], case["body"]
            signed = case["style"] == "signed"
            question = f'def {sig}:\n    """{text}"""\n' if signed else f"Implement {sig}. {text}"
            if body is not None and not signed:
                body = f"def {sig}:\n" + body
            row = {
                "id": case["id"],
                "question": question,
                "task": "humaneval" if signed else "mbpp_diag",
                "tests": case["tests"],
            }
            entries.append((row, body))
        for row, completion in entries:
            rendered, budget = prompt(row, gen)
            ids = encode(rendered)
            entry = {"row": row, "ids": ids, "budget": budget}
            if completion is not None:
                if not score(row, completion)["correct"]:
                    raise ValueError(f"a fixed reference continuation failed {row['id']}")
                extended = encode(rendered + completion)
                entry.update({"ref_ids": extended, "points": ref_points(ids, extended, row["task"])})
            rows.append(entry)
        return rows

    fit = items("fit")
    evaluation = {s: items(s) for s in ("development", "independent")}
    partitions = (fit, *evaluation.values())
    overlap = [
        diagnostic.overlap_audit([a["row"] for a in left], [b["row"] for b in right])
        for i, left in enumerate(partitions)
        for right in partitions[i + 1 :]
    ]
    unique = sum(len(e["ref_ids"]) for e in fit)
    if unique > cfg["calibration_token_cap"] or len({e["row"]["id"] for p in partitions for e in p}) != sum(
        map(len, partitions)
    ):
        raise ValueError("invalid input token ceiling or duplicated identifiers")
    locked = {
        **fixed,
        "fit": fit,
        "fit_unique_tokens": unique,
        "evaluation": evaluation,
        "overlap": overlap,
        "cache_length": gen["cache_length"],
        "stop_ids": gen["stops"],
    }
    write_json(LOCK, locked)
    return locked


def batches(locked, device):
    # No padding contributes a prediction target or receives any optimization loss.
    grouped = {
        key: [e for e in locked["fit"] if e["row"]["task"] == key]
        for key in ("mbpp_diag", "humaneval", "gsm_diag")
    }
    result = {}
    for key, entries in grouped.items():
        width = max(len(e["ref_ids"]) for e in entries)
        seq = torch.zeros(len(entries), width, dtype=torch.long, device=device)
        mask = torch.zeros_like(seq)
        at, labels, roles = [], [], []
        for i, e in enumerate(entries):
            ids = e["ref_ids"]
            seq[i, : len(ids)] = torch.tensor(ids, device=device)
            mask[i, : len(ids)] = 1
            for group, positions in enumerate(e["points"]):
                at.extend((i, t - 1) for t in positions)
                labels.extend(ids[t] for t in positions)
                roles.extend(group for _ in positions)
        positions = torch.tensor(at, device=device)
        result[key] = {
            "seq": seq,
            "mask": mask,
            "positions": positions,
            "labels": torch.tensor(labels, device=device),
            "roles": torch.tensor(roles, device=device),
        }
    return result


def projected(model, batch):
    state = model.model(batch["seq"], attention_mask=batch["mask"], use_cache=False).last_hidden_state
    row, at = batch["positions"].T
    return model.lm_head(state[row, at]).float().log_softmax(dim=-1)


def coarsen(logp, ids):
    gathered = logp.gather(-1, ids)
    tail = (1 - gathered.exp().sum(dim=-1, keepdim=True)).clamp_min(1e-7).log()
    return torch.cat((gathered, tail), dim=-1)


@torch.no_grad()
def teacher_outputs(model, groups, k):
    with olmo_layer_rope(model):
        outputs = {}
        for key, group in groups.items():
            logp = projected(model, group)
            top = logp.topk(k, dim=-1).indices
            outputs[key] = (top, coarsen(logp, top))
    return outputs


def matrix_module(model, path):
    i, key = path
    return getattr(model.model.layers[i].self_attn, key)


def allocate_adapters(cfg, model):
    pairs, handles = {}, []
    for i in cfg["layers"]:
        for key in ("q_proj", "k_proj"):
            module = matrix_module(model, (i, key))
            height, width = module.weight.shape
            A = torch.nn.Parameter(torch.randn(cfg["rank"], width, device=model.device) * 0.02)
            B = torch.nn.Parameter(torch.zeros(height, cfg["rank"], device=model.device))
            pairs[i, key] = (A, B)

            def apply(_layer, args, output, a=A, b=B):
                x = args[0]
                return output + cfg["adapter_scale"] * F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))

            handles.append(module.register_forward_hook(apply))
    return pairs, handles


def dl(logp, reference):
    ids, ltarget = reference
    return (ltarget.exp() * (ltarget - coarsen(logp, ids))).sum(-1)


def fit(cfg, model, groups, teachers, *, with_teacher):
    torch.manual_seed(cfg["seed"])
    pairs, handles = allocate_adapters(cfg, model)
    optimizer = torch.optim.AdamW([item for pair in pairs.values() for item in pair], lr=cfg["learning_rate"])
    track = []
    try:
        with olmo_layer_rope(model):
            for epoch in range(cfg["epochs"]):
                optimizer.zero_grad(set_to_none=True)
                metrics = {}
                for key, group in groups.items():
                    logp = projected(model, group)
                    if key == "gsm_diag":
                        loss = dl(logp, teachers[key]).mean() * cfg["math_weight"]
                    else:
                        nll = -logp.gather(-1, group["labels"][:, None]).squeeze(1)
                        weight = cfg["source_fraction"] if with_teacher else 0.0
                        incomplete = (1 - weight) * nll + weight * dl(logp, teachers[key])
                        # Half the raw-prompt loss explicitly targets the function entry.
                        loss = torch.stack(
                            [incomplete[group["roles"] == r].mean() for r in group["roles"].unique()]
                        ).mean()
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite fixed objective")
                    loss.backward()
                    metrics[key] = float(loss.detach())
                torch.nn.utils.clip_grad_norm_([x for p in pairs.values() for x in p], max_norm=1.0)
                optimizer.step()
                track.append(metrics)
                if epoch in (0, 5, 11, cfg["epochs"] - 1):
                    print("fit", with_teacher, epoch + 1, metrics, flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return {k: cfg["adapter_scale"] * b.detach() @ a.detach() for k, (a, b) in pairs.items()}, track


@torch.no_grad()
def construct(cfg, device):
    locked = lock_protocol(cfg)
    torch.set_float32_matmul_precision("highest")
    packets = batches(locked, device)
    cc = load_model(sources.MODELS / "olmo-code", device)
    targets = teacher_outputs(cc, {k: v for k, v in packets.items() if k != "gsm_diag"}, cfg["top_k"])
    del cc
    gc.collect()
    torch.cuda.empty_cache()
    model = load_model(sources.MODELS / "olmo-math31", device).requires_grad_(False)
    targets.update(teacher_outputs(model, {"gsm_diag": packets["gsm_diag"]}, cfg["top_k"]))
    with torch.enable_grad():
        teacher, primary_track = fit(cfg, model, packets, targets, with_teacher=True)
        plain, plain_track = fit(cfg, model, packets, targets, with_teacher=False)
    arms = {cfg["candidate"]: {}, cfg["control"]: {}}
    physical = {}
    for path, step in teacher.items():
        i, key = path
        dense_key = f"model.layers.{i}.self_attn.{key}.weight"
        prior = matrix_module(model, path).weight
        root = prior.float()
        proper = (root + step).to(prior.dtype)
        delta = proper.float() - root
        energy = float(delta.square().sum())
        control, scale = packing.apply_energy(prior, plain[path], energy, 12)
        control_delta = control.float() - root
        physical[dense_key] = {
            "teacher_E": energy,
            "ce_E": float(control_delta.square().sum()),
            "teacher_changed": int(delta.count_nonzero()),
            "ce_changed": int(control_delta.count_nonzero()),
            "folded_delta_cosine": float(
                F.cosine_similarity(delta.flatten(), control_delta.flatten(), dim=0)
            ),
            "control_scale": scale,
        }
        arms[cfg["candidate"]][dense_key] = proper.cpu()
        arms[cfg["control"]][dense_key] = control.cpu()
    losses = {"teacher": primary_track, "ce": plain_track}
    write_json(
        FIT,
        {
            "lock_sha256": sha(LOCK),
            "losses": losses,
            "physical_qk": physical,
            "fit_positions": {k: int(v["labels"].numel()) for k, v in packets.items()},
        },
    )
    packing.ROOT, packing.ART, packing.LOCK = ROOT, ART, LOCK
    packing.export(cfg, locked, arms)


def evaluate(cfg, name, device):
    lock_protocol(cfg)
    decode.ROOT, decode.ART, decode.LOCK = ROOT, ART, LOCK
    decode.lock_protocol = lock_protocol
    decode.evaluate(cfg, name, device)


def report(cfg):
    locked = lock_protocol(cfg)
    models = (*cfg["sources"], cfg["candidate"], cfg["control"])
    metrics = {
        "numeric_math": lambda r: r["task"] == "gsm_diag" and r["correct"],
        "completed_math": lambda r: r["task"] == "gsm_diag" and r["correct"] and r["finish"] != "length",
        "raw_code": lambda r: r["task"] == "mbpp_diag" and r["correct"],
        "signed_code": lambda r: r["task"] == "humaneval" and r["correct"],
        "all_code": lambda r: r["task"] != "gsm_diag" and r["correct"],
    }
    evaluate_sets, passes = {}, []
    for split, entries in locked["evaluation"].items():
        ids = [e["row"]["id"] for e in entries]
        rs, digests, counts = {}, {}, {}
        for name in models:
            path = ROOT / f"{name}_{split}.json"
            a = read_json(path)
            verify(LOCK, a["protocol_sha256"])
            manifest = (
                sources.MODELS / name / "source.json"
                if name in cfg["sources"]
                else ART / name / "fusion.json"
            )
            verify(manifest, a["model_manifest_sha256"])
            rs[name] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in a["rows"]}
            if len(a["rows"]) != len(ids) or set(rs[name]) != set(ids) or not all(a["verification"]["top1"]):
                raise ValueError("a completed generation arm does not match the frozen split")
            digests[name] = sha(path)
        for metric, fn in metrics.items():
            domain = (
                "gsm_diag"
                if metric.endswith("math")
                else "mbpp_diag"
                if metric == "raw_code"
                else "humaneval"
                if metric == "signed_code"
                else None
            )
            used = [
                i
                for i in ids
                if rs[models[0]][i]["task"] == domain
                or (domain is None and rs[models[0]][i]["task"] != "gsm_diag")
            ]
            values = {n: np.asarray([fn(rs[n][i]) for i in used], dtype=np.int8) for n in models}
            counts[metric] = {
                "counts": {n: int(v.sum()) for n, v in values.items()},
                "n": len(used),
                "paired": {},
            }
            samples = np.random.default_rng(cfg["seed"]).integers(
                0, len(used), size=(cfg["bootstrap_reps"], len(used))
            )
            for against in ("olmo-math31", cfg["control"]):
                delta = values[cfg["candidate"]] - values[against]
                percent = 100 * np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
                counts[metric]["paired"][against] = {
                    "delta_pp": float(100 * delta.mean()),
                    "paired_95_pp": percent.tolist(),
                    "gains": int((delta > 0).sum()),
                    "losses": int((delta < 0).sum()),
                }
        difs = {k: v["paired"]["olmo-math31"]["delta_pp"] for k, v in counts.items()}
        passes.append(difs["all_code"] > 0 and min(difs.values()) >= 0)
        evaluate_sets[split] = {"metrics": counts, "receipts": digests, "rows": rs}
    result = {"lock_sha256": sha(LOCK), "eligible_for_formal": all(passes), "evaluation": evaluate_sets}
    write_json(SCORES, result)
    print(
        result["eligible_for_formal"],
        {s: {k: v["counts"] for k, v in value["metrics"].items()} for s, value in evaluate_sets.items()},
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "construct", "evaluate", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        lock = lock_protocol(cfg)
        print("frozen", sha(LOCK), "calibration tokens", lock["fit_unique_tokens"], flush=True)
    elif args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "evaluate":
        evaluate(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
