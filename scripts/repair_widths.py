"""Refit narrowed FFN out-projections while preserving the original weight in unseen directions."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from drydistill.prefix_compress import fit_retained, strata
from drydistill.single_export import Student, clock, common_state, file_hash
from drydistill.single_probe import capture, dump, inputs, load, projections
from drydistill.width_search import predictor


@contextmanager
def patch_down(net, fix, strength):
    handles = []
    try:
        for i, (index, prior, correction) in fix.items():
            mlp = net.model.layers[i].mlp
            updated = (prior.float()[None] + strength * correction).to(prior.dtype).contiguous()

            def hook(_layer, args, _output, keep=index, weight=updated):
                return torch.bmm(args[0].index_select(-1, keep), weight.transpose(1, 2))

            handles.append(mlp.down_proj.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def run(args):
    torch.cuda.set_device(args.device)
    mapping = json.loads((args.checkpoint / "mapping.json").read_text())
    cfg = json.loads(Path("configs/single.json").read_text())
    cfg["models"]["teacher"] = {"path": str(args.teacher)}
    cfg["segment_seed"] = mapping["config"]["segment_seed"]
    if mapping["calibration_segments"] != 4 or mapping["config"].get("synthetic_mode"):
        raise ValueError("This compensation experiment expects four real calibration windows")
    net, tok = load("teacher", cfg, args.device)
    if file_hash(args.teacher / "tokenizer.json") != file_hash(args.checkpoint / "tokenizer.json"):
        raise ValueError("Checkpoint and teacher tokenizers differ")
    ids, _ = inputs(cfg, tok, "train", args.device)
    ids = ids[:4]
    digest = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
    if mapping["calibration_raw_sha256"] != digest:
        raise ValueError("Calibration tokens differ from the width search")
    depth = len(net.model.layers)
    switches = [mapping["layers_zero_based"][str(i)] for i in range(depth)]
    widths = [len(s["keep"]) for s in switches]
    if (
        sum(widths) * 3 * net.config.hidden_size
        + sum(p.numel() for name, p in net.named_parameters() if ".mlp." not in name)
        != mapping["parameters"]
    ):
        raise ValueError("Teacher dimensions do not agree with the mapped parameter budget")
    start = clock(args.device)
    teacher_h = capture(net, list(range(depth)), ids, 4)
    length = ids.shape[1]
    sample_positions = torch.tensor([0, 7, 31, *range(63, length, 64)], device=args.device)
    teacher = predictor(net, ids, sample_positions)
    p_teacher = teacher.exp()
    fold, final, keep = {}, {}, {}
    rows = torch.arange(len(ids), device=args.device)
    for i, layer in enumerate(net.model.layers):
        _, _, down, _ = projections(layer, True)
        index = torch.tensor(switches[i]["keep"], device=args.device, dtype=torch.long)
        keep[i] = index
        if len(index) == down.shape[1]:
            continue
        prior = down.index_select(1, index).contiguous()
        activations = teacher_h[i].to(args.device, dtype=torch.float64).reshape(len(ids), length, -1)

        def estimate(h, index=index, matrix=down):
            p, b = strata(h.flatten(0, 1), length)
            update, _ = fit_retained(p, b, matrix, index, "all", args.ridge)
            return update.float()

        replicas = [estimate(activations[rows != d]) - prior.float() for d in rows.tolist()]
        fold[i] = (index, prior, torch.stack(replicas))
        final[i] = estimate(activations) - prior.float()
        print(f"repair fitted layer {i + 1}/{depth}", flush=True)

    strength_grid = [0.0, 0.25, 0.5, 1.0]
    risks = {}
    for alpha in strength_grid:
        with patch_down(net, fold, alpha):
            student = predictor(net, ids, sample_positions)
        delta = (p_teacher * (teacher - student)).sum(dim=-1).mean(dim=-1)
        risks[alpha] = {"kl": delta.mean().item(), "per_document_kl": delta.tolist()}
        print(alpha, risks[alpha]["kl"], flush=True)
    best = min(strength_grid, key=lambda alpha: (risks[alpha]["kl"], alpha))
    timing = clock(args.device) - start
    info = {"batches": len(strength_grid) + 2, "seconds": timing, "sha256": digest}
    common = common_state(net)
    records = {}
    tags = {"chosen": best, "full": 1.0}
    for name, alpha in tags.items():
        tag = f"{args.checkpoint.name}_prior_ridge{args.ridge:g}_{name}"
        student_width = widths[0] if len(set(widths)) == 1 else widths
        student = Student(tag, student_width, 4)
        for i, layer in enumerate(net.model.layers):
            g, u, down, _ = projections(layer, True)
            t = clock(args.device)
            keep_ids = keep[i]
            new_down = down[:, keep_ids]
            if i in final:
                new_down = (new_down.float() + alpha * final[i]).to(down.dtype)
            student.add(
                i, (g[keep_ids], u[keep_ids], new_down), {"keep": keep_ids.tolist(), "strength": alpha}, t
            )
        data = {
            **cfg,
            "repair": {
                "mapped_from": str(args.checkpoint),
                "mapped_from_sha256": file_hash(args.checkpoint / "mapping.json"),
                "ridge": args.ridge,
                "strength": alpha,
                "calibration_kl": risks,
            },
        }
        records[name] = student.save(args.output, common, data, args.teacher, info)
    dump(
        args.results / f"{args.checkpoint.name}_prior_ridge{args.ridge:g}.json",
        {
            "source": mapping["name"],
            "chosen_strength": best,
            "kl": risks,
            "checkpoints": records,
            "calibration": info,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=0.1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("artifacts/width_repair"))
    parser.add_argument("--results", type=Path, default=Path("results/width_repair"))
    run(parser.parse_args())
