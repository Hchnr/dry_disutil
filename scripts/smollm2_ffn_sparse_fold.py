"""Hold the entire SmolLM2 vocabulary fixed and test matched sparse FFN folding."""

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import compare, source_plan
from prepare_olmo_bpe_context_risk import calibration_inputs
from report_query_frontier import save as save_table
from smollm2_context_vocab_transfer import EMBED, check_runtime, score, write_tied

from drydistill.single_export import file_hash
from drydistill.single_probe import dump


ARMS = ("teacher", "no_fold", "fold")
PROJECTIONS = {"gate_proj": 0, "up_proj": 0, "down_proj": 1}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "special_tokens_map.json")


def same_sign_cosines(x, y):
    x_unit = torch.nn.functional.normalize(x, dim=1)
    y_unit = torch.nn.functional.normalize(y, dim=1)
    cos = x_unit.transpose(1, 2) @ y_unit
    same = (cos > 0).all(dim=0) | (cos < 0).all(dim=0)
    return cos.abs().amin(dim=0) * same


def ridge_fold(activations, outputs, down, keep, drop, params):
    """Fit sparse channel surrogates on three documents and audit BF16 replay on the fourth."""
    inv_scale = outputs.float().square().sum(-1).clamp_min(1e-12).rsqrt()
    train = activations[:-1].float() * inv_scale[:-1, :, None]
    kept = train.index_select(-1, keep)
    cut = train.index_select(-1, drop)
    strengths = same_sign_cosines(kept, cut).T
    neighbours = strengths.argsort(dim=-1, descending=True, stable=True)[:, :params["neighbours"]]
    active = strengths.gather(1, neighbours) > 0
    x, y = kept.flatten(0, 1), cut.flatten(0, 1)
    x_norm = x.square().sum(dim=0).clamp_min(1e-20).sqrt()
    y_norm = y.square().sum(dim=0).clamp_min(1e-20).sqrt()
    z = (x / x_norm)[:, neighbours].permute(1, 0, 2) * active[:, None, :]
    u = (y / y_norm).T.unsqueeze(-1)
    xt = z.transpose(1, 2)
    gram = xt @ z
    gram.diagonal(dim1=-2, dim2=-1).add_(params["ridge"])
    beta = torch.linalg.solve(gram, xt @ u).squeeze(-1)
    beta = beta * y_norm[:, None] / x_norm[neighbours]
    # Accumulate by an explicit fixed sum over removed channels and neighbours.
    routing = torch.nn.functional.one_hot(neighbours, num_classes=len(keep)).float() * beta[:, :, None]
    delta = down.float().index_select(1, drop) @ routing.sum(dim=1)
    target = down.index_select(1, keep)
    max_delta = params["column_cap_fraction"] * target.float().norm(dim=0)
    norms = delta.norm(dim=0)
    delta *= (max_delta / norms.clamp_min(1e-20)).clamp(max=1)
    candidate = (target.float() + delta).to(torch.bfloat16)
    replay = activations[-1]
    raw = torch.nn.functional.linear(replay, down).float()
    compact_h = replay.index_select(-1, keep)
    direct = torch.nn.functional.linear(compact_h, target).float()
    folded = torch.nn.functional.linear(compact_h, candidate).float()
    before = float(((direct - raw).square().sum(-1) * inv_scale[-1].square()).mean())
    after = float(((folded - raw).square().sum(-1) * inv_scale[-1].square()).mean())
    accept = before > 0 and after <= (1 - params["minimum_relative_replay_improvement"]) * before
    final = candidate if accept else target
    return final.cpu(), {
        "accepted": accept, "raw_cut_relative_block_mse": before, "proposed_fold_relative_block_mse": after,
        "final_fold_relative_block_mse": after if accept else before, "nonzero_sparse_edges": int(active.sum()),
        "column_capped_fraction": float((norms > max_delta).float().mean()),
        "written_delta_relative_frobenius": float((final.float() - target.float()).norm() / target.float().norm()),
    }


@torch.inference_mode()
def capture_repairs(net, sequences, cuts, spec, device):
    tokens = torch.tensor(sequences, dtype=torch.long, device=device)
    collected, handles = [], []
    for layer, (kept, gone) in zip(net.model.layers, cuts, strict=True):
        memory = {}

        def prehook(_module, args, cache=memory):
            cache["h"] = args[0]

        def hook(_module, _args, out, cache=memory, down=layer.mlp.down_proj.weight, ki=kept, ri=gone):
            out = out[0] if isinstance(out, tuple) else out
            h = cache.pop("h")
            if h.shape[:2] != tokens.shape or out.shape[:2] != tokens.shape or h.dtype != torch.bfloat16:
                raise ValueError("Mismatched calibration context or BF16 capture")
            collected.append(ridge_fold(h, out, down, ki.to(device), ri.to(device), spec))

        handles.append(layer.mlp.down_proj.register_forward_pre_hook(prehook))
        handles.append(layer.register_forward_hook(hook))
    try:
        net.model(input_ids=tokens, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if len(collected) != len(cuts):
        raise ValueError("Not every layer produced a calibrated repair")
    return collected


@torch.inference_mode()
def export(plan_path, device):
    plan = source_plan(plan_path)
    start = time.perf_counter()
    source = Path(plan["teacher"]["path"])
    cfg = json.loads((source / "config.json").read_text())
    generation = json.loads((source / "generation_config.json").read_text())
    order = json.loads(Path(plan["frozen_ffn_order"]).read_text())["layerwise_nested_removed_order"]
    count, width, channels = cfg["num_hidden_layers"], cfg["intermediate_size"], plan["removed_ffn_channels"]
    quotas = [((layer + 1) * channels) // count - (layer * channels) // count for layer in range(count)]
    cuts = []
    for ranking, n in zip(order, quotas, strict=True):
        drop = set(ranking[:n])
        if len(drop) != n or not drop <= set(range(width)):
            raise ValueError("Invalid nested frozen ranking")
        cuts.append((torch.tensor(sorted(set(range(width)) - drop)), torch.tensor(sorted(drop))))
    parameters = plan["teacher"]["parameters"] - channels * 3 * cfg["hidden_size"]
    if parameters != plan["expected_parameters"] or sum(quotas) != channels:
        raise ValueError("Failed to match the one-channel physical budget")
    if any(Path(path).exists() for path in plan["outputs"].values()):
        raise ValueError("The fixed output paths must start empty")
    sequences, receipts = calibration_inputs(source / "tokenizer.json", plan["calibration"])
    net = load_checkpoint(source, device)
    check_runtime(net, plan["teacher"]["parameters"])
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    repaired = capture_repairs(net, sequences, cuts, plan["fold"], device)
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    state = load_file(source / "model.safetensors")
    sliced = dict(state)
    for index, (keep, _) in enumerate(cuts):
        for proj, dim in PROJECTIONS.items():
            name = f"model.layers.{index}.mlp.{proj}.weight"
            sliced[name] = state[name].index_select(dim, keep)
    native = list(range(cfg["vocab_size"]))
    widths = [width - n for n in quotas]
    result = {}
    for arm, dst in plan["outputs"].items():
        target = Path(dst)
        physical = dict(sliced)
        if arm == "fold":
            for index, (down, measurement) in enumerate(repaired):
                if measurement["accepted"]:
                    physical[f"model.layers.{index}.mlp.down_proj.weight"] = down
        metadata = {
            "plan_sha256": file_hash(plan_path), "arm": arm, "original_parameters": plan["teacher"]["parameters"],
            "parameters": parameters, "global_channels_removed": channels, "ffn_widths": widths,
            "ffn_calibration_positions": sum(map(len, sequences)), "unique_new_tokens_this_round": 0,
            "this_round_forward_count": 1 if arm == "fold" else 0, "backward_passes": 0,
            "original_vocabulary_retained_exact": torch.equal(physical[EMBED], state[EMBED]),
        }
        model_sha = write_tied(source, target, physical, {**cfg, "intermediate_sizes": widths}, generation, native, [], metadata)
        for name in TOKENIZER_FILES:
            shutil.copyfile(source / name, target / name)
            if file_hash(source / name) != file_hash(target / name):
                raise ValueError(f"Original tokenizer file differs: {name}")
        copy = load_checkpoint(target, device)
        check_runtime(copy, parameters)
        if [m.mlp.down_proj.weight.shape[-1] for m in copy.model.layers] != widths:
            raise ValueError("Runtime FFN widths differ from the physical schedule")
        del copy
        result[arm] = {**metadata, "weights_sha256": model_sha, "runtime_tied_shared_storage": True}
    dump(plan_path.parent / "construction.json", {
        "plan_sha256": file_hash(plan_path), "teacher_training_documents": receipts, "checkpoints": result,
        "listener_forward_and_fold_seconds": seconds, "peak_cuda_allocated_bytes": peak,
        "construction_seconds": time.perf_counter() - start,
        "per_layer": [{"layer": index, "removed_ids": drop.tolist(), **entry[1]}
                      for index, ((_, drop), entry) in enumerate(zip(cuts, repaired, strict=True))],
    })


def seal(plan_path, stage):
    plan = source_plan(plan_path)
    folder = plan_path.parent / stage
    output = folder / "evaluation.json"
    if output.exists():
        raise ValueError("This evaluation stage is already sealed")
    construction = json.loads((plan_path.parent / "construction.json").read_text())
    if construction["plan_sha256"] != file_hash(plan_path):
        raise ValueError("The exported model has the wrong plan")
    models = {"teacher": plan["teacher"]}
    default_files = ("config.json", "generation_config.json", "mapping.json", "model.safetensors", "merge_graph.json", "visibility.json")
    for arm, path in plan["outputs"].items():
        files = {name: file_hash(Path(path) / name) for name in (*default_files, *TOKENIZER_FILES)}
        if files["model.safetensors"] != construction["checkpoints"][arm]["weights_sha256"]:
            raise ValueError(f"Changed checkpoint: {arm}")
        models[arm] = {"path": path, "files": files, "parameters": plan["expected_parameters"]}
    checks = {**plan["checksums"], str(plan_path): file_hash(plan_path)}
    if stage == "holdout":
        dev = plan_path.parent / "development"
        decision = json.loads((dev / "decision.json").read_text())
        old = json.loads((dev / "evaluation.json").read_text())
        if (not decision["admitted"] or decision["evaluation_sha256"] != file_hash(dev / "evaluation.json")
                or old["models"] != models):
            raise ValueError("The fixed development quality gate did not admit this immutable candidate")
        checks[str(dev / "decision.json")] = file_hash(dev / "decision.json")
    corpora = plan[stage]
    folder.mkdir(parents=True, exist_ok=True)
    dump(output, {"models": models, "corpora": corpora, "checksums": checks,
                  **{name: plan[name] for name in ("byte_limit", "context", "tokens_per_batch", "upper_bound_percent")}})


def summarize(plan_path):
    plan = source_plan(plan_path)
    folder = plan_path.parent
    results, docs = [], []
    evaluation_sha = file_hash(plan_path)
    evidence = {arm: json.loads((folder / f"{arm}.json").read_text()) for arm in ARMS}
    if any(row["plan_sha256"] != evaluation_sha or not row["tied_runtime_alias"] for row in evidence.values()):
        raise ValueError("Unexpected evaluation ancestry or weight alias")
    for cohort, meta in plan["corpora"].items():
        group = {arm: run["cohorts"][cohort] for arm, run in evidence.items()}
        for name, ref in (("no_fold", "teacher"), ("fold", "teacher"), ("fold", "no_fold")):
            a, b = group[name], group[ref]
            if len(a) != meta["documents"] or any(x["utf8_sha256"] != y["utf8_sha256"] or x["changed"] or y["changed"]
                    or x["tokens"] != y["tokens"] for x, y in zip(a, b, strict=True)):
                raise ValueError("The exact native input sequence does not pair")
            bits, diff, low, high = compare(a, b)
            print(cohort, name, ref, f"{diff:+.6f}% [{low:+.6f}%, {high:+.6f}%]", flush=True)
            results.append({"cohort": cohort, "name": name, "reference": ref, "documents": len(a), "bits_per_byte": bits,
                            "change_percent": diff, "lower": low, "upper": high, "tokens": sum(x["tokens"] for x in a)})
        docs.extend({"cohort": cohort, "name": arm, **row} for arm, rows in group.items() for row in rows)
    upper = {row["cohort"]: row["upper"] for row in results if (row["name"], row["reference"]) == ("fold", "teacher")}
    threshold = plan["upper_bound_percent"]
    save_table(folder / "summary.csv", results)
    save_table(folder / "per_document.csv", docs)
    dump(folder / "decision.json", {"evaluation_sha256": evaluation_sha, "upper_by_cohort": upper,
                                    "threshold": threshold, "admitted": all(value <= threshold for value in upper.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "seal", "score", "summarize"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2", choices=("cuda:2", "cuda:3"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--stage", choices=("development", "holdout"), default="development")
    args = parser.parse_args()
    if args.action == "export":
        export(args.plan, args.device)
    elif args.action == "seal":
        seal(args.plan, args.stage)
    elif args.action == "score":
        if not args.arm:
            parser.error("--arm is required for scoring")
        score(args.plan, args.arm, args.device)
    else:
        summarize(args.plan)


if __name__ == "__main__":
    main()
