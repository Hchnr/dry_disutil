"""Test matched Qwen SwiGLU widths and a bounded whole-basis residual fold."""

import argparse
import gc
import math
import shutil
from contextlib import ExitStack
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from compression_nll import collect, load_checkpoint
from olmo2_ffn_variable_budget import allocate_blocks
from report_query_frontier import relative, save as save_csv
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_gqa_value import hash_weight, verified_data
from score_qwen15b_tied_tail import read
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save, task_inputs

REFERENCE = Path("reports/query_compact/qwen15b_gqa_value/plan.json")
ORIGINAL = Path("reports/query_compact/qwen15b_ffn_moment_transfer/development.csv")
ACTIVATION = Path("reports/query_compact/qwen15b_ffn_moment_transfer_512/development/summary.csv")
TRAIN = Path("data/eval/wiki_train.jsonl")
REPORT = Path("reports/query_compact/qwen15b_ffn_ridge_fold")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_ffn_ridge_fold")
ARMS = ("uniform", "allocated", "folded")
TOTAL, WIDTH, HIDDEN, UNIFORM = 28, 8960, 1536, 128
MINIMUM, MAXIMUM, GROUP = 64, 192, 16
RANK_DOCS, FIT_DOCS, PROBE_DOCS, CONTEXT = 8, 4, 4, 256
RIDGE, MAX_DELTA, PROBE_SAVING = 0.10, 0.03, 0.10


def token_hash(rows):
    return digest(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def calibration(source):
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    manifest_path = TRAIN.parent / "manifest.json"
    manifest = read(manifest_path)["wiki_train"]
    if sha256(TRAIN) != manifest["sha256"]:
        raise ValueError("Expected the official frozen WikiText training text")
    train = sorted(read_jsonl(TRAIN), key=lambda row: digest(f"qwen-ffn-ridge-20261219/{row['id']}".encode()).digest())
    windows, ids = [], []
    for doc in train:
        name = doc["id"]
        if not name.startswith("train-") or name in {f"train-{i:04d}" for i in range(4)}:
            continue
        tokens = tokenizer.encode(doc["text"], add_special_tokens=False).ids
        if len(tokens) >= CONTEXT:
            ids.append(name)
            windows.append(tokens[:CONTEXT])
        if len(ids) == RANK_DOCS + FIT_DOCS + PROBE_DOCS:
            break
    if len(ids) != RANK_DOCS + FIT_DOCS + PROBE_DOCS or len(set(ids)) != len(ids):
        raise ValueError("Need sixteen distinct frozen training documents")
    labels = ["rank"] * RANK_DOCS + ["fit"] * FIT_DOCS + ["probe"] * PROBE_DOCS
    return {"path": str(TRAIN), "sha256": sha256(TRAIN), "manifest_sha256": sha256(manifest_path),
            "tokens": len(ids) * CONTEXT, "tokens_sha256": token_hash(windows), "shape": [len(ids), CONTEXT],
            "segments": [{"id": name, "group": group, "offset": 0, "tokens": CONTEXT, "token_sha256": token_hash(row)}
                         for name, group, row in zip(ids, labels, windows, strict=True)]}, windows


def freeze(args):
    prior = read(REFERENCE)
    source = Path(prior["source"])
    configuration = read(source / "config.json")
    if ((configuration["num_hidden_layers"], configuration["intermediate_size"], configuration["hidden_size"])
            != (TOTAL, WIDTH, HIDDEN) or configuration["model_type"] != "qwen2"
            or not configuration["tie_word_embeddings"] or configuration["hidden_act"] != "silu"):
        raise ValueError("Expected the measured tied Qwen2.5-1.5B SwiGLU source")
    data, windows = calibration(source)
    saved = TOTAL * UNIFORM * 3 * HIDDEN
    modules = (Path(__file__), Path("scripts/compression_nll.py"), Path("scripts/olmo2_ffn_variable_budget.py"),
               Path("scripts/score_qwen15b_gqa_value.py"), Path("scripts/report_query_frontier.py"),
               Path("src/drydistill/width_search.py"), Path("src/drydistill/eval_data.py"), Path("src/drydistill/eval_run.py"),
               Path("src/drydistill/eval_score.py"), Path("src/drydistill/eval_report.py"))
    return {**{key: prior[key] for key in ("source", "source_revision", "source_sha256", "teacher_parameters", "development",
                                          "independent", "window", "bootstrap", "paired_ratio_upper")},
            "prior_protocols": {str(p): sha256(p) for p in (REFERENCE, ORIGINAL, ACTIVATION)}, "modeled_layers": TOTAL,
            "parameters": prior["teacher_parameters"] - saved, "saved_parameters": saved, "device": args.device,
            "work": str(args.work), "arms": list(ARMS), "calibration": data,
            "ranking": "mean activation square divided by residual stream squared norm, times down-column squared norm",
            "uniform_removed": UNIFORM, "minimum_per_layer": MINIMUM, "maximum_per_layer": MAXIMUM, "allocation_group": GROUP,
            "fold": {"basis": "all retained SwiGLU features, normalize feature RMS and weight rows by residual RMS",
                     "ridge_fraction_of_mean_dual_diagonal": RIDGE, "column_delta_norm_cap": MAX_DELTA,
                     "minimum_probe_residual_improvement": PROBE_SAVING, "minimum_improved_probe_documents": 3},
            "teacher_body_forwards_for_construction": 1, "teacher_logit_forwards_for_construction": 0, "backward_steps": 0,
            "sources": {str(p): sha256(p) for p in modules}}, windows


@torch.inference_mode()
def capture(net, ids):
    scores, hidden, inv_norms, input_cache, body_calls, logits_calls = {}, {}, {}, {}, [], []

    def observe_body(_module, _args, kwargs):
        body_calls.append(list(kwargs["input_ids"].shape))

    def observe_logits(*_args):
        logits_calls.append(True)

    def attach(index, layer, stack):
        def save_activation(_module, args):
            input_cache[index] = args[0]

        def save_layer(_module, _args, result):
            activation = input_cache.pop(index)
            residual = result[0] if isinstance(result, tuple) else result
            if activation.shape != (*ids.shape, WIDTH) or residual.shape != (*ids.shape, HIDDEN):
                raise ValueError(f"Incorrect FFN body capture shape at layer {index + 1}")
            inverse = residual.float().square().sum(dim=-1).clamp_min(1e-12).rsqrt()
            x = activation[:RANK_DOCS].float() * inverse[:RANK_DOCS, :, None]
            metric = layer.mlp.down_proj.weight.float().square().sum(dim=0)
            scores[index] = (x.square().mean(dim=(0, 1)) * metric).double().cpu()
            hidden[index] = activation[RANK_DOCS:].cpu()
            inv_norms[index] = inverse[RANK_DOCS:].cpu()

        stack.callback(layer.mlp.down_proj.register_forward_pre_hook(save_activation).remove)
        stack.callback(layer.register_forward_hook(save_layer).remove)

    with ExitStack() as stack:
        stack.callback(net.model.register_forward_pre_hook(observe_body, with_kwargs=True).remove)
        stack.callback(net.lm_head.register_forward_pre_hook(observe_logits).remove)
        for index, layer in enumerate(net.model.layers):
            attach(index, layer, stack)
        net.model(input_ids=ids, use_cache=False)
    if input_cache or len(scores) != TOTAL or body_calls != [list(ids.shape)] or logits_calls:
        raise ValueError("Calibration must consist of one fixed teacher body call with no vocabulary projection")
    return scores, hidden, inv_norms, {"body_calls": body_calls, "logit_calls": len(logits_calls)}


def tail_schedule(scores):
    orders = [scores[i].argsort(stable=True)[:MAXIMUM] for i in range(TOTAL)]
    costs = [scores[i][order[MINIMUM:]].view(-1, GROUP).sum(-1).tolist() for i, order in enumerate(orders)]
    counts = allocate_blocks(costs, TOTAL * (UNIFORM - MINIMUM) // GROUP)
    deleted = [MINIMUM + count * GROUP for count in counts]
    if sum(deleted) != TOTAL * UNIFORM or len(set(deleted)) < 2:
        raise ValueError("The chosen layer-aware schedule must be variable and physically equal in size")
    masks, audit = [], []
    for i, (order, budget) in enumerate(zip(orders, deleted, strict=True)):
        masks.append({arm: order[:n].sort().values for arm, n in (("uniform", UNIFORM), ("allocated", budget))})
        score = scores[i]
        audit.append({"layer": i + 1, "uniform_dropped": UNIFORM, "allocated_dropped": budget,
                      "all_channel_risk": float(score.sum()), "uniform_tail_risk": float(score[order[:UNIFORM]].sum()),
                      "allocated_tail_risk": float(score[order[:budget]].sum())})
    return masks, audit


@torch.inference_mode()
def fold(all_activation, inverse, all_down, keep, drop, device):
    h, w = all_activation.to(device), inverse.to(device)
    down, keep, drop = all_down.to(device), keep.to(device), drop.to(device)
    reduced = h.index_select(-1, keep)
    train = reduced[:FIT_DOCS].flatten(0, 1).float()
    scale = w[:FIT_DOCS].flatten()
    features = train * scale[:, None]
    feature_rms = features.square().mean(dim=0).sqrt().clamp_min(1e-8)
    basis = features / feature_rms
    error = linear(h[:FIT_DOCS].index_select(-1, drop).flatten(0, 1).float(), down[:, drop].float()) * scale[:, None]
    kernel = basis @ basis.T
    lam = RIDGE * kernel.diagonal().mean()
    kernel.diagonal().add_(lam)
    beta = torch.cholesky_solve(error, torch.linalg.cholesky(kernel))
    delta = (basis.T @ beta / feature_rms[:, None]).T.contiguous()
    original = down.index_select(1, keep)
    limit = MAX_DELTA * original.float().norm(dim=0)
    magnitude = delta.norm(dim=0)
    factor = (limit / magnitude.clamp_min(1e-20)).clamp_max(1)
    candidate = (original.float() + delta * factor).to(torch.bfloat16)
    if not candidate.isfinite().all():
        raise ValueError("Nonfinite proposed calibrated down projection")
    before = linear(h, down).float()
    raw = linear(reduced, original).float()
    proposed = linear(reduced, candidate).float()
    dimensions = (1, 2)
    first = ((before - raw).square() * w[:, :, None].square()).sum(dim=dimensions).double()
    second = ((before - proposed).square() * w[:, :, None].square()).sum(dim=dimensions).double()
    a, b = first[FIT_DOCS:], second[FIT_DOCS:]
    improvements = float(1 - b.sum() / a.sum().clamp_min(1e-24))
    better = int((b < a).sum())
    accepted = bool(a.sum() > 0 and improvements >= PROBE_SAVING and better >= 3)
    output = candidate if accepted else original
    return output.cpu(), {"accepted": accepted, "fit_dual_rank_bound": basis.size(0), "ridge": float(lam),
                          "proposed_clipped_columns": int((factor < 1).sum()), "changed_columns": int((output != original).any(0).sum()),
                          "delta_relative_frobenius": float((output.float() - original.float()).norm() / original.float().norm()),
                          "fit_before": float(first[:FIT_DOCS].sum()), "fit_after": float(second[:FIT_DOCS].sum()),
                          "probe_before": a.tolist(), "probe_proposal": b.tolist(),
                          "probe_actual": (b if accepted else a).tolist(), "probe_documents_improved": better,
                          "probe_proposed_improvement": improvements}


def retain(removed):
    mask = torch.ones(WIDTH, dtype=torch.bool)
    mask[removed] = False
    return mask.nonzero().flatten()


def publish(args, plan, plan_path, state, masks, folds):
    source = Path(plan["source"])
    entries = {}
    config = read(source / "config.json")
    for arm in ARMS:
        path = args.work / arm
        path.mkdir(exist_ok=True)
        raw_name = "allocated" if arm == "folded" else arm
        widths, records, updated = [], [], dict(state)
        for i, removed in enumerate(masks):
            kept = retain(removed[raw_name])
            widths.append(len(kept))
            stem = f"model.layers.{i}.mlp."
            records.append({"layer": i + 1, "dropped": removed[raw_name].tolist(), "width": len(kept)})
            for name, axis in (("gate_proj.weight", 0), ("up_proj.weight", 0), ("down_proj.weight", 1)):
                key = stem + name
                updated[key] = folds[i] if arm == "folded" and axis == 1 else state[key].index_select(axis, kept)
        if any(len(set(r["dropped"])) != WIDTH - w for r, w in zip(records, widths, strict=True)):
            raise ValueError("Nonphysical duplicate FFN indices")
        cfg = {**config, "intermediate_size": WIDTH - UNIFORM}
        if arm != "uniform":
            cfg["intermediate_sizes"] = widths
        save(path / "config.json", cfg)
        for name in ("tokenizer.json", "generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
            shutil.copyfile(source / name, path / name)
        output = path / "model.safetensors"
        temporary = output.with_suffix(".partial")
        save_file(updated, temporary, metadata={"format": "pt"})
        temporary.replace(output)
        with safe_open(output, framework="pt") as physical:
            count = sum(math.prod(physical.get_slice(name).get_shape()) for name in physical.keys())
            if (count != plan["parameters"] or set(physical.keys()) != set(state) or "lm_head.weight" in physical.keys()
                    or any(not physical.get_tensor(name).equal(value) for name, value in updated.items())):
                raise ValueError(f"The serialized {arm} changed parameters, vocabulary tie, or BF16 weights")
        record = {"plan_sha256": sha256(plan_path), "parameters": count, "widths": widths,
                  "model_sha256": hash_weight(output), "calibration_tokens": plan["calibration"]["tokens"],
                  "unchanged_non_ffn_tensors": len(state) - 3 * TOTAL, "layers": records}
        save(path / "mapping.json", record)
        net = load_checkpoint(path, args.device)
        if (sum(p.numel() for p in net.parameters()) != count or net.get_input_embeddings().weight is not net.lm_head.weight
                or [layer.mlp.down_proj.in_features for layer in net.model.layers] != widths or net.dtype != torch.bfloat16):
            raise ValueError(f"The normal {arm} loader lost BF16, exact widths or the physical vocabulary tie")
        probe_input = torch.arange(13, device=args.device)[None] + 120
        if not net(probe_input, use_cache=False, logits_to_keep=1).logits.isfinite().all():
            raise ValueError("The reloaded native FFN did not produce finite logits")
        del net, updated
        entries[arm] = {name: sha256(path / name) for name in ("config.json", "mapping.json", "tokenizer.json")}
        entries[arm]["model.safetensors"] = record["model_sha256"]
        print("Qwen physical FFN export", arm, count, record["model_sha256"], flush=True)
    save(args.report / "construction.json", {"plan_sha256": sha256(plan_path), "arms": entries})


@torch.inference_mode()
def build(args, plan, plan_path, windows):
    source = Path(plan["source"])
    net = load_checkpoint(source, args.device)
    ids = torch.tensor(windows, device=args.device)
    scores, features, inverse, calls = capture(net, ids)
    del net
    gc.collect()
    state = load_file(source / "model.safetensors")
    masks, allocation = tail_schedule(scores)
    repaired, details = [], []
    for i, options in enumerate(masks):
        omitted = options["allocated"]
        down = state[f"model.layers.{i}.mlp.down_proj.weight"]
        output, row = fold(features.pop(i), inverse.pop(i), down, retain(omitted), omitted, args.device)
        repaired.append(output)
        details.append({"layer": i + 1, **row})
        print("Qwen fold", i + 1, len(omitted), row["accepted"], row["probe_proposed_improvement"], flush=True)
    save_csv(args.report / "allocation.csv", allocation)
    save(args.report / "calibration_audit.json", {"plan_sha256": sha256(plan_path), "calls": calls, "layers": details})
    publish(args, plan, plan_path, state, masks, repaired)


@torch.inference_mode()
def measure(args, plan, stage, arms):
    destination = args.report / stage
    destination.mkdir(exist_ok=True)
    raw = args.work / "raw" / stage
    tokenizer_path = Path(plan["source"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    settings = plan["window"]
    rows, documents, pairs = [], [], []
    for label, spec in plan[stage].items():
        task, corpus = spec["task"], verified_data(spec)
        folder = Path(spec["data"])
        prepared = task_inputs(folder, task, tokenizer, {"context_length": settings["context"]},
                               {"tokens_per_batch": settings["tokens_per_batch"]}, None)
        collect_args = SimpleNamespace(**settings, olmo_layer_rope=False, device=args.device, output=raw / label)
        if stage == "development":
            teacher_path = Path(spec["teacher_cache"])
            if any(sha256(teacher_path / name) != val for name, val in spec["teacher_files"].items()):
                raise ValueError("The frozen original teacher development score changed")
        else:
            collect(collect_args, task, corpus, sha256(tokenizer_path), prepared, "teacher", Path(plan["source"]))
            teacher_path = collect_args.output / "teacher"
        frozen, original = read_run(teacher_path)
        teacher = original[task]
        docs = {"teacher": teacher}
        for name in arms:
            collect(collect_args, task, corpus, sha256(tokenizer_path), prepared, name, args.work / name)
            meta, scores = read_run(collect_args.output / name)
            docs[name] = scores[task]
            if (any(meta[key] != frozen[key] for key in ("protocol", "tokenizer_sha256", "data"))
                    or meta["parameters"] != plan["parameters"] or frozen["parameters"] != plan["teacher_parameters"]
                    or [(r["id"], r["tokens"]) for r in docs[name]] != [(r["id"], r["tokens"]) for r in teacher]):
                raise ValueError(f"Unmatched teacher or BF16 candidate corpus for {label}/{name}")
        for name, values in docs.items():
            ppl, delta, lo, hi = relative(values, teacher)
            rows.append({"cohort": label, "arm": name, "documents": len(values), "tokens": sum(r["tokens"] for r in values),
                         "parameters": plan["teacher_parameters" if name == "teacher" else "parameters"],
                         "ppl": ppl, "relative_percent": delta, "lower": lo, "upper": hi})
        for name, reference in (("allocated", "uniform"), ("folded", "allocated"), ("folded", "uniform")):
            if name in docs and reference in docs:
                _, delta, lo, hi = relative(docs[name], docs[reference])
                pairs.append({"cohort": label, "arm": name, "reference": reference, "relative_percent": delta,
                              "lower": lo, "upper": hi})
        for i, item in enumerate(teacher):
            documents.append({"cohort": label, "id": item["id"], "tokens": item["tokens"],
                              **{f"{name}_nll": values[i]["nll"] for name, values in docs.items()}})
    save_csv(destination / "summary.csv", rows)
    save_csv(destination / "per_document.csv", documents)
    if pairs:
        save_csv(destination / "paired_same_budget.csv", pairs)
    cutoff = 100 * (plan["paired_ratio_upper"] - 1)
    largest = {name: max(r["upper"] for r in rows if r["arm"] == name) for name in arms}
    accepted = [name for name in arms if largest[name] <= cutoff]
    save(destination / "decision.json", {"tested": list(arms), "passed": accepted, "largest_upper_percent": largest,
         "upper_percent_limit": cutoff, "summary_sha256": sha256(destination / "summary.csv"),
         "per_document_sha256": sha256(destination / "per_document.csv")})
    print("Qwen FFN stage", stage, accepted, largest, flush=True)
    return accepted


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.report / "plan.json"
    plan, windows = freeze(args)
    if path.exists() and read(path) != plan:
        raise ValueError("Changed the frozen Qwen FFN protocol")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    if any(hash_weight(Path(plan["source"]) / filename) != fingerprint for filename, fingerprint in plan["source_sha256"].items()):
        raise ValueError("Changed official Qwen source model")
    physical = args.report / "construction.json"
    if not physical.exists():
        build(args, plan, path, windows)
    record = read(physical)
    if (record["plan_sha256"] != sha256(path) or set(record["arms"]) != set(ARMS)
            or any(hash_weight(args.work / arm / name) != value for arm, files in record["arms"].items() for name, value in files.items())):
        raise ValueError("Changed registered physical FFN artifacts")
    accepted = measure(args, plan, "development", ARMS)
    if accepted:
        measure(args, plan, "independent", accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", default="cuda:6", choices=("cuda:6",))
    run(parser.parse_args())
