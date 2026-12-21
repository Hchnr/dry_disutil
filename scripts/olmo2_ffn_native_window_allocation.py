"""Select a physical OLMo 2 FFN budget by native worst-window response."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
import gc
import itertools
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import olmo2_plane_validation as native
from score_olmo2_ffn_variable_budget import load_variable
from drydistill.eval_data import sha256
from drydistill.eval_run import save


ROOT = Path("reports/query_compact")
WORK = Path("/tmp/dry_disutil_20261218/olmo2_7b/ffn_native_window_allocation")
REPORT = ROOT / "olmo2_ffn_native_window_allocation"
PARENT_NAME = "ffn_diagonal_propagation_4pct"
PARENT = WORK.parent / PARENT_NAME
PARENT_RESULTS = Path("results/olmo2_ffn_diagonal_propagation")
PARENT_REPORT = ROOT / "olmo2_ffn_diagonal_propagation"
PARENT_GENERAL = ROOT / "olmo2_diagonal_general_quality"
OUT = WORK / "ffn_window_alloc_1024"
SOURCE_WIDTH, HIDDEN = 10_752, 4096
PARENT_PARAMS, TEACHER_PARAMS = 7_004_286_976, 7_298_617_344
GROUPS = tuple(tuple(range(4 * group, 4 * (group + 1))) for group in range(8))
DOSES = (16, 32, 48)
CHANNELS = 1024
TARGET = PARENT_PARAMS - CHANNELS * 3 * HIDDEN
DOMAINS = ("pg19_train", "c4_train")
BOUNDS = (0.002, 0.012, 0.003)
TRAIN_FIT = ROOT / "olmo3_vocab_paired_parent/value_head_response_fold/protocol.json"
TRAIN_CHECK = ROOT / "olmo3_vocab_paired_parent/value_head_response_single31/protocol.json"
TOKENIZER = Path("data/models/olmo2-7b/tokenizer.json")


def read(path):
    return json.loads(path.read_text())


def stable_save(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Previously frozen artifact changed: {path}")
    else:
        save(path, value)


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    parent = read(PARENT_GENERAL / "protocol.json")
    qualification = read(PARENT_GENERAL / "quality_gate_decisions.json")[PARENT_NAME]
    old_holdout = read(PARENT_REPORT / "holdout/decision.json")
    files = parent["frozen_files"][PARENT_NAME]
    if (qualification["qualification"] != "pass" or PARENT_NAME not in old_holdout["passed"]
            or qualification["parameters"] != PARENT_PARAMS
            or files["tokenizer.json"]["sha256"] != sha256(TOKENIZER)):
        raise ValueError("The registered same-tokenizer parent must have previously passed all original gates")
    for key in ("config.json", "tokenizer.json", "mapping.json"):
        if sha256(PARENT / key) != files[key]["sha256"]:
            raise ValueError(f"Changed parent file {key}")
    if read(PARENT / "mapping.json")["model_sha256"] != files["model.safetensors"]["sha256"]:
        raise ValueError("Changed original weight receipt")
    fit = read(TRAIN_FIT)["windows"]["fit"]
    check = read(TRAIN_CHECK)["training_windows"]
    for split in (fit, check):
        if len({r["id"] for r in split}) != len(split) or any(r["domain"] not in DOMAINS for r in split):
            raise ValueError("Expected independent official PG19 and C4 TRAIN documents")
    for field in ("id", "source_sha256", "host"):
        if {r[field] for r in fit if field in r} & {r[field] for r in check if field in r}:
            raise ValueError(f"TRAIN overlap in {field}")
    pins = (Path(__file__), Path(native.__file__), Path(__file__).with_name("score_olmo2_ffn_variable_budget.py"),
            TRAIN_FIT, TRAIN_CHECK, TOKENIZER, PARENT_REPORT / "plan.json", PARENT_REPORT / "holdout/decision.json",
            PARENT_GENERAL / "protocol.json", PARENT_GENERAL / "quality_gate_decisions.json")
    plan = {"source_sha256": {str(p): sha256(p) for p in pins}, "parent_files": files,
            "fit": fit, "check": check, "parent_parameters": PARENT_PARAMS, "parameters": TARGET,
            "teacher_parameters": TEACHER_PARAMS, "depth_groups": [list(g) for g in GROUPS],
            "channel_doses_per_layer": list(DOSES), "budget_channels": CHANNELS, "gate_bounds": list(BOUNDS),
            "ranking": "Native BF16 down inputs and raw down outputs. For each document estimate normalized channel "
            "activation energy by mean plus 0.20 times per-token peak, weighted by squared RMS-gain-scaled down column. "
            "Normalize each domain by its across-direction median for comparability and rank by the worst document.",
            "allocation": "Score each of the 24 depth-by-dose arms by original full-vocabulary native FIT NLL and KL. "
            "Exhaustively assign doses at fixed 1024 channels by minimizing worst-domain top-three document mean, "
            "then overall worst document, then mean KL approximated by adding each scope's independent response. "
            "Exactly re-run both this allocation and a fixed equal 32-per-layer control as combined-width models. "
            "Pick one passing arm by the same priority on exact responses. No re-selection using TRAIN CHECK.",
            "admission": "Absolute increase over the qualified parent in per-domain document mean NLL, worst document NLL, "
            "and document mean full-vocabulary KL must stay within the frozen bounds at both FIT and independent TRAIN. "
            "The one frozen native BF16 candidate may then enter both original development and held language panels and "
            "the full original utility gate. Failure preserves later stages."}
    stable_save(REPORT / "protocol.json", plan)
    return plan


@contextmanager
def lease(device):
    with (WORK.parents[0].parent / f"cuda{device.index}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def logits(model, row):
    device = model.model.embed_tokens.weight.device
    ids = torch.tensor([row["ids"]], device=device)
    count = ids.shape[-1] - 1
    scores = model(input_ids=ids[:, :-1].contiguous(), use_cache=False, logits_to_keep=(count + 1) // 2).logits
    targets = ids[:, count // 2 + 1:].unsqueeze(-1)
    if scores.shape[-2] != targets.shape[-2] or scores.dtype != torch.bfloat16:
        raise ValueError("Expected a native BF16 suffix with exactly paired targets")
    return scores.float().log_softmax(-1), targets


def capture(model, rows, depths):
    evidence, hooks, gold = {d: [] for d in depths}, {}, {}
    domain = None

    def hook(index, args, output):
        features = args[0][0, args[0].shape[1] // 2:].float()
        projected = output[0, output.shape[1] // 2:].float() * gains[index]
        power = features.square() / projected.square().sum(-1, keepdim=True).clamp_min(1e-8)
        evidence[index].append((domain, ((power.mean(0) + 0.2 * power.amax(0)) * norms[index]).cpu()))

    gains = {d: model.model.layers[d].post_feedforward_layernorm.weight.float() for d in depths}
    norms = {d: (model.model.layers[d].mlp.down_proj.weight.float() * g[:, None]).square().sum(0)
             for d, g in gains.items()}
    with ExitStack() as scope:
        for d in depths:
            layer = model.model.layers[d].mlp.down_proj
            hooks[d] = layer.register_forward_hook(lambda _, args, out, d=d: hook(d, args, out))
            scope.callback(hooks[d].remove)
        for row in rows:
            domain = row["domain"]
            logp, _ = logits(model, row)
            gold[row["id"]] = logp
    orders = {}
    for depth, values in evidence.items():
        axes = [torch.stack([v for name, v in values if dom == name]).amax(0) for dom in DOMAINS]
        score = torch.stack([x / x.median().clamp_min(1e-12) for x in axes]).amax(0)
        if not score.isfinite().all().item():
            raise ValueError("Nonfinite FFN activation cost")
        orders[depth] = score.argsort(stable=True)[:max(DOSES)].tolist()
    return gold, orders


def keep_channels(removed, device="cpu"):
    kept = torch.ones(SOURCE_WIDTH, dtype=torch.bool, device=device)
    kept[removed] = False
    return kept.nonzero().flatten()


def slim_linear(old, kept, axis):
    weight = old.weight.index_select(axis, kept).contiguous()
    out_width, in_width = weight.shape
    linear = torch.nn.Linear(in_width, out_width, bias=False, device="meta")
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    return linear


@contextmanager
def narrowed(model, masks):
    device = model.model.embed_tokens.weight.device
    with ExitStack() as scope:
        for depth, removed in masks.items():
            mlp = model.model.layers[depth].mlp
            kept = keep_channels(removed, device)
            for name, axis in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
                old = getattr(mlp, name)
                if old.bias is not None:
                    raise ValueError("Expected native bias-free SwiGLU")
                scope.enter_context(patch.object(mlp, name, slim_linear(old, kept, axis)))
        yield


def measure(model, windows, base):
    documents = {}
    for row in windows:
        name, domain = row["id"], row["domain"]
        got, targets = logits(model, row)
        prior = base[name]
        delta = prior - got
        documents[name] = {"domain": domain, "tokens": targets.numel(),
                           "nll": float(delta.gather(-1, targets).mean(dtype=torch.float64)),
                           "kl": float((prior.exp() * delta).sum(-1, dtype=torch.float64).mean())}
    return documents


def summarize(rows, bounds):
    values = {}
    for domain in DOMAINS:
        v = [r for r in rows.values() if r["domain"] == domain]
        nll = np.array([r["nll"] for r in v])
        values[domain] = {"mean_nll": float(nll.mean()), "worst_nll": float(nll.max()),
                          "top3_nll": float(np.sort(nll)[-3:].mean()), "mean_kl": float(np.mean([r["kl"] for r in v]))}
    return {"domains": values, "passed": all(d[k] <= t for d in values.values()
            for k, t in zip(("mean_nll", "worst_nll", "mean_kl"), bounds, strict=True))}


def priority(summary):
    values = summary["domains"].values()
    return (max(d["top3_nll"] for d in values), max(d["worst_nll"] for d in values),
            sum(d["mean_kl"] for d in values))


def actual_masks(orders, counts):
    return {d: orders[str(d)][:count] for group, count in zip(GROUPS, counts, strict=True) for d in group}


@torch.inference_mode()
def scopes(plan, device, side):
    path = REPORT / f"scopes_{side}.json"
    if path.exists():
        return
    groups = range(side * 4, (side + 1) * 4)
    model = native.load_checkpoint(PARENT, str(device))
    rows, orders = capture(model, plan["fit"], [d for g in groups for d in GROUPS[g]])
    evidence = {}
    for group in groups:
        variants = {}
        for width in DOSES:
            mask = {d: orders[d][:width] for d in GROUPS[group]}
            with narrowed(model, mask):
                docs = measure(model, plan["fit"], rows)
            variants[str(width)] = summarize(docs, plan["gate_bounds"]) | {"documents": docs}
            print("Native FIT scope", group, width, variants[str(width)]["domains"], flush=True)
        evidence[str(group)] = variants
    stable_save(path, {"protocol_sha256": sha256(REPORT / "protocol.json"),
                       "channel_order": {str(k): v for k, v in orders.items()}, "scopes": evidence})


def approximate(windows, evidence, counts):
    rows = {}
    for window in windows:
        name = window["id"]
        arm = [evidence[str(i)][str(n)]["documents"][name] for i, n in enumerate(counts)]
        rows[name] = {"domain": window["domain"], "nll": sum(v["nll"] for v in arm), "kl": sum(v["kl"] for v in arm)}
    return rows


@torch.inference_mode()
def choose(plan, device):
    path = REPORT / "fit_selection.json"
    if path.exists():
        return read(path)
    reports = [REPORT / f"scopes_{s}.json" for s in (0, 1)]
    arms = [read(p) for p in reports]
    protocol = sha256(REPORT / "protocol.json")
    if any(a["protocol_sha256"] != protocol for a in arms):
        raise ValueError("Scope score not tied to the frozen native protocol")
    evidence = arms[0]["scopes"] | arms[1]["scopes"]
    orders = arms[0]["channel_order"] | arms[1]["channel_order"]
    windows, bounds = plan["fit"], plan["gate_bounds"]
    all_counts = [row for row in itertools.product(DOSES, repeat=len(GROUPS)) if sum(row) * 4 == CHANNELS]
    best = min(all_counts, key=lambda doses: (priority(summarize(approximate(windows, evidence, doses), bounds)), doses))
    control = (32,) * len(GROUPS)
    model = native.load_checkpoint(PARENT, str(device))
    baseline, _ = capture(model, windows, ())
    combined = {}
    for name, counts in (("uniform", control), ("allocated", best)):
        if name == "allocated" and counts == control:
            combined[name] = combined["uniform"]
            continue
        with narrowed(model, actual_masks(orders, counts)):
            docs = measure(model, windows, baseline)
        combined[name] = summarize(docs, bounds) | {"documents": docs, "doses": list(counts),
                         "predicted": summarize(approximate(windows, evidence, counts), bounds)}
        print("Native combined-width FIT", name, combined[name]["passed"], combined[name]["domains"], flush=True)
    eligible = [name for name, result in combined.items() if result["passed"]]
    winner = min(eligible, key=lambda name: (*priority(combined[name]), name != "uniform"), default=None)
    record = {"scopes_sha256": {str(p): sha256(p) for p in reports}, "protocol_sha256": protocol,
              "allocated_doses": list(best), "tried_allocations": len(all_counts), "results": combined,
              "winner": winner, "masks": {} if winner is None else {str(d): v for d, v in
                         actual_masks(orders, combined[winner]["doses"]).items()}}
    stable_save(path, record)
    return record


def export(plan, selected):
    path = REPORT / "physical_audit.json"
    if path.exists():
        return read(path)
    partial = OUT.with_name(OUT.name + ".partial")
    partial.mkdir(exist_ok=False)
    masks = selected["masks"]
    slices = {f"model.layers.{d}.mlp.{n}_proj.weight": (keep_channels(mask), axis)
              for d, mask in masks.items() for n, axis in (("gate", 0), ("up", 0), ("down", 1))}
    widths = [SOURCE_WIDTH - len(masks[str(d)]) for d in range(32)]
    original = PARENT / "model.safetensors"
    if sha256(original) != plan["parent_files"]["model.safetensors"]["sha256"]:
        raise ValueError("The physically read parent mismatch the original quality receipt")
    state, changed = {}, Counter()
    with safe_open(original, framework="pt", device="cpu") as parent:
        old_count = sum(math.prod(parent.get_slice(k).get_shape()) for k in parent.keys())
        for key in parent.keys():
            tensor = parent.get_tensor(key)
            changed[str(tensor.dtype)] += 1
            if key in slices:
                keep, axis = slices[key]
                tensor = tensor.index_select(axis, keep)
            state[key] = tensor.to(torch.bfloat16)
    if old_count != PARENT_PARAMS or sum(t.numel() for t in state.values()) != TARGET:
        raise ValueError("The saved FFN dimensions do not match the fixed parameter budget")
    target = partial / original.name
    save_file(state, target, metadata={"format": "pt"})
    del state
    for item in PARENT.iterdir():
        if item.is_file() and item.name not in ("model.safetensors", "mapping.json", "config.json"):
            (partial / item.name).hardlink_to(item)
    config = read(PARENT / "config.json")
    if len(set(widths)) == 1:
        config["intermediate_size"] = widths[0]
    config["intermediate_sizes"] = widths
    save(partial / "config.json", config)
    model_sha = sha256(target)
    save(partial / "mapping.json", {"parameters": TARGET, "original_parameters": TEACHER_PARAMS, "widths": widths,
         "model_sha256": model_sha, "protocol_sha256": sha256(REPORT / "protocol.json"),
         "fit_sha256": sha256(REPORT / "fit_selection.json"), "physical_ffn_masks": masks})
    identical, checked = 0, 0
    with (safe_open(original, framework="pt", device="cpu") as parent,
          safe_open(target, framework="pt", device="cpu") as stored):
        for key in parent.keys():
            before = parent.get_tensor(key)
            if key in slices:
                keep, axis = slices[key]
                before = before.index_select(axis, keep)
                checked += 1
            else:
                identical += 1
            after = stored.get_tensor(key)
            if (after.dtype != torch.bfloat16 or after.shape != before.shape
                    or not torch.equal(after.view(torch.int16), before.to(torch.bfloat16).view(torch.int16))):
                raise ValueError(f"Physical BF16 FFN slice or inherited tensor changed: {key}")
    actual = target.stat().st_size
    partial.rename(OUT)
    receipt = {"candidate": str(OUT), "parameters": TARGET, "removed_parameters": PARENT_PARAMS - TARGET,
               "student_safetensors_bytes": actual, "parent_safetensors_bytes": original.stat().st_size,
               "native_bf16_payload_bytes_saved": 2 * (PARENT_PARAMS - TARGET), "parent_tensor_dtypes": dict(changed),
               "model_sha256": model_sha, "bf16_bitwise_native_parent_non_ffn_tensors": identical,
               "bf16_bitwise_parent_ffn_slices": checked, "widths": widths,
               "mapping_sha256": sha256(OUT / "mapping.json"), "protocol_sha256": sha256(REPORT / "protocol.json"),
               "fit_sha256": sha256(REPORT / "fit_selection.json")}
    stable_save(path, receipt)
    print("Written native BF16 candidate", TARGET, receipt["native_bf16_payload_bytes_saved"], flush=True)
    return receipt


@torch.inference_mode()
def archive(plan, device, audit):
    path = REPORT / "archive_check.json"
    if path.exists():
        return read(path)
    parent = native.load_checkpoint(PARENT, str(device))
    windows = plan["check"]
    gold, _ = capture(parent, windows, ())
    del parent
    gc.collect()
    torch.cuda.empty_cache()
    model = load_variable(OUT, str(device))
    if sum(p.numel() for p in model.parameters()) != audit["parameters"]:
        raise ValueError("The original native loader has not instantiated the narrower FFN")
    docs = measure(model, windows, gold)
    result = summarize(docs, plan["gate_bounds"]) | {"documents": docs, "physical_sha256": sha256(REPORT / "physical_audit.json")}
    stable_save(path, result)
    print("Independent TRAIN on written BF16", result["passed"], result["domains"], flush=True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "scopes", "finish"))
    cli.add_argument("--device", type=int, default=4)
    cli.add_argument("--side", type=int, choices=(0, 1), default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        return
    device = torch.device("cuda", args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(device)
    with lease(device):
        if args.stage == "scopes":
            scopes(plan, device, args.side)
            return
        selected = choose(plan, device)
        if selected["winner"] is None:
            stable_save(REPORT / "outcome.json", {"fit_pass": False, "archive_pass": False, "status": "FIT rejected"})
            return
        gc.collect()
        torch.cuda.empty_cache()
        audit = export(plan, selected)
        admitted = archive(plan, device, audit)["passed"]
        stable_save(REPORT / "outcome.json", {"fit_pass": True, "archive_pass": admitted,
                    "status": "eligible for original language and utility" if admitted else "independent TRAIN rejected"})


if __name__ == "__main__":
    main()
