"""Compare nested uniform FFN masks using signed joint removal error at 2.006%."""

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
from compression_nll import load_checkpoint
from report_query_frontier import relative, save as save_csv
from report_query_quality_gate import checked_runs
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_ffn_ridge_fold import HIDDEN, TOTAL, WIDTH, measure, retain, token_hash
from score_qwen15b_ffn_ridge_general import REPORT as PREVIOUS_GATE
from score_qwen15b_ffn_ridge_general import RESULTS as CACHE
from score_qwen15b_ffn_ridge_general import evaluate as evaluate_quality
from score_qwen15b_tied_tail import hash_weight, read
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save

ANCHOR = Path("reports/query_compact/qwen15b_ffn_ridge_fold")
REPORT = Path("reports/query_compact/qwen15b_ffn_joint_mask")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_ffn_joint_mask")
QUALITY_RESULTS = Path("results/qwen15b_ffn_joint_mask_general")
TRAIN = Path("data/eval/wiki_train.jsonl")
ARMS = ("uniform", "joint")
ANCHOR_CUT, CUT, POOL, LENGTH = 128, 240, 640, 256
FIT_DOCS, PROBE_DOCS, SWAPS = 12, 4, 32
PROBE_MIN_IMPROVEMENT, PROBE_MAX_SINGLE_DEGRADATION = 0.02, 0.05


def training(plan, source):
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    manifest_path = TRAIN.parent / "manifest.json"
    if sha256(TRAIN) != read(manifest_path)["wiki_train"]["sha256"]:
        raise ValueError("Changed official WikiText training snapshot")
    exclude = {row["id"] for row in plan["calibration"]["segments"]} | {f"train-{i:04d}" for i in range(4)}
    docs = sorted(read_jsonl(TRAIN), key=lambda doc: digest(f"qwen15b-ffn-joint-20261219/{doc['id']}".encode()).digest())
    records, windows = [], []
    for doc in docs:
        identifier = doc["id"]
        if identifier in exclude or not identifier.startswith("train-"):
            continue
        tokens = tokenizer.encode(doc["text"], add_special_tokens=False).ids[:LENGTH]
        if len(tokens) != LENGTH:
            continue
        records.append({"id": identifier, "offset": 0, "tokens": LENGTH, "token_sha256": token_hash(tokens),
                        "role": "fit" if len(windows) < FIT_DOCS else "probe"})
        windows.append(tokens)
        if len(windows) == FIT_DOCS + PROBE_DOCS:
            break
    if len(windows) != FIT_DOCS + PROBE_DOCS or len({r["id"] for r in records}) != len(records):
        raise ValueError("Incomplete disjoint WikiText training layout")
    return {"path": str(TRAIN), "sha256": sha256(TRAIN), "manifest_sha256": sha256(manifest_path), "span": records,
            "tokens": len(windows) * LENGTH, "ordered_tokens_sha256": token_hash(windows), "excluded_ids": sorted(exclude)}, windows


def freeze(args):
    anchor_path, construction_path = (ANCHOR / name for name in ("plan.json", "construction.json"))
    quality_path, quality_decision_path = (PREVIOUS_GATE / name for name in ("protocol.json", "quality_gate_decisions.json"))
    base, construction, quality, verdict = map(read, (anchor_path, construction_path, quality_path, quality_decision_path))
    anchor = Path(base["work"]) / "uniform"
    mapping = anchor / "mapping.json"
    root = read(mapping)
    if (construction["plan_sha256"] != sha256(anchor_path) or verdict["uniform"]["qualification"] != "pass"
            or root["parameters"] != base["parameters"] or root["model_sha256"] != construction["arms"]["uniform"]["model.safetensors"]
            or sha256(mapping) != construction["arms"]["uniform"]["mapping.json"] or
            len(root["layers"]) != TOTAL or any(row["width"] != WIDTH - ANCHOR_CUT or len(set(row["dropped"])) != ANCHOR_CUT
                                               for row in root["layers"])):
        raise ValueError("Expected the existing passed Qwen uniform 1.070% anchor")
    source = Path(base["source"])
    documents, windows = training(base, source)
    saved = CUT * 3 * HIDDEN * TOTAL
    code = (Path(__file__), Path("scripts/compression_nll.py"), Path("scripts/report_query_frontier.py"),
            Path("scripts/score_qwen15b_ffn_ridge_fold.py"), Path("scripts/score_qwen15b_ffn_ridge_general.py"),
            Path("scripts/report_query_quality_gate.py"), Path("src/drydistill/eval_data.py"), Path("src/drydistill/eval_run.py"),
            Path("src/drydistill/eval_report.py"), Path("src/drydistill/eval_score.py"))
    caches = {}
    for task in quality["datasets"]:
        checked_runs(quality, CACHE, "teacher", task)
        folder = CACHE / task / "teacher"
        caches[task] = {name: sha256(folder / name) for name in ("collected.json", f"{task}.jsonl")}
    audit = (anchor_path, construction_path, quality_path, quality_decision_path, mapping)
    return {**{key: base[key] for key in ("source", "source_revision", "source_sha256", "teacher_parameters", "development",
                                         "independent", "window", "bootstrap", "paired_ratio_upper")},
            "work": str(args.work), "device": args.device, "arms": list(ARMS), "parameters": base["teacher_parameters"] - saved,
            "saved_parameters": saved, "calibration": documents, "teacher_body_forwards": 1, "teacher_output_head_forwards": 0,
            "backward_steps": 0, "anchor": str(anchor), "anchor_removed_per_layer": ANCHOR_CUT, "removed_per_layer": CUT,
            "new_channel_pool_per_layer": POOL, "additional_removed_per_layer": CUT - ANCHOR_CUT, "maximum_greedy_swaps": SWAPS,
            "joint_statistic": "mean signed normalized activation Gram Hadamard actual down-projection column Gram, including all anchor deletions",
            "probe_admission": {"at_least_documents_improved": 3, "min_total_relative_error_reduction": PROBE_MIN_IMPROVEMENT,
                                "max_error_increase_in_any_document": PROBE_MAX_SINGLE_DEGRADATION, "fallback": "uniform"},
            "formal_quality_arms": list(ARMS), "formal_quality_original_gate": quality["gate"], "quality_teacher_cache": str(CACHE),
            "quality_teacher_cache_hashes": caches, "formal_reference": {str(p): sha256(p) for p in audit},
            "code_sha256": {str(p): sha256(p) for p in code}}, windows


def optimize(gram):
    width = gram.shape[0]
    diagonal = gram.diagonal().copy()
    used = np.arange(width) < ANCHOR_CUT
    moving = np.arange(width) >= ANCHOR_CUT
    total = gram[:, :ANCHOR_CUT].sum(axis=1)
    for _ in range(CUT - ANCHOR_CUT):
        added = np.where(used, np.inf, diagonal + 2 * total).argmin()
        used[added] = True
        total += gram[:, added]
    swaps = 0
    for _ in range(SWAPS):
        removable = np.flatnonzero(used & moving)
        available = np.flatnonzero(~used)
        change = (diagonal[available] + 2 * total[available])[None, :] + (diagonal[removable] - 2 * total[removable])[:, None]
        change -= 2 * gram[np.ix_(removable, available)]
        outgoing, incoming = np.unravel_index(change.argmin(), change.shape)
        if change[outgoing, incoming] >= 0:
            break
        gone, kept = removable[outgoing], available[incoming]
        used[gone], used[kept] = False, True
        total += gram[:, kept] - gram[:, gone]
        swaps += 1
    return np.flatnonzero(used), swaps


def score_layer(activation, teacher_down, down_weight, residual, anchor):
    inverse = residual.float().square().sum(dim=-1).clamp_min(1e-12).rsqrt()
    h = activation[:FIT_DOCS].float() * inverse[:FIT_DOCS, :, None]
    score = h.square().mean(dim=(0, 1)) * down_weight.float().square().sum(0)
    score[anchor] = torch.inf
    pool = score.argsort(stable=True)[:POOL]
    union = torch.cat((anchor, pool))
    features = h.index_select(-1, union).flatten(0, 1)
    downstream = down_weight.index_select(1, union).float()
    gram = ((features.T @ features) * (downstream.T @ downstream) / len(features)).double().cpu().numpy()
    gram = (gram + gram.T) * 0.5
    scheme, swaps = optimize(gram)
    default = torch.arange(CUT)
    proposed = union.cpu()[scheme].sort().values
    baseline = union.cpu()[default].sort().values
    activation, teacher_down, scaling = activation[FIT_DOCS:], teacher_down[FIT_DOCS:].float(), inverse[FIT_DOCS:]

    def probe(cut):
        ids = retain(cut).to(down_weight.device)
        prediction = linear(activation.index_select(-1, ids), down_weight.index_select(1, ids)).float()
        return ((prediction - teacher_down).square() * scaling[:, :, None].square()).mean(dim=(1, 2)).double().cpu()

    before, after = probe(baseline), probe(proposed)
    ratio = after / before.clamp_min(1e-20)
    proposed_gain = float(1 - after.sum() / before.sum().clamp_min(1e-20))
    admissible = proposed_gain >= PROBE_MIN_IMPROVEMENT and int((ratio < 1).sum()) >= 3 and float(ratio.max()) <= 1 + PROBE_MAX_SINGLE_DEGRADATION
    current = proposed if admissible else baseline

    def train_energy(indices):
        selected = gram[np.ix_(indices, indices)]
        return float(selected.sum()), float(selected.trace())

    stats = {"joint_accepted": bool(admissible), "swaps_after_greedy": swaps,
             "proposed_new_slots_different_vs_uniform": CUT - int(torch.isin(proposed, baseline).sum()),
             "written_new_slots_different_vs_uniform": CUT - int(torch.isin(current, baseline).sum()),
             "fit_uniform_energy_and_diagonal": train_energy(default.numpy()), "fit_joint_energy_and_diagonal": train_energy(scheme),
             "probe_uniform": before.tolist(), "probe_proposed": after.tolist(), "probe_written": (after if admissible else before).tolist(),
             "proposed_probe_improvement": proposed_gain, "probe_docs_improved": int((ratio < 1).sum())}
    return {"uniform": baseline, "joint": current}, stats


@torch.inference_mode()
def capture(model, input_ids, anchor):
    temporary, masks, rows, body, heads = {}, {}, {}, [], []

    def attach(index, layer, stack):
        def observe_down(_module, args, output):
            temporary[index] = (args[0], output)

        def observe_residual(_module, _args, output):
            active, reference = temporary.pop(index)
            residual = output[0] if isinstance(output, tuple) else output
            if active.shape != (*input_ids.shape, WIDTH) or active.dtype != torch.bfloat16:
                raise ValueError("The actual Qwen SwiGLU feature layout changed")
            earlier = torch.tensor(anchor[index]["dropped"], device=active.device)
            masks[index], row = score_layer(active, reference, layer.mlp.down_proj.weight, residual, earlier)
            if any(len(removed) != CUT or not torch.isin(earlier.cpu(), removed).all() for removed in masks[index].values()):
                raise ValueError("The fixed 1.070% mask did not remain nested")
            rows[index] = {"layer": index + 1, **row}
            print("Qwen joint", index + 1, row["written_new_slots_different_vs_uniform"], row["proposed_probe_improvement"], flush=True)

        stack.callback(layer.mlp.down_proj.register_forward_hook(observe_down).remove)
        stack.callback(layer.register_forward_hook(observe_residual).remove)

    def observe_body(_module, _args, kwargs):
        body.append(list(kwargs["input_ids"].shape))

    with ExitStack() as stack:
        stack.callback(model.model.register_forward_pre_hook(observe_body, with_kwargs=True).remove)
        stack.callback(model.lm_head.register_forward_pre_hook(lambda *_args: heads.append(1)).remove)
        for i, layer in enumerate(model.model.layers):
            attach(i, layer, stack)
        model.model(input_ids=input_ids, use_cache=False)
    if temporary or len(masks) != TOTAL or body != [list(input_ids.shape)] or heads:
        raise ValueError("Expected a single shared teacher pass through all layers and no output head calls")
    return masks, list(rows.values()), {"teacher_body_calls": body, "teacher_output_head_calls": len(heads)}


@torch.inference_mode()
def export(args, plan, plan_path, windows):
    source = Path(plan["source"])
    layout = read(Path(plan["anchor"]) / "mapping.json")["layers"]
    model = load_checkpoint(source, args.device)
    masks, stage, counters = capture(model, torch.tensor(windows, device=args.device), layout)
    del model
    gc.collect()
    state = load_file(source / "model.safetensors")
    config = {**read(source / "config.json"), "intermediate_size": WIDTH - CUT}
    entries = {}
    for arm in ARMS:
        folder = args.work / arm
        folder.mkdir(exist_ok=True)
        changed = dict(state)
        widths = []
        for i in range(TOTAL):
            cut = masks[i][arm]
            retained = retain(cut)
            widths.append({"layer": i + 1, "removed": cut.tolist(), "width": len(retained)})
            for weight, dim in (("gate", 0), ("up", 0), ("down", 1)):
                key = f"model.layers.{i}.mlp.{weight}_proj.weight"
                changed[key] = state[key].index_select(dim, retained)
        target = folder / "model.safetensors"
        part = target.with_suffix(".partial")
        save_file(changed, part, metadata={"format": "pt"})
        part.replace(target)
        with safe_open(target, framework="pt") as saved:
            parameters = sum(math.prod(saved.get_slice(key).get_shape()) for key in saved.keys())
            if (set(saved.keys()) != set(state) or "lm_head.weight" in saved.keys() or parameters != plan["parameters"]
                    or any(not saved.get_tensor(key).equal(tensor) for key, tensor in changed.items())):
                raise ValueError("Changed fixed physical count or raw BF16 tensor slicing")
        save(folder / "config.json", config)
        for name in ("tokenizer.json", "generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
            shutil.copyfile(source / name, folder / name)
        mapping = {"plan_sha256": sha256(plan_path), "parameters": parameters, "layers": widths,
                   "calibration_tokens": plan["calibration"]["tokens"], "unchanged_non_ffn_tensors": len(state) - TOTAL * 3,
                   "model_sha256": hash_weight(target), "weights_all_original_bf16_slices": True}
        save(folder / "mapping.json", mapping)
        native = load_checkpoint(folder, args.device)
        if (native.config.intermediate_size != WIDTH - CUT or native.get_input_embeddings().weight is not native.lm_head.weight
                or sum(p.numel() for p in native.parameters()) != parameters or native.dtype != torch.bfloat16):
            raise ValueError("Native Qwen reload changed widths, dtype or tied vocabulary")
        del native
        entries[arm] = {name: sha256(folder / name) for name in ("config.json", "mapping.json", "tokenizer.json")}
        entries[arm]["model.safetensors"] = mapping["model_sha256"]
        print("Qwen joint-mask export", arm, parameters, mapping["model_sha256"], flush=True)
    save(args.report / "calibration_audit.json", {"plan_sha256": sha256(plan_path), **counters, "layers": stage})
    save(args.report / "construction.json", {"plan_sha256": sha256(plan_path), "arms": entries})


def direct_pairs(args, stage):
    import csv

    folder = args.report / stage
    groups = {}
    with (folder / "per_document.csv").open() as stream:
        for info in csv.DictReader(stream):
            groups.setdefault(info["cohort"], []).append(info)
    output = []
    for name, rows in groups.items():
        def role(arm):
            return [{"id": r["id"], "tokens": int(r["tokens"]), "nll": float(r[f"{arm}_nll"])} for r in rows]

        _, delta, lo, hi = relative(role("joint"), role("uniform"))
        output.append({"cohort": name, "arm": "joint", "reference": "uniform", "relative_percent": delta, "lower": lo, "upper": hi})
    save_csv(folder / "paired_same_budget.csv", output)


def quality_protocol(args, plan, plan_path, construction):
    previous_path = PREVIOUS_GATE / "protocol.json"
    previous = read(previous_path)
    return {"parameters": {"teacher": plan["teacher_parameters"], **dict.fromkeys(ARMS, plan["parameters"])},
            "model_paths": {"teacher": plan["source"], **{name: str(args.work / name) for name in ARMS}},
            "frozen_files": {"teacher": previous["frozen_files"]["teacher"],
                             **{arm: {file: {"sha256": val} for file, val in value.items()} for arm, value in construction["arms"].items()}},
            "settings": previous["settings"], "datasets": previous["datasets"], "gate": previous["gate"],
            "scorer": {**plan["code_sha256"], "src/drydistill/olmo_rope.py": "native-qwen2"},
            "source_plan_sha256": sha256(plan_path), "construction_sha256": sha256(args.report / "construction.json"),
            "existing_gate_sha256": sha256(previous_path), "teacher_cache": plan["quality_teacher_cache"],
            "teacher_cache_hashes": plan["quality_teacher_cache_hashes"], "device": args.device,
            "scope": "Two predeclared physical candidates use the unchanged project general gate independently of their stronger PG/C4 decision"}


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    path = args.report / "plan.json"
    plan, windows = freeze(args)
    if path.exists() and read(path) != plan:
        raise ValueError("Changed the frozen Qwen joint mask experiment")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    source = Path(plan["source"])
    if any(hash_weight(source / name) != val for name, val in plan["source_sha256"].items()):
        raise ValueError("Official Qwen source fingerprint changed")
    path_build = args.report / "construction.json"
    if not path_build.exists():
        export(args, plan, path, windows)
    result = read(path_build)
    if result["plan_sha256"] != sha256(path) or any(hash_weight(args.work / arm / name) != expected
            for arm, values in result["arms"].items() for name, expected in values.items()):
        raise ValueError("Changed exact new FFN artifact")
    q_report = args.report / "general_quality"
    q_report.mkdir(exist_ok=True)
    q_lock = quality_protocol(args, plan, path, result)
    q_path = q_report / "protocol.json"
    if q_path.exists() and read(q_path) != q_lock:
        raise ValueError("Changed the pre-registered formal quality gate")
    if not q_path.exists():
        save(q_path, q_lock)
    passed = measure(args, plan, "development", ARMS)
    direct_pairs(args, "development")
    if passed:
        measure(args, plan, "independent", passed)
        if set(passed) == set(ARMS):
            direct_pairs(args, "independent")
    evaluate_quality(SimpleNamespace(report=q_report, results=args.quality_results, device=args.device), q_lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--quality-results", type=Path, default=QUALITY_RESULTS)
    parser.add_argument("--device", choices=("cuda:6",), default="cuda:6")
    run(parser.parse_args())
