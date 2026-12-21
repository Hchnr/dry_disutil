"""Fold a small final-logit correction into the fixed Qwen 1.549% FFN artifact."""

import argparse
import gc
import math
import os
import shutil
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from query_folded_kl_repair import metrics, target_distribution
from report_query_frontier import relative, save as csv_save
from report_query_quality_gate import checked_runs, run as quality_report
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_ffn_tied_readout import collect, keep_from, token_hash
from score_qwen15b_tied_tail import candidate, hash_weight, read
from tokenizers import Tokenizer
from torch import nn
from torch.nn.functional import linear, normalize

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_report import interval, paired_accuracy, read_run
from drydistill.eval_run import save

OLD = Path("reports/query_compact/qwen15b_ffn_tied_readout")
REPORT = Path("reports/query_compact/qwen15b_ffn_kl_fold")
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_ffn_kl_fold")
TRAIN = Path("data/eval/wiki_train.jsonl")
ALIAS, CONTROL, DONOR = "kl_fold", "readout", "anchor_exact"
FIT, PROBE, LENGTH, TARGETS = 4, 2, 256, 128
RANK, RECIPIENTS, EPOCHS, TOP = 8, 64, 2, 32
LR, COLUMN_CAP, LAYER_CAP = 0.008, 0.05, 0.005
WORKSPACE = ":4096:8"


def training(old, source):
    tok = Tokenizer.from_file(str(source / "tokenizer.json"))
    data = TRAIN.parent / "manifest.json"
    if sha256(TRAIN) != read(data)["wiki_train"]["sha256"]:
        raise ValueError("Changed official WikiText2 training text")
    earlier = Path("reports/query_compact/qwen15b_ffn_ridge_fold/plan.json")
    two = Path("reports/query_compact/qwen15b_ffn_joint_mask/plan.json")
    excluded = ({row["id"] for row in old["train"]["rows"]} | {row["id"] for row in read(earlier)["calibration"]["segments"]}
                | {row["id"] for row in read(two)["calibration"]["span"]} | {f"train-{i:04d}" for i in range(4)})
    rows, windows = [], []
    docs = sorted(read_jsonl(TRAIN), key=lambda row: digest(f"qwen-ffn-conditional-kl/{row['id']}".encode()).digest())
    for doc in docs:
        if doc["id"] in excluded or not doc["id"].startswith("train-"):
            continue
        ids = tok.encode(doc["text"], add_special_tokens=False).ids[:LENGTH]
        if len(ids) != LENGTH:
            continue
        rows.append({"id": doc["id"], "role": "fit" if len(rows) < FIT else "probe", "token_sha256": token_hash(ids)})
        windows.append(ids)
        if len(rows) == FIT + PROBE:
            break
    if len(rows) != FIT + PROBE:
        raise ValueError("Could not prepare disjoint training windows")
    return {"files": {str(p): sha256(p) for p in (TRAIN, data, earlier, two)}, "documents": rows,
            "unique_context_positions": len(rows) * LENGTH, "targets_per_document": TARGETS,
            "distinct_token_ids": len({x for row in windows for x in row}), "ordered_token_sha256": token_hash(windows)}, windows


def contents(root, task, role):
    folder = root / task / role
    meta, scores = read_run(folder)
    return meta, scores[task], {"path": str(folder), "hashes": {name: sha256(folder / name) for name in ("collected.json", f"{task}.jsonl")}}


def freeze(args):
    plan_path, build_path, prior_quality_path = (OLD / name for name in ("plan.json", "construction.json", "general_quality/protocol.json"))
    base, physical, prior_quality = map(read, (plan_path, build_path, prior_quality_path))
    if (physical["plan_sha256"] != sha256(plan_path) or set(physical["arms"]) != {DONOR, "local", CONTROL}
            or base["parameters"][CONTROL] != 1_519_797_248 or base["parameters"][DONOR] != 1_523_926_016):
        raise ValueError("Changed original frozen readout-mask artifact or exact teacher composition")
    root = Path(base["work"])
    donor, control = root / DONOR, root / CONTROL
    configs = {role: read(folder / "config.json") for role, folder in ((DONOR, donor), (CONTROL, control))}
    a, b = configs[DONOR], configs[CONTROL]
    if ({k: v for k, v in a.items() if k != "intermediate_size"} != {k: v for k, v in b.items() if k != "intermediate_size"}
            or a["intermediate_size"] - b["intermediate_size"] != 32 or b["num_hidden_layers"] != 28):
        raise ValueError("The matched donor differs outside the fixed 32-channel FFN increments")
    training_spec, windows = training(base, Path(base["source"]))
    witnesses = {"development": {}, "formal": {}}
    for task, spec in base["development"].items():
        meta, rows, mark = contents(root / "scores" / "development", task, CONTROL)
        teacher_meta, teacher = read_run(Path(spec["teacher_cache"]))
        if (meta["protocol"] != teacher_meta["protocol"] or [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in teacher[task]]):
            raise ValueError("The frozen prior direct-cut development scores changed")
        witnesses["development"][task] = mark
    for task in prior_quality["datasets"]:
        outcomes = {}
        for role in ("teacher", CONTROL):
            checked_runs(prior_quality, root / "scores" / "formal", role, task)
            _, _, outcomes[role] = contents(root / "scores" / "formal", task, role)
        witnesses["formal"][task] = outcomes
    scripts = (Path(__file__), Path("scripts/score_qwen15b_ffn_tied_readout.py"), Path("scripts/score_qwen15b_tied_tail.py"),
               Path("scripts/query_folded_kl_repair.py"), Path("scripts/report_query_quality_gate.py"),
               Path("src/drydistill/eval_score.py"), Path("src/drydistill/eval_report.py"), Path("src/drydistill/qwen_tied_tail.py"))
    return {**{k: base[k] for k in ("source", "source_sha256", "teacher_parameters", "development", "independent", "paired_ratio_upper")},
            "parameters": {ALIAS: base["parameters"][CONTROL]}, "device": args.device, "work": str(args.work),
            "artifacts": {DONOR: str(donor), CONTROL: str(control)}, "starting_files": {name: physical["arms"][name] for name in (DONOR, CONTROL)},
            "references": {str(path): sha256(path) for path in (plan_path, build_path, prior_quality_path)},
            "scorers": {str(path): sha256(path) for path in scripts}, "comparison_cache": witnesses, "training": training_spec,
            "rank": RANK, "recipient_cap": RECIPIENTS, "epochs": EPOCHS, "steps": EPOCHS * FIT,
            "teacher_top": TOP, "learning_rate": LR, "column_cap_relative_norm": COLUMN_CAP,
            "layer_frobenius_cap": LAYER_CAP, "cublas_workspace_config": WORKSPACE,
            "basis": "top eight singular directions of the actual 32 omitted output columns per layer, weighted by corresponding singular values; only 64 existing recipient features, chosen by positive normalized gate cosine times abs normalized up cosine",
            "criterion": "use only final next-token logits grouped KL against 1.281862% donor; exact top32 probabilities and complement; single fixed candidate; independent training probes audit BF16 writeback without selecting anything"}, windows


class Correction(nn.Module):
    def __init__(self, original, output_basis, recipient):
        super().__init__()
        self.original = original
        self.register_buffer("basis", output_basis, persistent=False)
        self.register_buffer("recipient", recipient, persistent=False)
        self.coefficient = nn.Parameter(torch.zeros((RANK, RECIPIENTS), device=recipient.device))

    def forward(self, hidden):
        branch = linear(hidden.index_select(-1, self.recipient), self.coefficient.to(hidden.dtype))
        return self.original(hidden) + linear(branch, self.basis.to(hidden.dtype))

    @torch.no_grad()
    def constrain(self):
        update = self.basis @ self.coefficient
        retained = self.original.weight[:, self.recipient].float()
        limit = COLUMN_CAP * retained.norm(dim=0)
        self.coefficient.mul_((limit / update.norm(dim=0).clamp_min(1e-20)).clamp_max(1))
        total = (self.basis @ self.coefficient).norm()
        self.coefficient.mul_((LAYER_CAP * self.original.weight.float().norm() / total.clamp_min(1e-20)).clamp_max(1))

    @torch.no_grad()
    def fold(self):
        raw = self.original.weight
        earlier = raw.index_select(1, self.recipient)
        raw[:, self.recipient] = (earlier.float() + self.basis @ self.coefficient).to(raw.dtype)
        rewritten = raw.index_select(1, self.recipient)
        observed = rewritten.float() - earlier.float()
        modified = (rewritten.view(torch.int16) != earlier.view(torch.int16)).any(0)
        return self.original, {"modified_columns": self.recipient[modified].tolist(),
                               "actual_relative_frobenius": float(observed.norm() / raw.float().norm())}


def outputs(net, item):
    hidden = net.model(input_ids=item, use_cache=False).last_hidden_state[:, -TARGETS - 1:-1]
    return net.lm_head(hidden).squeeze(0).float(), item[0, -TARGETS:]


@torch.no_grad()
def distribution(plan, ids, device):
    model = candidate(Path(plan["artifacts"][DONOR]), device, "logical")
    values = [target_distribution(*outputs(model, item), TOP) for item in ids]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return values


@torch.no_grad()
def attach(model, plan, device):
    base = Path(plan["artifacts"][DONOR])
    control = read(Path(plan["artifacts"][CONTROL]) / "mapping.json")["layers"]
    adapters = []
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as source:
        for i, layer in enumerate(model.model.layers):
            removed = torch.tensor(control[i]["extra_deleted_anchor_coordinates"])
            if control[i]["layer"] != i + 1 or removed.numel() != 32:
                raise ValueError("Missing original fixed 32-channel removal receipt")
            retain = keep_from(removed)
            stem = f"model.layers.{i}.mlp."
            g, u = [source.get_tensor(stem + name + "_proj.weight").index_select(0, removed).to(device).float() for name in ("gate", "up")]
            if any(not source.get_tensor(stem + name + "_proj.weight").index_select(0, retain).equal(proj.weight.cpu())
                   for name, proj in (("gate", layer.mlp.gate_proj), ("up", layer.mlp.up_proj))):
                raise ValueError("Prior gate/up is not the promised raw slice of donor")
            down = source.get_tensor(stem + "down_proj.weight")
            if not down.index_select(1, retain).equal(layer.mlp.down_proj.weight.cpu()):
                raise ValueError("Prior down is not the promised raw slice of donor")
            actual = down.index_select(1, removed).to(device).float()
            left, singular, _ = torch.linalg.svd(actual, full_matrices=False)
            basis = left[:, :RANK] * singular[:RANK]
            gate = normalize(layer.mlp.gate_proj.weight.float()) @ normalize(g).T
            up = normalize(layer.mlp.up_proj.weight.float()) @ normalize(u).T
            left_ids = (gate.clamp_min(0) * up.abs()).max(dim=-1).values.argsort(descending=True, stable=True)[:RECIPIENTS].sort().values
            overlay = Correction(layer.mlp.down_proj, basis, left_ids)
            layer.mlp.down_proj = overlay
            adapters.append((layer, overlay, float(singular[:RANK].square().sum() / singular.square().sum())))
    return adapters


@torch.no_grad()
def audit_probes(net, ids, targets):
    return [{"calibration_index": i, "kl": float(a), "nll": float(b)} for i in range(FIT, FIT+PROBE)
            for a, b in [metrics(*outputs(net, ids[i]), targets[i], False)]]


def fit(args, plan, windows):
    ids = [torch.tensor([row], device=args.device) for row in windows]
    targets = distribution(plan, ids, args.device)
    model = candidate(Path(plan["artifacts"][CONTROL]), args.device, "logical").requires_grad_(False)
    before = audit_probes(model, ids, targets)
    adapters = attach(model, plan, args.device)
    parameters = [a.coefficient for _, a, _ in adapters]
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=0.0)
    sequence = (list(range(FIT)), list(reversed(range(FIT))))
    log = []
    for epoch, positions in enumerate(sequence):
        for i in positions:
            optimizer.zero_grad(set_to_none=True)
            kl, nll = metrics(*outputs(model, ids[i]), targets[i], True)
            if not torch.isfinite(kl):
                raise ValueError("Nonfinite KL on the fixed train windows")
            kl.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            for _, patch, _ in adapters:
                patch.constrain()
            log.append({"epoch": epoch + 1, "train_index": i, "kl": float(kl.detach()), "nll": float(nll.detach())})
            print("Qwen bounded fold fit", len(log), log[-1], flush=True)
    optimizer.zero_grad(set_to_none=True)
    adapter_probe = audit_probes(model, ids, targets)
    export_layers = []
    for i, (layer, patch, shared) in enumerate(adapters):
        layer.mlp.down_proj, record = patch.fold()
        export_layers.append({"layer": i + 1, "retained_spectral_energy_fraction": shared, **record})
    after = audit_probes(model, ids, targets)
    audit = {"teacher_body_forwards": FIT + PROBE, "fit_positions_replayed": EPOCHS * FIT * LENGTH,
             "student_forward_calls": len(log) + 3 * PROBE, "fit_backward_calls": len(log), "adapter_updates": len(log),
             "only_trained_adapter_coefficients": int(sum(p.numel() for p in parameters)),
             "probe_before": before, "probe_unfolded": adapter_probe, "probe_physical_bf16": after,
             "fit_steps": log, "layers": export_layers}
    save(args.report / "calibration_audit.json", audit)
    return model, audit


def export(args, plan, windows):
    for role, directory in plan["artifacts"].items():
        if any(hash_weight(Path(directory) / name) != value for name, value in plan["starting_files"][role].items()):
            raise ValueError("Changed the fixed donor or original 1.549319% mask before fitting")
    torch.cuda.set_device(args.device)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    try:
        model, audit = fit(args, plan, windows)
    finally:
        torch.use_deterministic_algorithms(False)
    control, path = Path(plan["artifacts"][CONTROL]), args.work / ALIAS
    path.mkdir(exist_ok=True)
    original = load_file(control / "model.safetensors")
    state = dict(original)
    updated = set()
    for row in audit["layers"]:
        index = row["layer"] - 1
        name = f"model.layers.{index}.mlp.down_proj.weight"
        weights = model.model.layers[index].mlp.down_proj.weight.detach().cpu()
        if (~torch.isfinite(weights.float())).any() or weights.dtype != torch.bfloat16:
            raise ValueError("Unexpected folded trained weights")
        actual = torch.where((weights.view(torch.int16) != original[name].view(torch.int16)).any(0))[0].tolist()
        if actual != sorted(row["modified_columns"]):
            raise ValueError("A BF16 down write changed columns outside its trained recipient support")
        if actual:
            state[name] = weights
            updated.add(name)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    target = path / "model.safetensors"
    temporary = target.with_suffix(".partial")
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(target)
    for name in ("config.json", "tokenizer.json", "generation_config.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        shutil.copyfile(control / name, path / name)
    with safe_open(target, framework="pt", device="cpu") as physical:
        count = sum(math.prod(physical.get_slice(name).get_shape()) for name in physical.keys())
        if (count != plan["parameters"][ALIAS] or set(physical.keys()) != set(original) or "lm_head.weight" in physical.keys()
                or any(not physical.get_tensor(name).view(torch.int16).equal(tensor.view(torch.int16)) for name, tensor in state.items())):
            raise ValueError("Changed physical keys, count, original BF16 bit layout or exact tied vocabulary")
    mapping = read(control / "mapping.json")
    mapping.update(model_sha256=hash_weight(target), plan_sha256=sha256(args.report / "plan.json"),
                   down_folded_tensors=len(updated), unchanged_tensors=len(original) - len(updated))
    save(path / "mapping.json", mapping)
    entry = {name: sha256(path / name) for name in ("config.json", "mapping.json", "tokenizer.json")}
    entry["model.safetensors"] = mapping["model_sha256"]
    save(args.report / "construction.json", {"parameters": count, "plan_sha256": mapping["plan_sha256"], "files": entry,
         "updated_down_tensors": sorted(updated), "other_exact_tensors": len(original) - len(updated),
         "calibration_sha256": sha256(args.report / "calibration_audit.json")})
    print("Qwen folded physical artifact", count, mapping["model_sha256"], len(updated), flush=True)


def verified(mark):
    p = Path(mark["path"])
    if any(sha256(p / name) != digest for name, digest in mark["hashes"].items()):
        raise ValueError("Changed existing paired score rows")
    return p


def language(args, plan, stage):
    path = args.report / stage
    path.mkdir(exist_ok=True)
    summary, per_doc = [], []
    for task, spec in plan[stage].items():
        task = spec["task"]
        prior, hashes = ("teacher_cache", "teacher_files") if stage == "development" else ("cached_teacher_reference", "cached_teacher_hashes")
        teacher_folder = verified({"path": spec[prior], "hashes": spec[hashes]})
        baselines = {"teacher": read_run(teacher_folder)[1][task]}
        if stage == "development":
            baselines[CONTROL] = read_run(verified(plan["comparison_cache"][stage][task]))[1][task]
        rows = collect(args, plan, ALIAS, stage, spec, teacher_folder)
        for name, reference in baselines.items():
            if [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in reference]:
                raise ValueError("Different ordered documents or token counts")
            ppl, delta, lower, upper = relative(rows, reference)
            summary.append({"task": task, "reference": name, "candidate_ppl": ppl, "relative_percent": delta,
                            "lower": lower, "upper": upper, "documents": len(rows)})
        per_doc.extend({"task": task, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                        **{f"{role}_nll": ref[i]["nll"] for role, ref in baselines.items()}} for i, row in enumerate(rows))
    csv_save(path / "summary.csv", summary)
    csv_save(path / "per_document.csv", per_doc)
    limit = 100 * (plan["paired_ratio_upper"] - 1)
    passed = all(row["upper"] <= limit for row in summary if row["reference"] == "teacher")
    save(path / "decision.json", {"passed": passed, "limit_percent": limit, "summary_sha256": sha256(path / "summary.csv")})
    return passed


def formal(args, plan, construction):
    previous = read(OLD / "general_quality/protocol.json")
    folder = args.report / "general_quality"
    folder.mkdir(exist_ok=True)
    path = folder / "protocol.json"
    protocol = {**previous, "model_paths": {"teacher": plan["source"], ALIAS: str(args.work / ALIAS)},
                "frozen_files": {"teacher": previous["frozen_files"]["teacher"],
                                 ALIAS: {name: {"sha256": val} for name, val in construction["files"].items()}},
                "new_plan_sha256": sha256(args.report / "plan.json"), "new_build_sha256": sha256(args.report / "construction.json")}
    if path.exists() and read(path) != protocol:
        raise ValueError("Changed original project acceptance settings")
    if not path.exists():
        save(path, protocol)
    root = args.work / "scores" / "formal"
    rng, output, macro = np.random.default_rng(20261218), [], []
    for task, spec in protocol["datasets"].items():
        teacher, control = (verified(plan["comparison_cache"]["formal"][task][role]) for role in ("teacher", CONTROL))
        destination = root / task / "teacher"
        if not destination.exists():
            shutil.copytree(teacher, destination)
        scores = collect(args, plan, ALIAS, "formal", {**spec, "task": task}, teacher)
        baseline = read_run(control)[1][task]
        if [(r["id"], r["tokens"], r.get("label")) for r in scores] != [(r["id"], r["tokens"], r.get("label")) for r in baseline]:
            raise ValueError("Unpaired exact matched prior entity")
        if task == "wiki_test":
            _, delta, low, high = relative(scores, baseline)
        else:
            a, b = ([row["correct"] for row in values] for values in (baseline, scores))
            delta = 100 * (np.mean(b) - np.mean(a))
            change = paired_accuracy(b, a, 10_000, rng)
            low, high = interval(change)
            macro.append((delta, change))
        output.append({"task": task, "reference": CONTROL, "candidate": ALIAS, "delta": delta, "lower": low, "upper": high, "items": len(scores)})
    deltas, samples = zip(*macro, strict=True)
    low, high = interval(np.mean(samples, axis=0))
    output.append({"task": "accuracy_macro", "reference": CONTROL, "candidate": ALIAS, "delta": float(np.mean(deltas)),
                   "lower": low, "upper": high, "items": sum(row["items"] for row in output if row["task"] != "wiki_test")})
    quality_report(SimpleNamespace(protocol=path, output=folder, results=root))
    csv_save(folder / "paired_same_mask.csv", output)


def run(args):
    args.report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    plan, windows = freeze(args)
    path = args.report / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("The fixed Qwen FFN folded comparison changed")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    model = args.report / "construction.json"
    if not model.exists():
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != WORKSPACE:
            raise ValueError("Use the frozen cuBLAS configuration for deterministic fitting")
        export(args, plan, windows)
    build = read(model)
    if (build["plan_sha256"] != sha256(path) or any(hash_weight(args.work / ALIAS / name) != digest for name, digest in build["files"].items())):
        raise ValueError("Changed the original folded deployment")
    if language(args, plan, "development"):
        language(args, plan, "independent")
    formal(args, plan, build)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:0",), default="cuda:0")
    run(parser.parse_args())
