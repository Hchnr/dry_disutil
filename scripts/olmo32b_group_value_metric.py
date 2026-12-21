"""Test output-aware shared value factorization on the qualified OLMo 3 32B student."""

import argparse
import fcntl
import gc
import math
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import export_olmo32b_quartet_standalone as release
import torch
from long_book_nll import collect
from query_pair_reference import calibration_inputs
from safetensors.torch import load_file, save_file
from score_olmo32b_gqa_frontier import compare
from score_sharded_olmo_qk import PROTOCOL, TASKS, TensorShards, source_index
from score_sharded_olmo_qk_holdout import prepare
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.value_compact import CompactOutput, CompactValues

REPORT = Path("reports/query_compact/32b_quartet_ffn_protection/group_value_metric")
OUT = release.ROOT / "quartet_ffn_protection/group_value_metric"
DEV = release.ROOT / "frozen_layer_rope"
HOLD = release.ROOT / "holdout_layer_rope"
CAL = Path("data/eval")
RANK = 112
HEAD_DIM = 128
VALUE_HEADS = 8
QUERIES_PER_VALUE = 5
RTOL = 1e-4
ROLES = ("attended_output_metric", "raw_value_pca")


def freeze(devices):
    if (REPORT / "protocol.json").exists():
        raise FileExistsError(REPORT / "protocol.json")
    cfg = release.read(release.DEFAULT_PACKAGE / "config.json")
    if (cfg["num_key_value_heads"], cfg["num_attention_heads"], cfg["hidden_size"]) != (8, 40, 5120):
        raise ValueError("Expected the released 40:8 grouped-query checkpoint")
    build = release.read(release.DEFAULT_PACKAGE / "standalone.json")
    if release.read(release.LANGUAGE / "general_quality/quality_gate_decisions.json")["quartet_4045"][
            "qualification"] != "pass":
        raise ValueError("The parent must be the physically admitted quartet checkpoint")
    prefixes, data = calibration_inputs(release.DEFAULT_PACKAGE, CAL)
    data["teacher_forwards"] = 0
    data["student_forwards"] = len(prefixes)
    data["fisher_backwards"] = 0
    data["unique_fit_input_tokens"] = sum(map(len, prefixes))
    data["next_token_targets"] = 0
    data["frozen_input_tokens"] = prefixes
    holdout = release.read(HOLD / "freeze.json")["cohorts"]
    dev_rows = {task: sha256(DEV / "teacher" / f"{task}.jsonl") for task in TASKS}
    holdout_rows = {name: sha256(HOLD / "teacher" / f"{name}.jsonl") for name in holdout}
    layers = [i for i, name in enumerate(cfg["layer_types"]) if name == "sliding_attention"]
    removed = len(layers) * (HEAD_DIM - RANK) * (8 + 40) * cfg["hidden_size"]
    plan = {"devices": [str(d) for d in devices], "split_at": 32, "input_head_width": HEAD_DIM,
            "value_width": RANK, "local_zero_based_layers": layers, "student_parameters": build["parameters"] - removed,
            "extra_removed_parameters": removed, "calibration": data, "parent_parameters": build["parameters"],
            "parent_manifest_sha256": sha256(release.DEFAULT_PACKAGE / "standalone.json"),
            "parent_pg19_dev_sha256": sha256(release.LANGUAGE / "development_pg19.jsonl"),
            "source_code_sha256": {str(p): sha256(p) for p in (Path(__file__),
                Path("src/drydistill/value_compact.py"), Path("src/drydistill/olmo_rope.py"),
                Path("src/drydistill/eval_score.py"), Path("scripts/export_olmo32b_quartet_standalone.py"))},
            "development_settings": PROTOCOL, "development_source_sha256": dev_rows,
            "holdout_settings": holdout, "holdout_source_sha256": holdout_rows, "roles": ROLES,
            "method": "Collect raw V and attended O-input on the qualified student using the same four fits. "
                      "Pool attended covariances by shared value head and sum the five output shard metrics. "
                      "Use eigenvectors of C^1/2 G C^1/2 with fixed trace ridge; fold encoder into V and decoder "
                      "into all five associated O column groups. Compare equal rank with raw V PCA, preserving "
                      "the quartet Q/K, FFN and all full-attention layers. Standard padded SDPA for both roles.",
            "ridge_to_mean_variance": RTOL,
            "gate": "Witness the full pinned parent PG19, then both fixed development cohorts per role. Run all "
                    "three published 2K/8K holdouts for each variant if both teacher-paired development CI uppers "
                    "are <=1.02. Original general gate is separate from this language prequalification."}
    REPORT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    save(REPORT / "protocol.json", plan)
    return plan


def covariances(hidden, heads):
    rows = hidden.reshape(-1, heads, HEAD_DIM).transpose(0, 1).float().contiguous()
    return (rows.mT @ rows).double().cpu()


def collect_moments(model, plan, device):
    value, attended = {}, {}
    with ExitStack() as hooks:
        def v_hook(i, _module, _args, output):
            value[i].add_(covariances(output, VALUE_HEADS))

        def o_hook(i, _module, args):
            attended[i].add_(covariances(args[0], VALUE_HEADS * QUERIES_PER_VALUE))

        for i in plan["local_zero_based_layers"]:
            attn = model.model.layers[i].self_attn
            value[i] = torch.zeros((VALUE_HEADS, HEAD_DIM, HEAD_DIM), dtype=torch.float64)
            attended[i] = torch.zeros((VALUE_HEADS * QUERIES_PER_VALUE, HEAD_DIM, HEAD_DIM), dtype=torch.float64)
            hooks.callback(attn.v_proj.register_forward_hook(partial(v_hook, i)).remove)
            hooks.callback(attn.o_proj.register_forward_pre_hook(partial(o_hook, i)).remove)
        for j, ids in enumerate(plan["calibration"]["frozen_input_tokens"]):
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
            print("32B attended calibration", j + 1, len(ids), flush=True)
    return value, attended


def output_map(attended_cov, metric, rank=RANK):
    # X has row-valued head activations. P=C^-1/2 U U^T C^1/2 projects X on the right.
    ridge = RTOL * attended_cov.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-12)
    eigenvalues, eigenvectors = torch.linalg.eigh(attended_cov)
    roots = (eigenvalues.clamp_min(0) + ridge[..., None]).sqrt()
    root = (eigenvectors * roots.unsqueeze(-2)) @ eigenvectors.mT
    inverse = (eigenvectors / roots.unsqueeze(-2)) @ eigenvectors.mT
    weighted = root @ metric @ root
    _, vectors = torch.linalg.eigh((weighted + weighted.mT) * 0.5)
    kept = fixed_sign(vectors[..., -rank:])
    return kept.mT @ inverse, root @ kept


def fixed_sign(basis):
    dominant = basis.abs().argmax(dim=-2, keepdim=True)
    return basis * torch.where(basis.gather(dim=-2, index=dominant) < 0, -1, 1)


def normalized_fold(encode, decode, value, output):
    incoming = encode @ value
    outgoing = output @ decode.unsqueeze(1)
    # Balance a multiplier and its inverse before casting the two stored matrices.
    gain = (outgoing.square().sum((1, 2)).sqrt().clamp_min(1e-12) / incoming.norm(dim=-1).clamp_min(1e-12)).sqrt()
    return incoming.mul(gain.unsqueeze(-1)), outgoing.div(gain[:, None, None, :])


def error_fraction(encode, decode, head_cov, head_metric):
    identity = torch.eye(HEAD_DIM, device=encode.device, dtype=encode.dtype)
    remaining = identity - encode.mT @ decode.mT
    residual = remaining[:, None].mT @ head_cov @ remaining[:, None]
    # Sum per-query-head output energy before attention output residual and layer norm.
    return float((residual * head_metric).sum() / (head_cov * head_metric).sum())


def materialize(model, plan, value_cov, attended_cov):
    artifacts = {role: {} for role in ROLES}
    diagnostics = {}
    for i in plan["local_zero_based_layers"]:
        prefix = f"model.layers.{i}.self_attn."
        attn = model.model.layers[i].self_attn
        V = attn.v_proj.weight.view(VALUE_HEADS, HEAD_DIM, -1).double()
        O = attn.o_proj.weight.view(-1, VALUE_HEADS, QUERIES_PER_VALUE, HEAD_DIM).permute(1, 2, 0, 3).double()
        head_metric = O.mT @ O
        device = V.device
        head_cov = attended_cov[i].to(device).view(VALUE_HEADS, QUERIES_PER_VALUE, HEAD_DIM, HEAD_DIM)
        conditioned = output_map(head_cov.mean(dim=1), head_metric.sum(dim=1))
        _, basis = torch.linalg.eigh(value_cov[i].to(device))
        keep = fixed_sign(basis[..., -RANK:])
        diagnostics[str(i)] = {}
        for role, (encode, decode) in zip(ROLES, (conditioned, (keep.mT, keep)), strict=True):
            incoming, outgoing = normalized_fold(encode, decode, V, O)
            artifacts[role][prefix + "v_proj.weight"] = incoming.reshape(-1, V.shape[-1]).bfloat16().cpu().contiguous()
            artifacts[role][prefix + "o_proj.weight"] = (
                outgoing.permute(2, 0, 1, 3).reshape(O.shape[2], -1).bfloat16().cpu().contiguous())
            diagnostics[str(i)][role] = error_fraction(encode, decode, head_cov, head_metric)
    receipts = {}
    index = source_index(release.DEFAULT_PACKAGE)
    with TensorShards(release.DEFAULT_PACKAGE, index) as original:
        for role, tensors in artifacts.items():
            if any(not w.isfinite().all() for w in tensors.values()):
                raise ValueError("The BF16 value/output factors must be finite")
            disk = OUT / f"{role}.safetensors"
            save_file(tensors, disk, metadata={"format": "pt"})
            restored = load_file(disk)
            if restored.keys() != tensors.keys() or any(not restored[k].view(torch.uint16).equal(
                    value.view(torch.uint16)) for k, value in tensors.items()):
                raise ValueError("The physical V/O factors changed on disk")
            removed = sum(original.weight(k).numel() - w.numel() for k, w in restored.items())
            if removed != plan["extra_removed_parameters"]:
                raise ValueError("The candidate does not implement the intended physical budget")
            receipts[role] = {"path": str(disk), "sha256": sha256(disk), "saved_parameters": removed,
                              "tensors": len(tensors), "dtype": "bfloat16"}
    save(REPORT / "construction.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "roles": receipts,
                                        "attended_per_head_output_error_fraction": diagnostics})
    return receipts


@contextmanager
def installed(model, plan, receipt):
    path = Path(receipt["path"])
    if sha256(path) != receipt["sha256"]:
        raise ValueError("A physical value-output overlay changed")
    weights = load_file(path)
    with ExitStack() as scopes:
        for i in plan["local_zero_based_layers"]:
            prefix = f"model.layers.{i}.self_attn."
            attn = model.model.layers[i].self_attn
            v_old, o_old = attn.v_proj, attn.o_proj
            v = CompactValues(v_old.in_features, [RANK] * VALUE_HEADS, HEAD_DIM,
                              device=v_old.weight.device, dtype=torch.bfloat16)
            o = CompactOutput(o_old.out_features, [RANK] * (VALUE_HEADS * QUERIES_PER_VALUE), HEAD_DIM,
                              device=o_old.weight.device, dtype=torch.bfloat16)
            for name, module in (("v_proj", v), ("o_proj", o)):
                module.weight.copy_(weights.pop(prefix + name + ".weight"))
                # Index buffers are nonpersistent but must belong to the owning device.
                module.keep = module.keep.to(module.weight.device)
                scopes.enter_context(patch.object(attn, name, module.eval()))
        if weights or sum(p.numel() for p in model.parameters()) != plan["student_parameters"]:
            raise ValueError("The native model did not load the exact compressed physical parameter count")
        yield


def evaluate(model, tokenizer, plan, owner, stage):
    phase = REPORT / owner / stage
    phase.mkdir(parents=True, exist_ok=True)
    comparison = {}
    directory = DEV if stage == "development" else HOLD
    items = ((name, PROTOCOL, task_inputs(folder, name, tokenizer, PROTOCOL, PROTOCOL, None))
             for name, folder in TASKS.items()) if stage == "development" else (
        (name, spec, prepare(spec, tokenizer)) for name, spec in plan["holdout_settings"].items())
    for name, spec, batches in items:
        if owner == "parent" and name != "wiki_pg19_validation":
            continue
        logits_chunk = spec["logits_chunk"]
        output = phase / f"{name}.jsonl"
        rows = (collect(model, batches, logits_chunk, model.get_input_embeddings().weight.device)
                if spec.get("long") else score_task(model, batches, logits_chunk, True))
        save(output, rows, lines=True)
        teacher = directory / "teacher" / output.name
        if sha256(teacher) != plan[f"{stage}_source_sha256"][name]:
            raise ValueError("The paired teacher scores changed")
        comparison[name] = compare(teacher, output)
        comparison[name]["passes_2pct"] = comparison[name]["paired_ratio_95ci"][1] <= 1.02
        comparison[name]["scores_sha256"] = sha256(output)
        print("32B grouped V/O", owner, stage, name, comparison[name], flush=True)
    return comparison


@torch.inference_mode()
def run(devices):
    plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, [str(d) for d in devices], split_at=32)
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    outcomes = {}
    with olmo_layer_rope(model):
        witness = evaluate(model, tokenizer, plan, "parent", "development")
        label = "wiki_pg19_validation"
        old = sorted(read_jsonl(release.LANGUAGE / "development_pg19.jsonl"), key=lambda item: item["id"])
        fresh = sorted(read_jsonl(REPORT / "parent/development" / f"{label}.jsonl"), key=lambda item: item["id"])
        if any((a["id"], a["tokens"]) != (b["id"], b["tokens"]) for a, b in zip(old, fresh, strict=True)):
            raise ValueError("The anchor replay changed PG-19 development documents or target tokens")
        max_abs = max(abs(a["nll"] - b["nll"]) / a["tokens"] for a, b in zip(old, fresh, strict=True))
        ratio = math.exp((sum(q["nll"] for q in fresh) - sum(q["nll"] for q in old)) / sum(q["tokens"] for q in old))
        save(REPORT / "parent_replay.json", {"max_abs_nll_per_token": max_abs, "ppl_ratio": ratio,
                                             "passes": abs(ratio - 1) <= 0.00002 and max_abs <= 0.005,
                                             "replayed_development": witness})
        if abs(ratio - 1) > 0.00002 or max_abs > 0.005:
            raise ValueError("The native two-card scorer failed the parent witness")
        started = monotonic()
        value, attended = collect_moments(model, plan, devices[0])
        receipts = materialize(model, plan, value, attended)
        save(REPORT / "construction_seconds.json", {"calibrate_and_materialize": monotonic() - started})
        del value, attended
        gc.collect()
        for role in ROLES:
            with installed(model, plan, receipts[role]):
                dev = evaluate(model, tokenizer, plan, role, "development")
                save(REPORT / role / "development_gate.json", dev)
                admitted = all(q["passes_2pct"] for q in dev.values())
                held = evaluate(model, tokenizer, plan, role, "holdout") if admitted else None
            outcomes[role] = {"development": dev, "holds_development": admitted, "holdout": held,
                              "holds_language_gate": held is not None and all(q["passes_2pct"] for q in held.values())}
            save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "roles": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Use two distinct CUDA devices")
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lease = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{index}") for index in args.devices])
