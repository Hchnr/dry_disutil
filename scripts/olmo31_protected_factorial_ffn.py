"""Recompile the factorial FFN change to protect complete arithmetic histories."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_fixed_fusion_train_math as math_source
from scripts import eval_olmo31_algorithm_siblings as sibling
from scripts import eval_olmo31_reciprocal_ffn_factorial as evaluation
from scripts import fit_olmo31_order_role_contrast as exporter
from scripts.ifeval_run import sha, verify, write_json

study, signature = evaluation.study, evaluation.signature
REPORT, WORK = study.REPORT / "protected_ffn", study.WORK / "protected_ffn"
LOCK, CAPTURE, OUT = REPORT / "protocol.json", REPORT / "replay.json", REPORT / "candidate.json"
ROLE = "protected_reciprocal_ffn"


def cases_source():
    math_plan, code_plan = math_source.freeze(), signature.suite.freeze()
    mfile = math_source.WORK / "fixed_masked_raw.json"
    reference = signature.study.leases.pinned(signature.COLD)
    cohorts = {
        "math": (math_plan["cases"], study.read(mfile)["rows"]),
        "code": (study.read(Path(code_plan["source"])), reference["source"]["4"]["programs"]),
    }
    held_ids = {q["id"] for q in study.read(study.MATH_PROTO)["cases"] + study.read(study.CODE_PROTO)["cases"]}
    held_ids |= {q["id"] for q in study.read(Path(sibling.freeze()["settings"]["cases"]))}
    items = []
    for domain, (questions, rows) in cohorts.items():
        table = {q["id"]: q for q in questions}
        ordered = sorted((r for r in rows if r["strict"]), key=lambda r: sha_string(r["id"]))
        for i, selected in enumerate(ordered):
            uid = selected["id"]
            q = table[uid]
            prefix = q["input_ids"]
            tokens = selected["tokens"]
            if uid in held_ids or not isinstance(tokens, list) or not tokens:
                raise ValueError(f"Calibration trajectory is held or unavailable: {uid}")
            complete = prefix + tokens
            start = len(prefix) - 1
            positions = sorted(set(np.linspace(start, len(complete) - 1, 24, dtype=int).tolist()
                                   + list(range(max(start, len(complete) - 12), len(complete)))))
            items.append({"id": uid, "domain": domain, "train": i % 4 != 0, "input_ids": complete,
                          "positions": positions, "prompt_tokens": len(prefix)})
    return items, (mfile, math_source.LOCK, signature.COLD, Path(code_plan["source"]))


def sha_string(value):
    import hashlib

    return hashlib.sha256(f"protected_reciprocal_ffn/{value}".encode()).hexdigest()


def freeze():
    if LOCK.exists():
        return signature.study.leases.pinned(LOCK)
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    items, sources = cases_source()
    rows = REPORT / "calibration_cases.json"
    write_json(rows, items)
    refs = (Path(__file__), study.LOCK, study.RECEIPT, evaluation.REG, sibling.LOCK, rows, *sources)
    plan = {"pins": {str(p): sha(p) for p in refs}, "rank_cap": 256, "ridge": .005, "seed": 202612201425,
            "fit_codes_only": True, "rows": str(rows), "cases": len(items),
            "scope": "Retain the reciprocal Q/K weights. Replay existing successful development trajectories "
                     "on that fixed body. Project the code matrix delta away from the span of mathematical "
                     "inputs, then restore its code responses in the same nullspace. Compare a shuffled "
                     "feature basis of equal rank. Only calibration replays guide the physical export."}
    write_json(LOCK, plan)
    return plan


def model_plan():
    reg, _, _ = evaluation.register()
    amp = reg["models"][study.ATTN]
    use = study.read(Path(amp["receipt"]))
    plan = signature.models()
    return plan | {"models": plan["models"] | {study.ATTN: use}}


@torch.inference_mode()
def capture(gpu):
    if CAPTURE.exists():
        return signature.study.leases.pinned(CAPTURE)
    lock = freeze()
    cases = study.read(Path(lock["rows"]))
    state, sections = [], []
    with signature.study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        plan = model_plan()
        model, _ = signature.study.open_role(plan, study.ATTN, device)
        layer = model.model.layers[-1].mlp.down_proj
        with olmo_layer_rope(model):
            for item in cases:
                indices = item["positions"]

                def record(_, args):
                    state.append(args[0][0, indices].detach().cpu())

                h = layer.register_forward_pre_hook(record)
                try:
                    ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
                    model(input_ids=ids, use_cache=False, logits_to_keep=1)
                finally:
                    h.remove()
                sections.append({"id": item["id"], "domain": item["domain"], "train": item["train"],
                                 "positions": len(indices), "token_count": len(item["input_ids"])})
    array = WORK / "replay.npz"
    np.savez(array, inner=torch.cat(state).contiguous().view(torch.int16).numpy())
    result = {"pins": {str(p): sha(p) for p in (LOCK, array)}, "sections": sections,
              "arrays": str(array), "model": study.ATTN, "gpu": gpu}
    write_json(CAPTURE, result)
    print("protected replay", {k: sum(s["positions"] for s in sections if s["domain"] == k) for k in ("math", "code")},
          sum(s["token_count"] for s in sections), flush=True)
    return result


def orthogonal_rows(x, cap):
    _, s, right = torch.linalg.svd(x, full_matrices=False)
    return right[s > s[0] * 1e-6][:cap]


def null_part(value, basis):
    return value - (value @ basis.T) @ basis


def recompile(delta, math_features, code_features, cap, ridge):
    basis = orthogonal_rows(math_features, cap)
    reserved = delta @ basis.T
    fixable = null_part(code_features, basis)
    initial = delta - reserved @ basis
    missing = reserved @ (basis @ code_features.T)
    gram = fixable @ fixable.T
    penalty = ridge * gram.diag().mean()
    system = gram + torch.eye(len(gram), device=gram.device, dtype=gram.dtype) * penalty
    solved = initial + missing @ torch.linalg.solve(system, fixable)
    return solved, len(basis)


def dose_match(weight, direction, reference_norm):
    average = reference_norm / direction.norm()
    base = weight.float()
    lo, hi = float(average * .95), float(average * 1.05)
    candidates = []
    for _ in range(12):
        scale = (lo + hi) / 2
        bf16 = (base + scale * direction).bfloat16()
        actual = float((bf16.float() - base).norm())
        candidates.append((abs(actual - reference_norm), scale, actual))
        if actual < reference_norm:
            lo = scale
        else:
            hi = scale
    _, scale, actual = min(candidates)
    if abs(actual / reference_norm - 1) > 1e-3:
        raise ValueError("Could not match the original BF16 Frobenius norm")
    return (base + scale * direction).bfloat16(), actual


def responses(actual, baseline, values, tags):
    result = {}
    for group in sorted(set(tags)):
        selected = [i for i, tag in enumerate(tags) if tag == group]
        b = values[selected] @ baseline.T
        a = values[selected] @ actual.T
        result[group] = {"positions": len(selected), "old_rms": float(b.square().mean().sqrt()),
                         "new_rms": float(a.square().mean().sqrt()),
                         "change_rms": float((a - b).square().mean().sqrt()),
                         "correlation": float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))}
    return result


@torch.inference_mode()
def fit(gpu):
    if OUT.exists():
        return signature.study.leases.pinned(OUT)
    config, saved = freeze(), signature.study.leases.pinned(CAPTURE)
    baseline = model_plan()["models"][study.ATTN]
    proof = signature.study.leases.pinned(study.ffn.PROOF)["model"]
    tensor_key = study.freeze()["target_ffn"]
    for source in (baseline, proof):
        verify(study.slots(source), source["weights_sha256"])
    tags = [f"{s['domain']}_{'train' if s['train'] else 'check'}"
            for s in saved["sections"] for _ in range(s["positions"])]
    refs = [LOCK, CAPTURE, study.ffn.PROOF]
    branches = {}
    with signature.study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        with (np.load(saved["arrays"], allow_pickle=False) as inputs,
              safe_open(study.slots(baseline), framework="pt", device="cpu") as base,
              safe_open(study.slots(proof), framework="pt", device="cpu") as written):
            x = torch.from_numpy(inputs["inner"]).to(device).view(torch.bfloat16).float()
            weight = base.get_tensor(tensor_key).to(device)
            direct = written.get_tensor(tensor_key).to(device).float() - weight.float()
        reference_norm = float(direct.norm())
        math_x = x[[i for i, group in enumerate(tags) if group == "math_train"]]
        code_x = x[[i for i, group in enumerate(tags) if group == "code_train"]]
        shuffle = torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(config["seed"])).to(device)
        for arm, guards in (("protected", math_x), ("shuffled", math_x.index_select(1, shuffle))):
            direction, rank = recompile(direct, guards, code_x, config["rank_cap"], config["ridge"])
            physical, norm = dose_match(weight, direction, reference_norm)
            actual = physical.float() - weight.float()
            evidence = {"rank": rank, "actual_frobenius": norm, "response": responses(actual, direct, x, tags)}
            if arm == "protected":
                evidence["model"] = exporter.gate.prior.export(baseline, tensor_key, physical.cpu(), (WORK / ROLE).resolve())
            branches[arm] = evidence
            print(arm, evidence["rank"], evidence["actual_frobenius"], evidence["response"], flush=True)
    result = {"pins": {str(p): sha(p) for p in refs}, "role": ROLE, "gpu": gpu,
              "original_frobenius": reference_norm, "branches": branches}
    write_json(OUT, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "capture", "fit"))
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    if options.action == "freeze":
        freeze()
    elif options.action == "capture":
        capture(options.gpu)
    else:
        fit(options.gpu)
