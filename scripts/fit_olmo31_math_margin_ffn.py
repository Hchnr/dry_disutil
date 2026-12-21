"""Fold two-teacher conditional math margins into one existing full-size FFN."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_ffn_leave_one_fork as derivative
from scripts import capture_olmo31_math_margin_ffn as capture
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts.fit_olmo31_native_branch_map import randomized_design
from scripts.ifeval_run import sha, verify, write_json
from scripts.query_layered_frontier import write_student

REPORT, WORK = capture.REPORT, capture.WORK
LOCK, FIT, CHECKPOINTS, SHADOW = (REPORT / name for name in
                                 ("fit_protocol.json", "fit.json", "checkpoints.json", "shadow.json"))
VARIANTS = ("transport", "control")
read = capture.read


def freeze():
    capture.checked()
    if not LOCK.exists():
        files = (Path(__file__), capture.LOCK, Path(derivative.__file__),
                 Path("scripts/fit_olmo31_native_branch_map.py"), Path("scripts/query_layered_frontier.py"))
        write_json(LOCK, {"files": {str(path): sha(path) for path in files},
                          "method": "One final-down update from fit references. Rotate the Gram in the code "
                                    "complement for the control. Match physical BF16 dose and reopen both "
                                    "checkpoints on native independent shadow prefixes."})
    plan = read(LOCK)
    for path, digest in plan["files"].items():
        verify(Path(path), digest)
    return plan


def captures():
    plan = capture.checked()
    cases = trial.old_guard.checked()["cases"]
    records, fingerprints = {}, {}
    for role in capture.ROLES:
        path = capture.role_path(role)
        receipt = read(REPORT / f"{role}_capture.json")
        verify(capture.LOCK, receipt["protocol_sha256"])
        verify(path, receipt["capture_sha256"])
        payload = torch.load(path, map_location="cpu", weights_only=True)
        verify(capture.LOCK, payload["protocol_sha256"])
        if payload["role"] != role or payload["shards"] != plan["models"][role]["shards"]:
            raise ValueError("Capture came from a different physical model")
        capture.check_case_rows(cases["math"] + (cases["code"] if role == "fusion" else []), payload["records"])
        records[role] = payload["records"]
        fingerprints[role] = {"capture_sha256": sha(path), "replay_input_tokens": payload["costs"]}
    return records, fingerprints, cases


def eligible(cases, records, plan, device):
    rules = plan["fit"]
    allowed = torch.tensor(plan["semantic_math_ids"], device=device)
    chosen = []
    for case in cases:
        key = case["id"]
        a, c, m = (records[role][key]["logits"].to(device).float() for role in capture.ROLES)
        target = records["fusion"][key]["targets"].to(device)
        index = torch.arange(len(target), device=device)
        other = a.clone()
        other[index, target] = -torch.inf
        rival = other.argmax(1)
        margins = [x[index, target] - x[index, rival] for x in (a, c, m)]
        benefit = margins[2] - torch.maximum(margins[0], margins[1])
        rank = (m > m[index, target][:, None]).sum(1) + 1
        keep = (torch.isin(target, allowed) & (margins[0] <= rules["necessary_anchor_margin"])
                & torch.isfinite(benefit) & (benefit >= rules["math_extra_margin"])
                & (rank <= rules["math_gold_rank_cap"]))
        order = torch.argsort(benefit.masked_fill(~keep, -torch.inf), descending=True, stable=True)
        order = order[:rules["max_selected_per_case"]]
        for idx in order[keep[order]].tolist():
            chosen.append({"case": key, "slot": idx, "target": int(target[idx]), "rival": int(rival[idx]),
                           "anchor_margin": float(margins[0][idx]), "code_margin": float(margins[1][idx]),
                           "math_margin": float(margins[2][idx]), "rank": int(rank[idx]),
                           "gain": min(float(benefit[idx]), rules["max_step_logit_gain"])})
    return chosen


def factors(p, cases, records, selected, weights, device):
    a = records["fusion"]
    key, down, final = (
        torch.stack([a[row["case"]][kind][row["slot"]] for row in selected]).to(device).float()
        for kind in ("key", "down", "before_final")
    )
    control = torch.cat([a[c["id"]]["key"] for c in cases["code"] if c["subset"] == "fit"]).to(device)
    target = [row["target"] for row in selected]
    rival = [row["rival"] for row in selected]
    out = (weights["lm_head.weight"][target].float() - weights["lm_head.weight"][rival].float()).to(device)
    cfg = read(Path(p["models"]["fusion"]["path"]) / "config.json")
    layer = f"model.layers.{cfg['num_hidden_layers'] - 1}"
    ff_gain = weights[f"{layer}.post_feedforward_layernorm.weight"].to(device).float()
    prior_gain = weights["model.norm.weight"].to(device).float()
    eps = cfg["rms_norm_eps"]
    grad = derivative.pullback(derivative.pullback(out, final, prior_gain, eps), down, ff_gain, eps)
    bump = torch.tensor([row["gain"] for row in selected], device=device)
    residual = grad * (bump / grad.square().sum(1).clamp_min(1e-20))[:, None]
    max_norm = p["fit"]["max_relative_down_response"] * down.norm(dim=1)
    cap = (max_norm / residual.norm(dim=1).clamp_min(1e-20)).clamp_max(1)
    residual *= cap[:, None]
    z = F.normalize(control.double(), dim=1)
    eig, vec = torch.linalg.eigh(z @ z.T)
    keep = eig > eig[-1] * 1e-8
    guard = ((vec[:, keep].T @ z) / eig[keep].sqrt()[:, None]).float()
    x = key - (key @ guard.T) @ guard
    gram = x @ x.T
    diag = gram.diag().mean()
    if diag <= 0 or not torch.isfinite(diag):
        raise ValueError("FFN math activations were lost after code protection")
    alpha = torch.linalg.solve(
        gram + p["fit"]["lambda"] * diag * torch.eye(len(x), device=device), residual
    )
    sham = randomized_design(x, guard)
    error = (sham @ sham.T - gram).norm() / gram.norm()
    if float(error) > 1e-5:
        raise ValueError("The control doesn't preserve the code-orthogonal Gram")
    proof = {"tensor": f"{layer}.mlp.down_proj.weight", "protected_code_positions": len(control),
             "guard_rank": len(guard), "sham_gram_error": float(error), "cap_active": int((cap < 1).sum()),
             "native_response_relative_error": float((gram @ alpha - residual).norm() / residual.norm())}
    return alpha.T @ x, alpha.T @ sham, proof


def quantize(anchor, delta, rotated):
    orig = anchor.float()
    update = (orig + delta).bfloat16()
    dose = float((update.float() - orig).square().sum(dtype=torch.float64))
    if dose == 0:
        raise ValueError("No physical BF16 coefficient was changed")
    lo, hi = 0., 2.
    best = None
    for _ in range(18):
        mid = (lo + hi) / 2
        control = (orig + mid * rotated).bfloat16()
        energy = float((control.float() - orig).square().sum(dtype=torch.float64))
        error = abs(energy - dose) / dose
        if best is None or error < best[0]:
            best = error, control, energy, mid
        if energy < dose:
            lo = mid
        else:
            hi = mid
    assert best is not None
    return {"transport": update, "control": best[1]}, {
        "bf16_square_doses": {"transport": dose, "control": best[2]},
        "relative_dose_error": best[0], "rotation_scale": best[3]}


@torch.inference_mode()
def fit(device):
    p = capture.checked()
    freeze()
    if FIT.exists():
        raise FileExistsError(FIT)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    records, fingerprints, cases = captures()
    selected = eligible([row for row in cases["math"] if row["subset"] == "fit"], records, p, device)
    cover = Counter(row["case"] for row in selected)
    report = {"protocol_sha256": sha(LOCK), "capture_protocol_sha256": sha(capture.LOCK),
              "replayed_inputs": fingerprints, "fit_rows": selected, "by_case": dict(cover),
              "positions": len(selected), "cases": len(cover), "exported": False}
    rules = p["fit"]
    if len(selected) < rules["min_math_fit_positions"] or len(cover) < rules["min_math_fit_cases"]:
        write_json(FIT, report | {"reason": "Insufficient registered math-support positions"})
        print("fit coverage gate", len(selected), len(cover), flush=True)
        return
    base = Path(p["models"]["fusion"]["path"])
    file = base / "model.safetensors"
    verify(file, p["models"]["fusion"]["shards"][file.name])
    with safe_open(file, framework="pt", device="cpu") as handle:
        state = {name: handle.get_tensor(name) for name in handle.keys()}
    target, rotated, audit = factors(p, cases, records, selected, state, device)
    name = audit["tensor"]
    updated, dose = quantize(state[name].to(device), target, rotated)
    report |= {"direction": audit, "bf16": dose}
    if dose["relative_dose_error"] > rules["max_sham_relative_bf16_square_dose_error"]:
        write_json(FIT, report | {"reason": "Physical BF16 dose did not match"})
        return
    models = {}
    for role, tensor in updated.items():
        weights = state | {name: tensor.cpu()}
        path = WORK / role
        digest = write_student(weights, read(base / "config.json"), base, path)
        (path / "config.json").write_bytes((base / "config.json").read_bytes())
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as check:
            if set(check.keys()) != set(weights) or any(
                not torch.equal(check.get_tensor(k), expected) for k, expected in weights.items()
            ):
                raise ValueError("Physical reload did not reproduce all tensors")
        models[role] = {"path": str(path), "shards": {"model.safetensors": digest}, "parameters": trial.PARAMETERS}
    write_json(FIT, report | {"exported": True})
    write_json(CHECKPOINTS, {"protocol_sha256": sha(LOCK), "fit_sha256": sha(FIT), "models": models,
                             "changed_tensor": name, "physical_tensors_reopened": True})
    print("fit coverage", len(selected), len(cover), audit, dose, flush=True)


@torch.inference_mode()
def shadow(role, device):
    p = capture.checked()
    freeze()
    proof = read(CHECKPOINTS)
    verify(LOCK, proof["protocol_sha256"])
    verify(FIT, proof["fit_sha256"])
    output = WORK / f"{role}_shadow.pt"
    if output.exists():
        raise FileExistsError(output)
    model = trial.model_for(p | {"models": proof["models"]}, role, device)
    cases = trial.old_guard.checked()["cases"]
    rows = [case for domain in ("math", "code") for case in cases[domain] if case["subset"] == "shadow"]
    data, tokens = {}, 0
    with olmo_layer_rope(model):
        for case in rows:
            ids = torch.tensor(case["input"], device=device)[None]
            tokens += ids.numel()
            where = torch.tensor(case["positions"], device=device)
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, where]
            data[case["id"]] = {"logits": model.lm_head(h).cpu(), "targets": ids[0, where + 1].cpu()}
    capture.check_case_rows(rows, data)
    pending = output.with_suffix(".pending")
    torch.save({"protocol_sha256": sha(LOCK), "export_sha256": sha(CHECKPOINTS),
                "role": role, "records": data, "input_tokens": tokens}, pending)
    pending.replace(output)
    print(role, "actual shadow", len(rows), tokens, sha(output), flush=True)


def ordinary_metrics(anchor, current, labels):
    at = torch.arange(len(labels))
    change = -current.log_softmax(dim=1)[at, labels] + anchor.log_softmax(dim=1)[at, labels]
    return {"positions": len(labels), "nll_change": float(change.mean()),
            "top1_kept": int((current.argmax(-1) == anchor.argmax(-1)).sum()),
            "target_top1_before": int((anchor.argmax(-1) == labels).sum()),
            "target_top1_after": int((current.argmax(-1) == labels).sum())}


def score_shadow():
    p = capture.checked()
    freeze()
    raw, provenance, cases = captures()
    math = [row for row in cases["math"] if row["subset"] == "shadow"]
    code = [row for row in cases["code"] if row["subset"] == "shadow"]
    positive = eligible(math, raw, p, "cpu")
    anchors = raw["fusion"]
    stats, files, costs = {}, {}, {}
    for role in VARIANTS:
        path = WORK / f"{role}_shadow.pt"
        evidence = torch.load(path, map_location="cpu", weights_only=True)
        verify(LOCK, evidence["protocol_sha256"])
        verify(CHECKPOINTS, evidence["export_sha256"])
        if evidence["role"] != role:
            raise ValueError("Shadow logits are attributed to the wrong variant")
        files[role], costs[role] = sha(path), evidence["input_tokens"]
        data = evidence["records"]
        capture.check_case_rows(math + code, data)
        scores = {}
        for domain, items in (("math", math), ("code", code)):
            scores[domain] = ordinary_metrics(
                torch.cat([anchors[row["id"]]["logits"] for row in items]).float(),
                torch.cat([data[row["id"]]["logits"] for row in items]).float(),
                torch.cat([anchors[row["id"]]["targets"] for row in items]),
            )
        if positive:
            scores["eligible_math"] = ordinary_metrics(
                torch.stack([anchors[row["case"]]["logits"][row["slot"]] for row in positive]).float(),
                torch.stack([data[row["case"]]["logits"][row["slot"]] for row in positive]).float(),
                torch.tensor([row["target"] for row in positive]),
            )
        stats[role] = scores
    coverage = len({row["case"] for row in positive})
    rules = p["fit"]
    t, c = (stats[role] for role in VARIANTS)
    passed = (
        len(positive) >= rules["min_math_shadow_positions"] and coverage >= rules["min_math_shadow_cases"]
        and t["eligible_math"]["nll_change"] < min(0, c["eligible_math"]["nll_change"])
        and t["math"]["nll_change"] <= rules["max_math_shadow_nll_increase"]
        and t["code"]["nll_change"] <= rules["max_code_shadow_nll_increase"]
        and t["code"]["top1_kept"] >= rules["min_code_shadow_top1_fraction"] * t["code"]["positions"]
    )
    result = {"protocol_sha256": sha(LOCK), "export_sha256": sha(CHECKPOINTS), "actual_native_shadow_sha256": files,
              "capture_provenance": provenance, "shadow_input_tokens": costs, "variants": stats,
              "eligible_positions": len(positive), "eligible_cases": coverage, "passed": passed}
    write_json(SHADOW, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="stage", required=True)
    command.add_parser("freeze")
    command.add_parser("fit").add_argument("device")
    execute = command.add_parser("shadow")
    execute.add_argument("role", choices=VARIANTS)
    execute.add_argument("device")
    command.add_parser("score")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "fit":
        fit(args.device)
    elif args.stage == "shadow":
        shadow(args.role, args.device)
    else:
        score_shadow()
