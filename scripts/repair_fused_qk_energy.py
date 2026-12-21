"""Preserve a compressed fusion's Q/K masks while calibrating its RMS energy."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfile
from types import MethodType

import numpy as np
import torch
from compression_nll import load_checkpoint
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import lsq_linear
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.generation_report import bootstrap
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import PROJECTION_CONFIGS
from scripts import eval_olmo_direct_fusion_qk_holdout as previous
from scripts import math_counterfactual_protocol as engine
from scripts import math_fusion_code_readout as cohort
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

LABEL = "math_delta_path_qk_energy_calibration"
REPORT = REPORTS / LABEL
WORK = Path("results/ifeval_fusion") / LABEL
LOCK = REPORT / "protocol.json"
FIT = REPORT / "fit.json"
DEPLOY = REPORT / "deployment.json"
SOURCE = previous.STAGED
DENSE = cohort.MODELS["anchor"].parent
TARGET = previous.prior.ARTIFACTS / "directional-direct-qk-energy"
STAGES = ("development", "original")
ROLES = ("dense", "original", "calibrated", "oracle")


def freeze():
    fixed = cohort.freeze()
    raw = cohort.generated("trace", "anchor")
    paths = {row["id"]: row for row in raw["rows"]}
    fitting, verification = [], []
    for task in ("gsm_diag", "mbpp_diag"):
        eligible = [card for card in fixed["cohorts"]["trace"]
                    if card["row"]["task"] == task and paths[card["row"]["id"]]["correct"]]
        eligible.sort(key=lambda a: hashlib.sha256(f"qk-energy-v1/{a['row']['id']}".encode()).digest())
        if len(eligible) < 10:
            raise ValueError("Insufficient successful natural anchor paths")
        for i, card in enumerate(eligible[:10]):
            name = card["row"]["id"]
            tokens = card["input"] + paths[name]["generated"][:128]
            entry = {"id": name, "task": task, "tokens": tokens, "positions": list(range(0, len(tokens), 3))}
            (fitting if i < 5 else verification).append(entry)
    prior, settings, _ = previous.prior.plan()
    files = (Path(__file__), cohort.LOCK, cohort.WORK / "trace_anchor.json", previous.LOCK,
             previous.FOLDER / "deployment.json", cohort.MODELS["anchor"], Path(engine.__file__),
             Path("src/drydistill/query_compact.py"), Path("scripts/compression_nll.py"))
    out = {"sources": {str(path): sha(path) for path in files}, "settings": settings,
           "fit": fitting, "mechanism_only": verification,
           "cohorts": {"development": fixed["cohorts"]["development"], "original": prior["cohort"]["holdout"]},
           "rule": "Keep all Q/K masks and rank budget fixed. Closed-form bounded relative-energy least squares "
                   "with per-row prior at one, projection-specific, no gradient update or test selection.",
           "oracle": "Replace only the discarded-energy slot with the exact energy of the original dropped rows "
                     "before the same BF16 cast. Original retained coordinates and rotary gains stay unchanged.",
           "guards": "Use both math and code with equal prompt weights. Assess fresh development before reporting "
                     "reuse of previously observed external evaluation. Oracle is a diagnosis, not a deployable arm."}
    REPORT.mkdir(parents=True, exist_ok=True)
    if LOCK.exists() and out != read_json(LOCK):
        raise ValueError("Previously frozen energy experiment differs")
    if not LOCK.exists():
        write_json(LOCK, out)
    return out


def projection_inventory():
    cfg = read_json(SOURCE / "config.json")
    output = {}
    for kind, config_key in PROJECTION_CONFIGS.items():
        for layer, settings in enumerate(cfg[config_key]):
            prefix = f"model.layers.{layer}.self_attn.{kind}_proj"
            if settings["rank"] != 9 or not settings["diagonal"]:
                raise ValueError("Expected the original eight PCA directions and one diagonal row")
            output[f"{prefix}.weight"] = (layer, kind, settings)
    return output


def features(hidden, basis):
    linear = F.linear(hidden, basis[:-1]).float().square()
    diagonal = hidden.float().square() @ basis[-1].float().square()
    return torch.cat((linear, diagonal[:, None]), dim=1)


def solve(x, target):
    # Penalize relative perturbations to scale in directions weighted by the
    # diagonal of the observed Gram. A tiny isotropic term handles null rows.
    weight = (0.03 * x.square().sum(0).clamp_min(1e-12)).sqrt()
    regularizer = torch.diag(weight)
    lhs = torch.cat((x, regularizer))
    rhs = torch.cat((target, weight))
    fit = lsq_linear(lhs.numpy().astype(np.float64), rhs.numpy().astype(np.float64),
                     bounds=(0.25, 4.0), tol=1e-10)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Failed deterministic energy least squares: {fit.message}")
    return torch.from_numpy(fit.x).float()


def RMS_error(retained, estimate, original, eps):
    return ((original + eps) / (retained + estimate.sqrt().bfloat16().float().square() + eps)).sqrt() - 1


def validate_base():
    deployed = read_json(previous.FOLDER / "deployment.json")
    verify(SOURCE / "model.safetensors", deployed["model_sha256"])
    for name, digest in deployed["model_metadata_sha256"].items():
        verify(SOURCE / name, digest)


@torch.inference_mode()
def fit(device):
    plan = freeze()
    if FIT.exists() and DEPLOY.exists():
        verify(LOCK, read_json(FIT)["protocol_sha256"])
        verify(TARGET / "model.safetensors", read_json(DEPLOY)["weight_sha256"])
        return
    validate_base()
    torch.cuda.set_device(device)
    torch.manual_seed(plan["settings"]["seed"])
    teacher = cohort.checkpoint("anchor", cohort.freeze())
    fixed = projection_inventory()
    collected = {key: {} for key in fixed}
    handles = []
    current = {}
    with safe_open(SOURCE / "model.safetensors", framework="pt", device="cpu") as src:
        for key, (layer, kind, cfg) in fixed.items():
            basis = src.get_slice(key)[len(cfg["keep"]):].to(device)
            keep = torch.tensor(cfg["keep"], device=device)
            dropped = torch.ones(teacher.config.hidden_size, device=device, dtype=torch.bool)
            dropped[keep] = False

            def capture(_, args, result, *, key=key, basis=basis, keep=keep, dropped=dropped):
                h = args[0][0, current["positions"]]
                raw = result[0, current["positions"]].float().square()
                detail = {
                    "hidden": h.cpu(),
                    "basis_components": features(h, basis).cpu(),
                    "removed": raw[:, dropped].sum(1).cpu(),
                    "retained": raw[:, keep].sum(1).cpu(),
                    "original": raw.sum(1).cpu(),
                }
                collected[key][current["id"]] = detail

            module = getattr(teacher.model.layers[layer].self_attn, f"{kind}_proj")
            handles.append(module.register_forward_hook(capture))
    try:
        with olmo_layer_rope(teacher):
            for case in plan["fit"] + plan["mechanism_only"]:
                current.update(case)
                teacher.model(torch.tensor([case["tokens"]], device=device), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    del teacher
    torch.cuda.empty_cache()
    eps = read_json(SOURCE / "config.json")["rms_norm_eps"] * 4096
    audit, update = {}, {}
    with safe_open(SOURCE / "model.safetensors", framework="pt", device="cpu") as src:
        for key, data in collected.items():
            basis = src.get_slice(key)[len(fixed[key][2]["keep"]):]
            fit_groups = [data[e["id"]] for e in plan["fit"]]
            x, y = [], []
            for row in fit_groups:
                norm = (row["original"] + eps) * np.sqrt(len(row["original"]))
                x.append(row["basis_components"] / norm[:, None])
                y.append(row["removed"] / norm)
            alpha = solve(torch.cat(x), torch.cat(y))
            updated = (basis.float() * alpha.sqrt()[:, None]).bfloat16()
            update[key] = updated
            per_case = {}
            for item in plan["fit"] + plan["mechanism_only"]:
                row = data[item["id"]]
                actual = features(row["hidden"].to(device), updated.to(device)).sum(1).cpu()
                error = {}
                for role, energy in (("original", row["basis_components"].sum(1)), ("calibrated", actual),
                                     ("oracle", row["removed"])):
                    ratio = RMS_error(row["retained"], energy, row["original"], eps)
                    error[role] = float(ratio.square().mean())
                per_case[item["id"]] = error
            audit[key] = {"coefficients": alpha.tolist(), "errors": per_case,
                          "updated_bf16_values": int((basis != updated).sum())}
    write_json(FIT, {"protocol_sha256": sha(LOCK), "forward_calls": 20, "backward_calls": 0,
                     "input_positions": {split: sum(len(x["tokens"]) for x in plan[split])
                                         for split in ("fit", "mechanism_only")},
                     "projections": audit})
    TARGET.mkdir(parents=True, exist_ok=True)
    with safe_open(SOURCE / "model.safetensors", framework="pt", device="cpu") as src:
        keys = src.keys()
        tensors = {k: src.get_tensor(k) for k in keys}
        for key, basis in update.items():
            tensors[key] = tensors[key].clone()
            tensors[key][-len(basis):] = basis
        temporary = TARGET / "model.pending"
        save_file(tensors, temporary, metadata={"format": "pt"})
        final = TARGET / "model.safetensors"
        temporary.replace(final)
        with safe_open(final, framework="pt", device="cpu") as built:
            if any(not torch.equal(v.view(torch.int16), built.get_tensor(k).view(torch.int16))
                   for k, v in tensors.items()):
                raise ValueError("Checkpoint reload differs from the actual BF16 fold")
    copies = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "special_tokens_map.json")
    for name in copies:
        copyfile(SOURCE / name, TARGET / name)
    count = sum(t.numel() for t in tensors.values())
    if count != previous.COUNT:
        raise ValueError("The original parameter budget must be exact")
    receipt = {"protocol_sha256": sha(LOCK), "fit_sha256": sha(FIT), "weight_sha256": sha(final),
               "parameter_count": count, "output": str(TARGET),
               "configuration_sha256": sha(TARGET / "config.json")}
    write_json(DEPLOY, receipt)
    print("calibrated", sha(DEPLOY), flush=True)


def install_oracle(model, device):
    """Change only the energy slot for a nondeployment causal comparison."""
    from drydistill.fusion_export import Weights

    source = Weights(DENSE)
    for file, checksum in read_json(cohort.MODELS["anchor"])["shards"].items():
        verify(DENSE / file, checksum)
    for key, (layer, kind, _) in projection_inventory().items():
        projection = getattr(model.model.layers[layer].self_attn, f"{kind}_proj")
        dense = source.tensor(key, device)
        dropped = torch.ones(projection.out_features, dtype=torch.bool, device=device)
        dropped[projection.keep] = False
        old = projection.forward

        def exact(self, hidden, *, dense=dense, dropped=dropped, old=old):
            result = old(hidden)
            energy = F.linear(hidden, dense)[..., dropped].float().square().sum(-1)
            result[..., self.energy_slot] = energy.sqrt().to(result.dtype)
            return result

        projection.forward = MethodType(exact, projection)


def receipt(role):
    return cohort.MODELS["anchor"] if role == "dense" else (
        DEPLOY if role == "calibrated" else previous.FOLDER / "deployment.json")


@torch.inference_mode()
def run(stage, role, device):
    plan = freeze()
    path = WORK / f"{stage}_{role}.json"
    if path.exists():
        read_run(stage, role)
        return
    validate_base()
    torch.cuda.set_device(device)
    cfg = plan["settings"]
    torch.manual_seed(cfg["seed"])
    tok = Tokenizer.from_file(cfg["tokenizer"])
    if role == "dense":
        model = cohort.checkpoint("anchor", cohort.freeze())
    else:
        folder = TARGET if role == "calibrated" else SOURCE
        if role == "calibrated":
            identity = read_json(DEPLOY)
            verify(LOCK, identity["protocol_sha256"])
            verify(TARGET / "model.safetensors", identity["weight_sha256"])
            verify(TARGET / "config.json", identity["configuration_sha256"])
        model = load_checkpoint(folder, device)
        if role == "oracle":
            install_oracle(model, device)
    expected = previous.ORIGINAL if role == "dense" else previous.COUNT
    if sum(p.numel() for p in model.parameters()) != expected:
        raise ValueError("Mismatched stored student budget")
    rows, preflight = engine.generate(model, plan["cohorts"][stage], tok, cfg)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(path, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt(role)),
                      "preflight": preflight, "rows": rows})
    print(stage, role, len(rows), sha(path), flush=True)


def read_run(stage, role):
    if stage == "original" and role == "dense":
        return previous.prior.checked_run("holdout", "directional")["rows"]
    if stage == "original" and role == "original":
        data = read_json(previous.RUN)
        verify(previous.LOCK, data["evaluation_protocol_sha256"])
        verify(previous.ENTITY / "fusion.json", data["checkpoint_sha256"])
        return data["rows"]
    data = read_json(WORK / f"{stage}_{role}.json")
    verify(LOCK, data["protocol_sha256"])
    verify(receipt(role), data["checkpoint_sha256"])
    return data["rows"]


def summarize(stage, roles):
    plan = freeze()
    items = plan["cohorts"][stage]
    math = sorted(x["row"]["id"] for x in items if x["row"]["task"] == "gsm_diag")
    code = sorted(x["row"]["id"] for x in items if x["row"]["task"] == "mbpp_diag")
    raw = [read_run(stage, role) for role in roles]
    rows = [{x["id"]: x for x in observations} for observations in raw]
    if any(set(x) != set(math + code) or len(x) != len(z) for x, z in zip(rows, raw, strict=True)):
        raise ValueError("Generation roles are not paired")
    metrics = {"math": np.array([[r[i]["correct"] for i in math] for r in rows], dtype=float),
               "complete": np.array([[r[i]["correct"] and r[i]["finish"] != "length" for i in math]
                                     for r in rows], dtype=float),
               "code": np.array([[r[i]["correct"] for i in code] for r in rows], dtype=float)}
    output = {"protocol_sha256": sha(LOCK), "math_items": len(math), "code_items": len(code),
              "counts": {m: dict(zip(roles, map(int, v.sum(1)), strict=True)) for m, v in metrics.items()},
              "paired": {}, "code_by_id": {r: dict(zip(code, map(int, metrics["code"][j]), strict=True))
                                           for j, r in enumerate(roles)}}
    for metric in ("math", "complete"):
        point, draws = bootstrap({"math_metric": metrics[metric], "code": metrics["code"]}, 10_000, 20261219)
        compared = {}
        for i, role in enumerate(roles):
            if role in ("dense", "original"):
                continue
            compared[role] = {
                ref: {m: paired(p[i] - p[j], draws[m][i] - draws[m][j]) for m, p in point.items()}
                for j, ref in enumerate(roles) if ref in ("dense", "original")
            }
        output["paired"][metric] = compared
    write_json(REPORT / f"{stage}_scores.json", output)
    print(stage, output["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "fit", "score", *STAGES))
    parser.add_argument("role", nargs="?")
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "fit":
        fit(args.device)
    elif args.action == "score":
        if args.role not in STAGES:
            parser.error("Score requires a stage")
        summarize(args.role, ROLES)
    elif args.role not in ROLES:
        parser.error("Generate requires a known role")
    else:
        run(args.action, args.role, args.device)
