"""Fold a Math-minus-base OV function into the original native Code shape."""

import argparse
import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.fusion_export import Weights
from scripts import olmo31_execution_delta_restore as evaluation
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.olmo_swiglu_function_arithmetic import interpolate


REPORT = REPORTS / "olmo_ov_product_transport"
PLAN = REPORT / "plan.json"
WORK = Path("results/ifeval_fusion/olmo_ov_product_transport")
CACHE = Path("/tmp/dry_disutil_20261218/olmo_ov_product_transport")
BASE = Path("data/models/olmo-base")
LAYERS, HEADS, WIDTH, ALPHA = tuple(range(16, 32)), 32, 128, .625


def read(path):
    return json.loads(Path(path).read_bytes())


def checked():
    plan = read(PLAN)
    for f, expected in plan["sources"].items():
        verify(Path(f), expected)
    return plan


def freeze():
    if PLAN.is_file():
        return checked()
    old = read(evaluation.LOCK)
    prior = {role: evaluation.raw("blind", role) for role in evaluation.ROLES[:3]}
    for role, path in prior.items():
        record = read(path)
        verify(evaluation.LOCK, record["protocol_sha256"])
        verify(evaluation.receipt(role), record["checkpoint_sha256"])
        if not all(record["preflight"]["top1"]) or len(record["rows"]) != len(old["blind"]):
            raise ValueError(f"Incomplete exact native reference: {role}")
    files = (Path(__file__), Path(evaluation.__file__), evaluation.LOCK, BASE / "source.json",
             *(evaluation.receipt(role) for role in prior), *prior.values(),
             *map(Path, ("scripts/olmo_swiglu_function_arithmetic.py", "scripts/compression_nll.py",
                         "src/drydistill/generation.py", "src/drydistill/code_test.py", "src/drydistill/olmo_decode.py",
                         "src/drydistill/olmo_rope.py", "src/drydistill/fusion_export.py")))
    plan = {key: old[key] for key in ("blind", "settings", "parameters", "bootstrap")}
    plan |= {"sources": {str(f): sha(f) for f in files}, "reference_protocol_sha256": sha(evaluation.LOCK),
             "reference_paths": {k: str(v) for k, v in prior.items()}, "zero_based_layers": list(LAYERS),
             "heads": HEADS, "head_width": WIDTH, "alpha": ALPHA,
             "target": "Per fixed head, best rank-128 approximation to O_C V_C + .625*(O_M V_M-O_B V_B). Anchored to original Code V row coordinates by least squares. Hold original donor_only FFN and Code3.1 QK fixed.",
             "control": "Original donor_only plus unaligned Math3.1-minus-base V/O, per-matrix actual BF16 displacement matched to the folded product variant.",
             "admission": "Paired strict explicit-and-EOS math plus physical code equal-weight mean has positive lower 95% bound on resampled maximum teacher; positive point versus both controls; absolute code pass count at least original Code3.1. Original full quality qualification is separate."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(PLAN, plan)
    print("frozen", sha(PLAN), flush=True)
    return plan


def heads(v, o):
    return v.reshape(HEADS, WIDTH, -1), o.reshape(o.shape[0], HEADS, WIDTH).permute(1, 0, 2)


def product_norm(outputs, values):
    left = torch.cat(outputs, dim=-1).double()
    right = torch.cat(values, dim=-2).double()
    return ((left.mT @ left) * (right @ right.mT)).sum(dim=(-1, -2)).clamp_min(0)


def project(vo, alpha):
    (vc, oc), (vm, om), (vb, ob) = vo
    width = vc.shape[-2]
    left = torch.cat((oc, alpha * om, -alpha * ob), dim=-1)
    right = torch.cat((vc, vm, vb), dim=-2)
    a, ar = torch.linalg.qr(left, mode="reduced")
    b, br = torch.linalg.qr(right.mT, mode="reduced")
    u, singular, vh = torch.linalg.svd(ar @ br.mT, full_matrices=False)
    rows = vh[..., :width, :] @ b.mT
    amp = singular[..., :width].sqrt()
    unaligned_o = (a @ u[..., :width]) * amp.unsqueeze(-2)
    gauge = (vc @ rows.mT) / amp.unsqueeze(-2)
    aligned_v = gauge @ (amp.unsqueeze(-1) * rows)
    aligned_o = torch.linalg.solve(gauge.mT, unaligned_o.mT).mT
    return aligned_v, aligned_o, singular[..., width:].double().square().sum(-1)


def confirm_zero_limit(device):
    rng = torch.Generator(device=device).manual_seed(20261219)
    v = torch.randn((2, 8, 48), device=device, dtype=torch.float64, generator=rng)
    o = torch.randn((2, 48, 8), device=device, dtype=torch.float64, generator=rng)
    (a, b, omitted) = project(((v, o), (-v, o), (v, -o)), 0.)
    error = max(float((v - a).abs().max()), float((o - b).abs().max()), float(omitted.max()))
    if error > 1e-10:
        raise ValueError("OV factor rule failed to recover Code exactly at zero dose")
    return error


def checked_source_folders():
    folders = (evaluation.folder("code31"), evaluation.folder("math31"), BASE)
    refs = list(map(Weights, folders))
    for folder, weights in zip(folders, refs, strict=True):
        cfg = weights.cfg
        if (cfg["hidden_size"] != HEADS * WIDTH or cfg["num_attention_heads"] != HEADS
                or cfg["num_key_value_heads"] != HEADS or cfg.get("attention_bias")):
            raise ValueError(f"The audited factor shapes require nonshared value heads: {folder}")
        for name, expected in weights.source["weights"].items():
            verify(folder / name, expected)
    return refs


@torch.inference_mode()
def construct(device):
    plan = checked()
    torch.cuda.set_device(device)
    anchor = evaluation.folder("donor_only")
    artifact = anchor / "model.safetensors"
    verify(artifact, read(evaluation.receipt("donor_only"))["weights_sha256"])
    starting = monotonic()
    sources = checked_source_folders()
    analytic_zero_error = confirm_zero_limit(device)
    modifications = {role: {} for role in evaluation.ROLES[3:]}
    statistics = []
    with ExitStack() as stack:
        maps = [{name: stack.enter_context(safe_open(weights.path / name, framework="pt", device="cpu"))
                 for name in weights.source["weights"]} for weights in sources]
        original = stack.enter_context(safe_open(artifact, framework="pt", device="cpu"))
        for layer in LAYERS:
            names = [f"model.layers.{layer}.self_attn.{p}_proj.weight" for p in ("v", "o")]
            source = [[shards[w.mapping[k]].get_tensor(k).to(device) for k in names]
                      for w, shards in zip(sources, maps, strict=True)]
            if any(not torch.equal(w.cpu(), original.get_tensor(k)) for k, w in zip(names, source[0], strict=True)):
                raise ValueError("The inherited donor_only checkpoint also changed the original V/O anchor")
            vo = [heads(*[w.float() for w in weights]) for weights in source]
            vnew, onew, tails = [], [], []
            for begin in range(0, HEADS, 4):
                vb, ob, discarded = project([(v[begin:begin + 4], o[begin:begin + 4]) for v, o in vo], ALPHA)
                vnew.append(vb)
                onew.append(ob)
                tails.append(discarded)
            matrix = (torch.cat(vnew).reshape_as(source[0][0]), torch.cat(onew).permute(1, 0, 2).reshape_as(source[0][1]))
            fitted = [m.bfloat16() for m in matrix]
            matched, audit = [], []
            for i, name in enumerate(names):
                w = source[0][i].float()
                dose = (fitted[i].float() - w).square().sum(dtype=torch.float64).item()
                other, energy, scale, selected = interpolate(w, source[1][i].float() - source[2][i].float(), dose,
                                                              2 * layer + i)
                audit.append({"tensor": name, "fitted_bf16_energy": dose, "control_bf16_energy": energy,
                              "matched_scale": scale, "bf16_boundary_coordinates": selected})
                matched.append(other)
            measure = {role: heads(*weights) for role, weights in (("restore", fitted), ("uniform", matched))}
            (vc, oc), (vm, om), (vb, ob) = vo
            increment, errors = [], {k: [] for k in measure}
            for begin in range(0, HEADS, 4):
                sl = slice(begin, begin + 4)
                increment.append(product_norm((ALPHA * om[sl], -ALPHA * ob[sl]), (vm[sl], vb[sl])))
                for role, (v, o) in measure.items():
                    errors[role].append(product_norm((oc[sl], ALPHA * om[sl], -ALPHA * ob[sl], -o[sl].float()),
                                                      (vc[sl], vm[sl], vb[sl], v[sl].float())))
            result = {"layer": layer, "doses": audit, "target_increment_energy": torch.cat(increment).tolist(),
                      "optimal_rank128_error": torch.cat(tails).tolist(),
                      "bf16_product_error": {k: torch.cat(v).tolist() for k, v in errors.items()}}
            statistics.append(result)
            for role, weights in zip(evaluation.ROLES[3:], (fitted, matched), strict=True):
                modifications[role].update({k: v.cpu() for k, v in zip(names, weights, strict=True)})
            print("layer", layer, "physical product error", {k: sum(v) for k, v in result["bf16_product_error"].items()}, flush=True)
        output = {"plan_sha256": sha(PLAN), "anchor_sha256": sha(evaluation.receipt("donor_only")),
                  "zero_dose_fp64_test_max_abs_error": analytic_zero_error, "layers": statistics,
                  "new_tokens": 0, "new_model_forward": 0, "new_backward": 0, "elapsed_seconds_before_save": monotonic() - starting}
        write_json(REPORT / "fit.json", output)
        original_keys = set(original.keys())
        untouched = {k: original.get_tensor(k) for k in original_keys - modifications["restore"].keys()}
        for role, values in modifications.items():
            directory = CACHE / role
            directory.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                if (anchor / name).is_file():
                    shutil.copy2(anchor / name, directory / name)
            path = directory / "model.safetensors"
            content = untouched | values
            if path.exists() or set(content) != original_keys or sum(v.numel() for v in content.values()) != plan["parameters"]:
                raise ValueError("Native export path, shape or tensor inventory differs")
            save_file(content, path, metadata={"format": "pt"})
            with safe_open(path, framework="pt", device="cpu") as written:
                if any(not torch.equal(written.get_tensor(k).view(torch.int16), v.view(torch.int16)) for k, v in content.items()):
                    raise ValueError("Physical BF16 output changed during save")
            write_json(REPORT / f"{role}.json", {"plan_sha256": sha(PLAN), "fit_sha256": sha(REPORT / "fit.json"),
                       "path": str(directory), "weights_sha256": sha(path), "parameters": plan["parameters"],
                       "tensor_count": len(content), "changed_tensor_names": sorted(values)})
            print("export", role, sha(REPORT / f"{role}.json"), flush=True)


def call(action, role, device):
    plan = checked()
    if action == "report":
        WORK.mkdir(parents=True, exist_ok=True)
        for ref, path in plan["reference_paths"].items():
            row = read(path)
            write_json(WORK / f"blind_{ref}.json", row | {"protocol_sha256": sha(PLAN), "source_sha256": sha(Path(path))})
    with patch.multiple(evaluation, LOCK=PLAN, WORK=WORK, REPORT=REPORT, ART=CACHE, freeze=lambda: plan):
        if action == "blind":
            evaluation.run("blind", role, device)
        else:
            evaluation.report()
            data = read(REPORT / "scores.json")
            scores = data["metrics"]["strict_eos"]["counts"]["code"]
            data["inherited_pair_gate"] = data["admitted"]
            data["admitted"] = data["admitted"] and scores["restore"] >= scores["code31"]
            write_json(REPORT / "scores.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "blind", "report"))
    parser.add_argument("--role", choices=evaluation.ROLES[3:])
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "construct":
        construct(args.device)
    elif args.action != "blind" or args.role:
        call(args.action, args.role, args.device)
    else:
        parser.error("blind requires --role")
