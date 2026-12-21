"""Apply a reversed BF16 weight control and measure its gain-indexed distribution."""

import argparse
from pathlib import Path

from safetensors import safe_open
import torch

from scripts import fit_olmo31_sorting_ffn_margins as fit
from scripts.ifeval_run import sha, verify, write_json


study, suite, guard = fit.study, fit.suite, fit.guard
REPORT = fit.REPORT / "reversed_control.json"


def weights():
    proof = study.leases.pinned(fit.PROOF)
    first, second = study.freeze()["models"]["fixed_masked"], proof["model"]
    baseline, changed = (Path(spec["path"]) / "model.safetensors" for spec in (first, second))
    verify(baseline, first["weights_sha256"])
    verify(changed, second["weights_sha256"])
    tensor = proof["physical_delta"]["matrix"]
    prefix = tensor.removesuffix("mlp.down_proj.weight")
    with safe_open(baseline, framework="pt", device="cpu") as a, safe_open(changed, framework="pt", device="cpu") as b:
        w0, w1 = a.get_tensor(tensor), b.get_tensor(tensor)
        g = a.get_tensor(prefix + "post_feedforward_layernorm.weight").float()
        if not torch.equal(a.get_tensor("lm_head.weight").view(torch.int16),
                           b.get_tensor("lm_head.weight").view(torch.int16)):
            raise ValueError("The head was required to remain bit-identical")
    movement = w1.float() - w0.float()
    foil = (w0.float() - movement).to(torch.bfloat16)
    power = movement.square().sum(1)
    order = g.abs().argsort()
    stats = {"original_norm": float(w0.float().norm()), "fitted_norm": float(movement.norm()),
             "reversed_norm": float((foil.float() - w0.float()).norm()),
             "bottom40_gain_weight_update_energy_ratio": float(power[order[:40]].sum() / power.sum()),
             "gain_median_abs": float(g.abs().median()), "gain_min_abs": float(g.abs().min()),
             "gain_top8_update_ratio": float(power[order[-8:]].sum() / power.sum())}
    return tensor, foil, stats


@torch.inference_mode()
def run(gpu):
    if REPORT.exists():
        return study.leases.pinned(REPORT)
    plan, archive = study.freeze(), suite.freeze()
    tensor, foil, stats = weights()
    cases = study.READ(Path(archive["source"]))
    traces = {}
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, tok = study.open_role(plan, "fixed_masked", device)
        dict(model.named_parameters())[tensor].copy_(foil.to(device))
        for batch in archive["batch"]:
            rows, _, _ = guard.generate(model, tok, cases, archive | {"batch": batch}, plan["stops"])
            traces[str(batch)] = rows
            print("opposite actual BF16 edit", batch, sum(q["strict"] for q in rows), "/", len(rows), flush=True)
    refs = (Path(__file__), fit.PROOF, suite.LOCK, fit.LOCK)
    report = {"pins": {str(p): sha(p) for p in refs}, "matched_and_distribution": stats, "source": traces, "gpu": gpu}
    write_json(REPORT, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=7)
    run(p.parse_args().gpu)
