"""Measure exact softmax changes and a domain-independent logit bound for frozen readouts."""

from pathlib import Path
from time import monotonic

import torch

from drydistill import independent
from scripts import eval_pythia_fisher_readout as fit
from scripts import recover_pythia_fisher_convergence as recovery
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json


def stats(x):
    return {"mean": float(x.mean()), "p50_p95_p99_p100": torch.quantile(
        x.double().flatten(), torch.tensor([.50, .95, .99, 1.0], dtype=torch.float64)).tolist()}


def shift_bound(update, norm):
    gamma = norm.weight.double()
    beta = norm.bias.double()
    weights = update.double() * gamma
    return (update.double() @ beta).abs() + (weights - weights.mean(-1, keepdim=True)).norm(dim=-1) * gamma.numel() ** 0.5


@torch.inference_mode()
def run():
    start = monotonic()
    report = recovery.REPORT
    lock = recovery.LOCK
    p = read_json(lock)
    for path, formula in p["sources"].items():
        verify(Path(path), formula)
    calibration = read_json(report / "construction.json")
    verify(lock, calibration["protocol_sha256"])
    indices = torch.tensor(calibration["updated_token_ids"])
    first = p["teachers"][0]
    teacher = Path("data/models") / first
    verify(teacher / "pytorch_model.bin", independent.FINAL_SHA256[first])
    anchor = independent.load_model(teacher)
    original = anchor.embed_out.weight[indices]
    final_norm = anchor.gpt_neox.final_layer_norm
    candidates, result = {}, {}
    for role, fingerprint in calibration["models"].items():
        folder = fit.WORK / "converged" / role
        verify(folder / "model.safetensors", fingerprint)
        model = independent.load_model(folder)
        update = model.embed_out.weight[indices] - original
        bound = shift_bound(update, final_norm)
        candidates[role] = (update, bound)
        result[role] = {"row_logit_bound": stats(bound), "row_update_norm": stats(update.norm(dim=1)),
                        "max_change_token_id": int(indices[bound.argmax()])}

    for name in ("fit", "tests"):
        for domain, selected in p[name].items():
            docs = selected if name == "fit" else selected[:8]
            hidden, original_logp = fit.fit_states(anchor, docs)
            fixed = original_logp[:, indices]
            q = fixed.exp()
            complement = torch.log1p(-q.sum(1).clamp(max=1 - 1e-7))
            for role, (update, bound) in candidates.items():
                change = hidden @ update.T
                if torch.any(change.abs() > bound + 1e-3):
                    raise ValueError(f"The normalization-derived bound failed in {role}/{name}/{domain}")
                exact = torch.logaddexp((fixed + change).logsumexp(1), complement) - (q * change).sum(1)
                mean = (q * change).sum(1)
                quadratic = ((q * change.square()).sum(1) - mean.square()) / 2
                result[role][f"{name}_{domain}"] = {"exact_anchor_to_student_kl": stats(exact),
                                                     "quadratic_proxy": stats(quadratic),
                                                     "maximum_absolute_logit_change": stats(change.abs().max(1).values),
                                                     "positions": len(hidden)}
    write_json(report / "step_geometry.json", {"protocol_sha256": sha(lock),
                                              "construction_sha256": sha(report / "construction.json"),
                                              "source_sha256": sha(Path(__file__)), "results": result,
                                              "seconds": monotonic() - start})
    for role, item in result.items():
        print(role, item["row_logit_bound"], {name: round(value["exact_anchor_to_student_kl"]["mean"], 4)
                                             for name, value in item.items() if name.startswith(("fit_", "tests_"))}, flush=True)


if __name__ == "__main__":
    run()
