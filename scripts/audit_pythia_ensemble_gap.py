"""Separate token-level teacher complementarity from one-model logit calibration."""

from pathlib import Path
import math

import torch

from drydistill import independent
from scripts import eval_pythia_context_readout as common
from scripts import eval_pythia_residual_transport as local
from scripts import probe_pythia_output_transfer as comparison
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = local.REPORT / "ensemble_gap"
GRID = (0.85, 0.95, 1.0, 1.05, 1.10, 1.15, 1.25, 1.40)


def log_modes(a, b, temperature=None):
    normalized_a, normalized_b = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    mixture = common.mixture(normalized_a, normalized_b)
    geometric = torch.log_softmax((normalized_a + normalized_b) / 2, -1)
    values = {"anchor": normalized_a, "donor": normalized_b, "arithmetic": mixture, "geometric": geometric}
    if temperature is not None:
        values["calibrated_anchor"] = torch.log_softmax(a / temperature, -1)
    return values


@torch.inference_mode()
def calibrate(models, inputs):
    losses = {x: 0.0 for x in GRID}
    for values in inputs.split(8):
        a, b = (m(values, use_cache=False).logits for m in models)
        target = common.mixture(torch.log_softmax(a, -1), torch.log_softmax(b, -1))
        probability = target.exp()
        for temp in GRID:
            calibrated = torch.log_softmax(a / temp, -1)
            losses[temp] += float((probability * (target - calibrated)).sum(dtype=torch.float64))
    return min(losses, key=losses.get), {str(k): l / inputs.numel() for k, l in losses.items()}


@torch.inference_mode()
def analyze(models, cases, temp):
    out, partitions = {}, {}
    for indices in range(0, len(cases), 2):
        rows = cases[indices:indices + 2]
        ids = torch.tensor([r["ids"] for r in rows])
        inputs, targets = ids[:, :-1], ids[:, 1:]
        a, b = (net(inputs, use_cache=False).logits for net in models)
        modes = log_modes(a, b, temp)
        nll = {key: -p.gather(-1, targets[:, :, None]).squeeze(-1).double() for key, p in modes.items()}
        for role, amounts in nll.items():
            out.setdefault(role, []).extend({"id": row["id"], "tokens": inputs.shape[1], "nll": float(y)}
                                            for row, y in zip(rows, amounts.sum(1), strict=True))
        gap = nll["anchor"] - nll["donor"]
        jensen = (nll["anchor"] + nll["donor"]) / 2 - nll["arithmetic"]
        correction = gap.abs()/2 + torch.log1p((-gap.abs()).exp()) - math.log(2.0)
        if not torch.allclose(jensen, correction, atol=3e-6, rtol=5e-6):
            raise ValueError("Arithmetic mixture did not obey the tokenwise complementarity identity")
        labels = {"donor_much_better": gap > math.log(4), "anchor_much_better": gap < -math.log(4),
                  "neither_fourfold_better": gap.abs() <= math.log(4)}
        for label, mask in labels.items():
            tally = partitions.setdefault(label, {"tokens": 0, "jensen": 0.0, "anchor_to_arithmetic_gain": 0.0})
            tally["tokens"] += int(mask.sum())
            tally["jensen"] += float(jensen[mask].sum())
            tally["anchor_to_arithmetic_gain"] += float((nll["anchor"] - nll["arithmetic"])[mask].sum())
    return out, partitions


def run():
    plan = local.freeze()
    frozen = local.REPORT / "synthetic_ids.json"
    seq = read_json(frozen)
    verify(local.LOCK, seq["protocol_sha256"])
    original = read_json(local.REPORT / "scores.json")
    verify(frozen, original["synthetic_corpus_sha256"])
    report = REPORT / "scores.json"
    if report.exists():
        verify(frozen, read_json(report)["synthetic_ids_sha256"])
        return
    REPORT.mkdir(parents=True, exist_ok=True)
    models = []
    for name in plan["teachers"]:
        root = Path("data/models") / name
        verify(root / "pytorch_model.bin", independent.FINAL_SHA256[name])
        models.append(independent.load_model(root))
    cov = torch.tensor(seq["ids"][:plan["fit_sequences"]])
    temp, fit = calibrate(models, cov)
    values, raw, contributions = {}, {}, {}
    for domain, cases in plan["tests"].items():
        raw[domain], contributions[domain] = analyze(models, cases, temp)
        reference = raw[domain]["anchor"]
        values[domain] = {role: comparison.paired(scores, reference) for role, scores in raw[domain].items()
                          if role != "anchor"}
    write_json(REPORT / "per_document.json", raw)
    write_json(report, {"source_sha256": sha(Path(__file__)), "base_protocol_sha256": sha(local.LOCK),
                        "synthetic_ids_sha256": sha(frozen), "temperature_candidates": list(GRID),
                        "synthetic_input_positions_per_teacher": cov.numel(), "fitting_forward_kl": fit,
                        "selected_temperature": temp, "ppl_relative_to_original_anchor": values,
                        "natural_true_token_jensen_partitions": contributions})
    print(temp, values, contributions, flush=True)


if __name__ == "__main__":
    run()
