"""Measure loss of a protected subspace at BF16 writeback, with fixed error feedback."""

import argparse
from pathlib import Path

import torch

from scripts import audit_olmo31_history_projected_down as projected
from scripts.ifeval_run import sha, verify, write_json

REPORT = projected.REPORT / "bf16_rounding"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "result.json"
LAYERS = (24, 31)
PASSES = 2
read = projected.read


def freeze():
    p, _ = projected.freeze()
    if LOCK.exists():
        locked = read(LOCK)
        for pth, digest in locked["sources"].items():
            verify(Path(pth), digest)
        return p, locked
    paths = (Path(__file__), Path(projected.__file__), projected.LOCK, projected.OUT)
    proof = {
        "sources": {str(path): sha(path) for path in paths}, "layers_one_based": [i + 1 for i in LAYERS],
        "feedback_passes": PASSES,
        "design": "Select the lexically first fork ID for each teacher, independently of all outcomes. "
                  "Fit the earlier-state subspace using the other cases of the same teacher. At two fixed "
                  "layers measure both the intended floating update and actual BF16 write. Use exactly two "
                  "rounding-error feedback passes in the protected row space with unit gain, reporting each "
                  "iteration, and never choose using the left-out history or current key.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, proof)
    return p, proof


def quantized_effect(weight, base, old_candidate, fitting, held, key, raw, scales):
    delta = weight.float() - base
    train_norm, held_norm, raw_current = scales
    current = delta @ key
    return {
        "earlier_fit_relative_sq": float((fitting @ delta.T).square().sum() / train_norm),
        "held_earlier_relative_sq": float((held @ delta.T).square().sum() / held_norm),
        "current_relative_donor_projection": float((current @ raw_current) / raw_current.square().sum()),
        "realized_weight_square_dose": float(delta.square().sum()),
        "coords_different_from_initial_bf16": int(torch.count_nonzero(weight != old_candidate)),
        "relative_raw_dose": float(delta.square().sum() / raw.square().sum()),
    }


@torch.inference_mode()
def run(device):
    p, _ = freeze()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    torch.set_float32_matmul_precision("highest")
    _, source_plan = projected.bands.freeze()
    protocol = read(projected.history.LOCK)
    cohort = projected.history.cases(p, protocol)
    model = projected.bands.forks.trial.model_for(p, "fusion", device)
    existing = tuple(layer.mlp.down_proj.weight for layer in model.model.layers)
    rows = []
    for role in projected.bands.DONORS:
        donor = projected.bands.donor_weights(source_plan["donor_models"][role], device, existing)
        selections = [(row[0]["id"], row) for row in cohort if row[0]["family"] == role]
        earlier, current = projected.keys(model, p, selections, LAYERS)
        target = min(earlier)
        for i in LAYERS:
            fitting = torch.cat([keys[i] for uid, keys in earlier.items() if uid != target]).float()
            checked = earlier[target][i].float()
            key = current[target][i].float()
            frame = projected.orthonormal_rows(fitting)
            base = existing[i].float()
            raw = donor[i].float() - base
            intended = base + raw - (raw @ frame.T) @ frame
            initial = intended.bfloat16()
            scales = ((fitting @ raw.T).square().sum(), (checked @ raw.T).square().sum(), raw @ key)
            continuous = quantized_effect(intended, base, intended, fitting, checked, key, raw, scales)
            actual = []
            for iteration in range(PASSES + 1):
                written = intended.bfloat16()
                entry = quantized_effect(written, base, initial, fitting, checked, key, raw, scales)
                actual.append({"feedback_pass": iteration, **entry})
                if iteration < PASSES:
                    intended.sub_(((written.float() - base) @ frame.T) @ frame)
            rows.append({"family": role, "id": target, "layer": i + 1, "rank": len(frame),
                         "float32_before_write": continuous, "bf16_writes": actual})
            print(role, target, i + 1, continuous["earlier_fit_relative_sq"],
                  [x["earlier_fit_relative_sq"] for x in actual], flush=True)
        del donor
    proof = {"protocol_sha256": sha(LOCK), "rows": rows}
    write_json(OUT, proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="action", required=True)
    stages.add_parser("freeze")
    stages.add_parser("run").add_argument("device")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.device)
