"""Reuse the locked RACE/RAP calibration scores at the exact 6% OLMo Q/K budget."""

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file

from query_pair_reference import export_reference
from drydistill.eval_data import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--budget-reference", dest="frozen", type=Path, required=True)
    p.add_argument("--scored", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=("race", "rap"), required=True)
    p.add_argument("--device", default="cuda:1")
    args = p.parse_args()

    locked = json.loads(Path("reports/query_compact/race_rap_reference/manifest.json").read_text())
    score_path = args.scored / "pair_scores.safetensors"
    evidence = json.loads((args.scored / "calibration.json").read_text())
    if sha256(score_path) != locked["calibration_score_sha256"] or evidence != locked["calibration"]:
        raise ValueError("The saved scores or calibration protocol differ from the prior freeze")
    if sha256("scripts/query_pair_reference.py") != locked["construction_code_sha256"]:
        raise ValueError("The reference ranking or export code changed after the original freeze")

    comparisons = json.loads(Path("reports/query_compact/layered6_dev_freeze.json").read_text())
    reference = comparisons["candidates"]["qk6"]
    if sha256(args.frozen / "mapping.json") != reference["mapping_sha256"]:
        raise ValueError("The budget checkpoint is not the fixed layered Q/K 6% reference")
    old = json.loads((args.frozen / "config.json").read_text())
    layers = old["num_hidden_layers"]
    ranks = [item for role in ("compact_query", "compact_key") for item in old[role]]
    if old["intermediate_size"] != 11008 or "intermediate_sizes" in old or len(ranks) != 2 * layers:
        raise ValueError("The reference must retain all FFN dimensions")
    if any(item["rank"] != 9 or not item["diagonal"] for item in ranks):
        raise ValueError("The reference does not use the expected nine RMS rows")
    original = locked["parameters_teacher"]
    target = reference["parameters"]
    rows, residual = divmod(original - target, old["hidden_size"])
    if residual or target != 6860128256 or rows != 106905:
        raise ValueError("The reference does not match the exact 6% budget")

    spec = {"rms_rank": 9, "net_removed_qk_rows": rows, "seed": 20261218,
            "original_parameters": original, "parameters": target}
    scores = load_file(score_path)
    args.output.mkdir(parents=True, exist_ok=True)
    export_reference(args, args.method, scores[args.method], evidence, spec)


if __name__ == "__main__":
    main()
