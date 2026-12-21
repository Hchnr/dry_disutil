"""Reuse the exact visible-BPE general-choice gate for the mask-only checkpoint."""

import argparse
from pathlib import Path

import audit_olmo_bpe_context_envelope as choice_runner
from olmo_bpe_head_transport import read_json
from olmo_bpe_weight_trim import source_plan

from drydistill.eval_data import sha256

ROOT = Path("reports/query_compact/olmo3_bpe_vocab_body_channel_swaps/wiki40b_mask_only")


def admitted():
    plan_path = ROOT / "plan.json"
    selection_path = ROOT / "selection.json"
    plan = source_plan(plan_path)
    selection = read_json(selection_path)
    candidate = plan["models"]["ascii"]
    if (selection["selected_model_sha256"] != candidate["files"]["model.safetensors"]
            or selection["development_max_95_upper_percent"] > 2):
        raise ValueError("The broad-task checkpoint does not match the independent registration")
    return candidate, {str(path): sha256(path) for path in (plan_path, selection_path, Path(__file__))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    choice_runner.ROOT = ROOT
    choice_runner.ALIAS = "vocab_body_mask_only"
    choice_runner.RESULTS = Path("results/ifeval_fusion/olmo_bpe_vocab_body_mask_choices")
    choice_runner.admitted = admitted
    choice_runner.choices(args.device)
