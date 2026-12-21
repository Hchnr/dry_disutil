"""Run the complete teacher output matrix on the locked student states of seven true targets."""

import csv
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from eval_qwen15b_row_trust_role_attribution import inputs as historical_languages
from report_query_frontier import save as csv_save
from safetensors import safe_open
from score_qwen15b_joint_tail_posterior import ARM, REPORT, WORK, model_for
from score_qwen15b_vocab_subspace import read
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save


@torch.inference_mode()
def main():
    out = REPORT / "natural_confirmation"
    with (out / "actual_rare_targets.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["cohort"] == "new_ru"]
    candidate = read(REPORT / "construction.json")
    protocol = read(out / "protocol.json")
    diagnosis = read(out / "diagnosis_receipt.json")
    if diagnosis["target_detail_sha256"] != sha256(out / "actual_rare_targets.csv") or len(rows) != 7:
        raise ValueError("Historical target scope changed")
    tokenizer = Tokenizer.from_file(str(Path(candidate["path"]) / "tokenizer.json"))
    text = dict(historical_languages(tokenizer)["new_ru"])
    model = model_for(SimpleNamespace(work=WORK, device="cuda:7"), ARM)
    weights = Path(protocol["teacher"]) / "model.safetensors"
    if sha256(weights) != protocol["teacher_files"]["model.safetensors"]:
        raise ValueError("Complete teacher weight matrix differs")
    with safe_open(weights, framework="pt") as file:
        exact = file.get_tensor("model.embed_tokens.weight").to("cuda:7")
    values = {}
    for key in {row["id"] for row in rows}:
        ids = text[key]
        inputs = torch.tensor(ids, device="cuda:7")[None]
        states = model.model(input_ids=inputs, use_cache=False).last_hidden_state[0]
        logits = linear(states, exact).float()
        values[key] = logits
    for row in rows:
        pos, label = int(row["position"]), int(row["true_target_id"])
        if text[row["id"]][pos + 1] != label:
            raise ValueError("Historical real target IDs were mismatched")
        logits = values[row["id"]][pos]
        row["same_student_input_and_ffn_exact_teacher_output_nll"] = float(logits.logsumexp(-1) - logits[label])
    csv_save(out / "actual_russian_exact_head_counterfactual.csv", rows)
    key = "same_student_input_and_ffn_exact_teacher_output_nll"
    p = math.exp(-sum(row[key] for row in rows) / len(rows))
    save(out / "actual_russian_exact_head_receipt.json", {"scope": "already evaluated true targets for causal diagnosis only",
         "sample": len(rows), "exact_output_with_student_hidden_geom_probability": p,
         "input_checkpoint_sha256": sha256(REPORT / "construction.json"),
         "source_rare_targets_sha256": sha256(out / "actual_rare_targets.csv"),
         "counterfactual_raw_sha256": sha256(out / "actual_russian_exact_head_counterfactual.csv")})
    print(p, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    main()
