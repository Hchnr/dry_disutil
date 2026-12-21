"""Seal read-only BF16 first-action scores on the completed blind IF panel."""

import gc
from pathlib import Path
from statistics import mean

import torch
from tokenizers import Tokenizer

from scripts import olmo31_if_entry_bf16_guard_repair as repair

io, trial, prior = repair.io, repair.trial, repair.prior


@torch.inference_mode()
def run():
    author, plan = repair.freeze()
    if trial.read(repair.REPORT / "results.json")["eligible"]:
        raise ValueError("This diagnostic is for the sealed nonadmission, without selecting a candidate")
    rows = author["holdout"]["math"]
    tok = Tokenizer.from_file(str(Path(author["model"]["path"]) / "tokenizer.json"))
    scores, pairs, signatures = {}, {}, {}
    for arm in ("if_teacher", "candidate", "shuffled"):
        if arm == "if_teacher":
            spec = author["model"]
        else:
            receipt = repair.REPORT / f"{arm}.json"
            spec = trial.read(receipt)["model"]
            signatures[arm] = io.sha(receipt)
        saved = trial.read(repair.WORK / f"{arm}.json")["rows"]["math"]
        actual = {r["id"]: r["tokens"][0] for r in saved}
        model = trial.prior.load_model(Path(spec["path"]), trial.prior.GPU)
        _, logits = prior.representation(model, [r["input_ids"] for r in rows])
        scores[arm] = {}
        for r, vector in zip(rows, logits, strict=True):
            top = int(vector.argmax())
            if top != actual[r["id"]]:
                raise ValueError("Native projected first score failed to reproduce actual decoding")
            answer, first, step = (float(vector[i]) for i in author["editable"])
            scores[arm][r["id"]] = {
                "actual_first": tok.decode([top], skip_special_tokens=False),
                "answer": answer,
                "first": first,
                "step": step,
                "best_repair_minus_answer": max(first, step) - answer,
            }
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for arm in ("candidate", "shuffled"):
        base, edited = scores["if_teacher"], scores[arm]
        diffs = [
            edited[r["id"]]["best_repair_minus_answer"] - base[r["id"]]["best_repair_minus_answer"]
            for r in rows
        ]
        pairs[arm] = {
            "paired_gap_improvement": diffs,
            "mean_improvement": mean(diffs),
            "min_final": min(x["best_repair_minus_answer"] for x in edited.values()),
            "max_final": max(x["best_repair_minus_answer"] for x in edited.values()),
        }
        print(arm, pairs[arm], flush=True)
    io.write_json(
        repair.REPORT / "entry_audit.json",
        {
            "protocol_sha256": io.sha(repair.LOCK),
            "script_sha256": io.sha(Path(__file__)),
            "result_sha256": io.sha(repair.REPORT / "results.json"),
            "artifact_receipts": signatures,
            "pairs": pairs,
            "scores": scores,
        },
    )


if __name__ == "__main__":
    run()
