"""Read only: locate where the frozen neutral-clock weight fold loses target motion."""
import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_if_neutral_clock_distill as trial


def entry(model, plan, tok):
    rows = plan["holdout"]["math"]
    with decoder_layer_rope():
        dec = Decoder(model, batch=trial.BATCH, context=1792)
        raw = dec.prefill([r["input_ids"] for r in rows], list(range(len(rows))))
        logits = raw[:len(rows)].float().cpu()
        witness = dict(
            (x["id"], x)
            for x in trial.read(trial.WORK / "if_teacher.json")["rows"]["math"]
        )
        if [r["tokens"][0] for r in map(lambda row: witness[row["id"]], rows)] != logits.argmax(1).tolist():
            raise ValueError("Prefill entry differs from frozen native generation")
        result = {}
        for row, vector in zip(rows, logits, strict=True):
            values, ids = vector.topk(4)
            result[row["id"]] = {
                "top": [
                    {"id": i, "string": tok.decode([i], skip_special_tokens=False), "logit": v}
                    for i, v in zip(ids.tolist(), values.tolist(), strict=True)
                ],
                "top_gap": float(values[0] - values[1]),
            }
        return result


@torch.no_grad()
def run():
    torch.set_float32_matmul_precision("highest")
    _, plan = trial.freeze()
    source = plan["model"]
    tok = Tokenizer.from_file(str(Path(source["path"]) / "tokenizer.json"))
    data = trial.read(trial.WORK / "construction.json")
    source_model = trial.prior.load_model(Path(source["path"]), trial.prior.GPU)
    pairs, guards, _ = trial.targets(source_model, plan, data["bare"], data["neutral"], data["guard"])
    results = {}
    receipts = {}
    for arm in ("if_teacher", "candidate", "shuffled"):
        if arm == "if_teacher":
            model = source_model
        else:
            receipt_path = trial.REPORT / f"{arm}.json"
            receipt = trial.read(receipt_path)
            trial.official.verify(trial.LOCK, receipt["protocol_sha256"])
            receipts[arm] = trial.official.sha(receipt_path)
            model = trial.prior.load_model(Path(receipt["model"]["path"]), trial.prior.GPU)
        scores = {}
        with olmo_layer_rope(model):
            for label, selected in (("candidate_target", pairs), ("original_IF_target", guards)):
                scores[label] = {}
                for key, seq, offset, length, target in selected:
                    logits = trial.logits(model, seq, offset, length)
                    by_pos = (F.kl_div(logits.log_softmax(-1), target, reduction="none")).sum(-1)
                    scores[label][key] = {
                        "mean_kl": float(by_pos.mean()),
                        "first_kl": float(by_pos[0]),
                        "first_ids": [int(logits[0].argmax()), int(target[0].argmax())],
                    }
        results[arm] = {"folded": scores, "bare_first_free": entry(model, plan, tok)}
        if arm == "if_teacher":
            del source_model
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(arm, "entry gap", [round(q["top_gap"], 3) for q in results[arm]["bare_first_free"].values()], flush=True)
    trial.official.write_json(trial.REPORT / "entry_audit.json", {
        "protocol_sha256": trial.official.sha(trial.LOCK),
        "script_sha256": trial.official.sha(Path(__file__)),
        "artifact_receipts": receipts,
        "results": results,
    })


if __name__ == "__main__":
    run()
