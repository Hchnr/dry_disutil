"""Audit fixed BF16 genuine IF first-action margins and the protected row budget."""

import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import olmo31_if_native_entry_fit as test


def digest(path):
    return test.io.sha(path)


@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision("highest")
    plan = test.freeze()
    trial = test.trial
    construction = test.trial.read(test.WORK / "search.json")
    selected = construction["winner"]
    fixed = test.trial.read(test.REPORT / "fit.json")
    if not selected:
        raise ValueError("No released static artifact")
    direct = trial.read(test.io.DIRECT_CONFIG)
    scorer = test.io.prepare_scorer(direct["scorer"], direct["dataset"])
    source = plan["model"]
    tok = Tokenizer.from_file(str(Path(source["path"]) / "tokenizer.json"))
    train = [r for r in plan["train_math"] if r["id"] in selected]
    query = train + plan["holdout"]["math"] + plan["holdout"]["short"]
    ids = [r["input_ids"] for r in query]
    active = fixed["edited_token_rows"]
    report = {}
    bound = {}
    receipts = {}

    for arm in ("if_teacher", "candidate", "shuffled"):
        if arm == "if_teacher":
            spec = source
        else:
            physical = test.REPORT / f"{arm}.json"
            spec = trial.read(physical)["model"]
            receipts[arm] = digest(physical)
        model = trial.prior.load_model(Path(spec["path"]), trial.prior.GPU)
        x, logits = test.representation(model, ids)
        saved = trial.read(test.WORK / f"{arm}.json")["rows"]
        actual = {row["id"]: row for domain in ("math", "short") for row in saved[domain]}
        rows = {}
        for idx, q in enumerate(query):
            key = q["id"]
            values, ranked = logits[idx].topk(4)
            if key in actual and ranked[0].item() != actual[key]["tokens"][0]:
                raise ValueError("Exact native first-action recheck differs from the scored trace")
            target = selected[key]["forced_tokens"][0] if key in selected else None
            record = {
                "top": [
                    {"id": token, "str": tok.decode([token], skip_special_tokens=False), "logit": value}
                    for token, value in zip(ranked.tolist(), values.tolist(), strict=True)
                ],
                "edit_logits": {str(k): float(logits[idx, k]) for k in active},
                "recorded_actual_match": key in actual,
            }
            if target is not None:
                competitors = logits[idx].clone()
                competitors[target] = -torch.inf
                record["fit_first_action_margin"] = float(logits[idx, target] - competitors.max())
            rows[key] = record
        if arm == "if_teacher":
            guards = trial.native(model, tok, plan, plan["train_guard"], "guard", scorer)
            g, _ = test.representation(model, test.reserve_guard(plan, construction, guards))
            _, s, vh = torch.linalg.svd(g.double(), full_matrices=False)
            basis = vh[s > s[0] * 1e-6].T.contiguous()
            xp = x.double() - (x.double() @ basis) @ basis.T
            for i, row in enumerate(train):
                k = row["id"]
                t = selected[k]["forced_tokens"][0]
                maximum = float(model.lm_head.weight[t].float().norm() * 0.125 * xp[i].norm())
                gap = -rows[k]["fit_first_action_margin"]
                bound[k] = {
                    "protected_row_max_real_arithmetic_logit_uplift": maximum,
                    "original_gap_to_top": gap,
                    "max_uplift_to_original_top_gap": maximum / gap,
                }
        report[arm] = rows
        print(
            arm,
            "actual fit margins",
            [round(rows[r["id"]]["fit_first_action_margin"], 3) for r in train],
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    test.io.write_json(
        test.REPORT / "entry_audit.json",
        {
            "script_sha256": digest(Path(__file__)),
            "protocol_sha256": digest(test.LOCK),
            "artifact_receipts": receipts,
            "row_budget_bound": bound,
            "arms": report,
        },
    )


if __name__ == "__main__":
    run()
