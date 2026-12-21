"""Pair the fixed projected compact against earlier arithmetic reference outputs."""

import argparse

import numpy as np

from scripts import eval_olmo31_arithmetic_transfer_holdout as transfer
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_projected_axes_matched as earlier
from scripts import fit_olmo31_projected_math_axes as source
from scripts.ifeval_run import sha, verify, write_json

TARGET = earlier.ROLE
REGISTRIES = {"native": native, "transfer": transfer}
PEERS = (native.BASE, *earlier.REFERENCES)
READ = source.READ


def compare(kind):
    bank = REGISTRIES[kind]
    plan = bank.freeze()
    ref = source.REPORT / source.ROLE / "checkpoints.json"
    target = READ(ref)["models"][TARGET]
    registration = bank.REPORT / TARGET / "model.json"
    registered = READ(registration)
    verify(bank.LOCK, registered["protocol_sha256"])
    verify(ref, registered["external_sha256"])
    if registered["external_key"] != TARGET or registered["model"] != native.model_record(target):
        raise ValueError("Earlier evaluation did not score the exact projected artifact")
    inputs = READ(bank.ROWS)
    ids = [q["id"] for q in inputs[native.GROUPS[0]]]
    if len(ids) != 36 or not all([x["id"] for x in inputs[g]] == ids for g in native.GROUPS):
        raise ValueError("Earlier arithmetic views do not pair over the original 36 IDs")
    records, scores, receipts = {}, {}, {}
    for role in (TARGET, *PEERS):
        records[role] = {}
        for view in native.GROUPS:
            rows, checks = earlier.load_group(
                "fourth", role, view, plan, bank.REPORT, bank.WORK, bank.LOCK, bank
            )
            records[role][view] = rows
            receipts.update(checks)
        scores[role] = np.array(
            [[records[role][view][key]["strict"] for key in ids] for view in native.GROUPS], dtype=np.int8
        )
    indices = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    counts = {
        r: {
            "strict_total": int(values.sum()),
            "strict_both": int(values.all(0).sum()),
            "by_wording": {
                g: {
                    "strict": int(values[i].sum()),
                    "correct": sum(records[r][g][key]["correct"] for key in ids),
                    "eos": sum(records[r][g][key]["finish"] == "eos" for key in ids),
                }
                for i, g in enumerate(native.GROUPS)
            },
        }
        for r, values in scores.items()
    }
    paired = {}
    for peer in PEERS:
        diff = scores[TARGET] - scores[peer]
        unit = 100 * diff.mean(0)
        ci = np.quantile(unit[indices].mean(1), [0.025, 0.975]).tolist()
        paired[peer] = {
            "delta_pp": float(unit.mean()),
            "ci95_pp": ci,
            "passes_original_floor": ci[0] >= plan["noninferiority_lower_pp"],
            "gains": int((diff > 0).sum()),
            "losses": int((diff < 0).sum()),
            "same_tokens_and_stop": sum(
                (records[TARGET][g][key]["tokens"], records[TARGET][g][key]["finish"])
                == (records[peer][g][key]["tokens"], records[peer][g][key]["finish"])
                for g in native.GROUPS
                for key in ids
            ),
        }
    save = source.REPORT / f"matched_earlier_{kind}.json"
    write_json(
        save,
        {
            "source_protocol_sha256": sha(bank.LOCK),
            "model_registration_sha256": sha(registration),
            "model_receipt_sha256": sha(ref),
            "pinned_report_inputs": receipts,
            "n_tasks": len(ids),
            "counts": counts,
            "comparisons": paired,
        },
    )
    print(save, counts, paired, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", choices=tuple(REGISTRIES))
    args = parser.parse_args()
    compare(args.bank)
