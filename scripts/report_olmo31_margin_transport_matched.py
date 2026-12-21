"""Summarize admitted margin checkpoints on the original matched registries."""

import numpy as np

from scripts import eval_olmo31_arithmetic_transfer_holdout as transfer
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_projected_axes_matched as matched
from scripts import eval_olmo31_transport_validation as code
from scripts import report_olmo31_shared_readout_math_pairs as arithmetic
from scripts.ifeval_run import sha, write_json

REPORT = matched.source.REPORT / "margin_transport"
BASE = "role_readout_fit_compact"
LARGER = "role_readout_fit_larger_compact"
PROJECTED = "program_projected_math_axes_compact"
MARGIN = "program_math_margin_transport_compact"
MARGIN_LARGER = "program_math_margin_transport_larger_compact"


def load(kind, bank, groups, roles):
    plan = bank.freeze()
    records, sources = {}, {}
    for role in roles:
        records[role] = {}
        for group in groups:
            records[role][group], pins = matched.load_group(
                kind, role, group, plan, bank.REPORT, bank.WORK, bank.LOCK, bank
            )
            sources.update(pins)
    return plan, records, sources


def earlier_result(bank):
    plan, records, sources = load("fourth", bank, native.GROUPS, (BASE, PROJECTED, MARGIN))
    comparisons = {}
    for role in (BASE, PROJECTED):
        summary = arithmetic.pair(plan, records[role], records[MARGIN], set())
        for wording in summary["wordings"].values():
            del wording["forks"]
        comparisons[role] = summary | {
            "passes_original_floor": summary["ci95_pp"][0] >= plan["noninferiority_lower_pp"]
        }
    previously_lost = [
        (group, ident)
        for group in native.GROUPS
        for ident, before in records[BASE][group].items()
        if before["strict"] and not records[PROJECTED][group][ident]["strict"]
    ]
    return {
        "protocol_sha256": sha(bank.LOCK),
        "comparisons": comparisons,
        "previously_lost": len(previously_lost),
        "recovered_previously_lost": sum(records[MARGIN][g][i]["strict"] for g, i in previously_lost),
        "packet_sha256": sources,
    }


def code_result():
    roles = (BASE, LARGER, MARGIN, MARGIN_LARGER)
    plan, records, pins = load("code24", code, code.GROUPS, roles)
    ids = sorted(records[BASE][code.GROUPS[0]])
    if len(ids) != 24 or any(set(rows) != set(ids) for arm in records.values() for rows in arm.values()):
        raise ValueError("Code24 roles must contain both wordings of the original 24 functions")
    scores = {
        role: np.array([[arm[g][i]["joint"] for i in ids] for g in code.GROUPS], dtype=np.int8)
        for role, arm in records.items()
    }
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    comparisons = {}
    for before, after in ((BASE, MARGIN), (LARGER, MARGIN_LARGER), (MARGIN, MARGIN_LARGER)):
        difference = scores[after] - scores[before]
        unit = 100 * difference.mean(0)
        comparisons[f"{after}_vs_{before}"] = {
            "strict": [int(scores[role].sum()) for role in (before, after)],
            "gains": int((difference > 0).sum()),
            "losses": int((difference < 0).sum()),
            "difference_pp": float(unit.mean()),
            "ci95_pp": np.quantile(unit[draws].mean(1), [0.025, 0.975]).tolist(),
            "same_tokens_and_stop": sum(
                (records[before][g][i]["tokens"], records[before][g][i]["finish"])
                == (records[after][g][i]["tokens"], records[after][g][i]["finish"])
                for g in code.GROUPS
                for i in ids
            ),
        }
    return {"protocol_sha256": sha(code.LOCK), "comparisons": comparisons, "packet_sha256": pins}


if __name__ == "__main__":
    result = {"earlier_arithmetic": {bank.REPORT.name: earlier_result(bank) for bank in (native, transfer)}}
    result["code24"] = code_result()
    write_json(REPORT / "matched_earlier_and_code24.json", result)
