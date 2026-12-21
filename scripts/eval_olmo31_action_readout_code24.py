"""Replay Code24 for the admitted output-only causal repair."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_projected_axes_matched as grouped
from scripts import eval_olmo31_tail5098_qk_three_arms as qk
from scripts import eval_olmo31_transport_validation as bank
from scripts import fit_olmo31_action_readout_repair as repair
from scripts.ifeval_run import sha, verify

REPORT, WORK = repair.REPORT / "code24", repair.WORK / "code24"
LOCK = REPORT / "protocol.json"
ROLE, BASE, DENSE = repair.ROLE, "repair_5098", "reference_1612"


def freeze():
    physical = repair.c.READ(repair.RECEIPT)
    verify(repair.LOCK, physical["protocol_sha256"])
    verify(repair.FIT, physical["construction_sha256"])
    if not repair.c.READ(repair.FIT)["admitted"] or not physical["body_bitwise_equal"]:
        raise ValueError("A cold test requires naturally admitted readout-only changes")
    original = bank.freeze()
    parent = qk.READ(qk.REPORT / f"{BASE}.json")
    verify(qk.LOCK, parent["protocol_sha256"])
    model = physical["models"][ROLE]
    if model["parameters"] != parent["model"]["parameters"] or model["metadata"] != parent["model"]["metadata"]:
        raise ValueError("The readout changed its native source budget or configuration")
    plan = original | {"models": original["models"] | {ROLE: model},
                       "same_body_action_sha256": sha(qk.REPORT / f"{BASE}.json"),
                       "physical_repair_sha256": sha(repair.RECEIPT),
                       "code24_replay_pins": {str(p): sha(p) for p in (Path(__file__), bank.LOCK)}}
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    qk.primary.factorial.write_once(LOCK, plan)
    return plan


def run(plan, group, gpu):
    with patch.multiple(bank, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        bank.run(plan, ROLE, group, gpu)


def report(plan):
    ids, panels, evidence = qk.collect(qk.freeze(), "code24", include_new=True)
    own = {}
    for g in bank.GROUPS:
        data, pins = grouped.load_group("code24", ROLE, g, plan, REPORT, WORK, LOCK, bank)
        if set(data) != set(ids):
            raise ValueError("Output-only repair changed the fixed Code24 case inventory")
        own[g] = data
        evidence.update(pins)
    arms = {ROLE: own, BASE: panels[BASE], DENSE: panels[DENSE]}
    a = {r: np.array([[v[g][i]["joint"] for i in ids] for g in bank.GROUPS], dtype=np.int8) for r,v in arms.items()}
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    pairs = {}
    for ref in (BASE, DENSE):
        delta = a[ROLE] - a[ref]
        unit = 100 * delta.mean(0)
        pairs[ref] = {"delta_pp": float(unit.mean()), "ci95_pp": np.quantile(unit[draws].mean(1), [.025,.975]).tolist(),
                      "gains": int((delta>0).sum()), "losses": int((delta<0).sum()),
                      "exact_tokens_and_stop": sum((own[g][i]["tokens"], own[g][i]["finish"]) ==
                                                   (arms[ref][g][i]["tokens"], arms[ref][g][i]["finish"])
                                                   for g in bank.GROUPS for i in ids)}
    counts = {r: int(v.sum()) for r, v in a.items()}
    qk.primary.factorial.write_once(REPORT / "comparison.json", {"protocol_sha256": sha(LOCK), "strict": counts,
                                                                  "paired": pairs, "packet_sha256": evidence})
    print(counts, pairs, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("run", "report"))
    cli.add_argument("--group", choices=bank.GROUPS)
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    frozen = freeze()
    if args.stage == "report":
        report(frozen)
    elif args.group is not None and args.gpu is not None:
        run(frozen, args.group, args.gpu)
    else:
        cli.error("Provide one original wording and GPU")
