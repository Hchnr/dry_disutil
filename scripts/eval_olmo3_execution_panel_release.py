"""Evaluate a fixed joint release edit on both code splits and the old repair guards."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch

from scripts import olmo3_execution_panel as panel
from scripts import olmo3_execution_panel_fit as fit
from scripts.ifeval_run import sha, verify, write_json


SPLITS = ("adapt", "check", "old_repaired")
ROLES = (panel.BASE, panel.RELEASE)
DEVICES = {"adapt": 0, "check": 3, "old_repaired": 1}
EVAL_LOCK = panel.REPORT / "evaluation_devices.json"


def check_candidate():
    spec = panel.READ(panel.REPORT / f"{panel.RELEASE}.json")
    verify(fit.LOCK, spec["protocol_sha256"])
    verify(fit.FIT, spec["native_oracle_fit_sha256"])
    verify(panel.REPORT/"native_oracles.json", spec["oracle_receipt_sha256"])
    if spec["changed_tensors"] != [panel.READOUT]:
        raise ValueError("A release edit can only change existing readout weights")
    expected = panel.freeze()["baseline"]["parameters"]
    if spec["parameters"] != expected:
        raise ValueError("Physical dimensions changed")
    return spec


def freeze_devices():
    if EVAL_LOCK.exists():
        settings = panel.READ(EVAL_LOCK)
        for p, digest in settings["pins"].items():
            verify(Path(p), digest)
        return settings
    check_candidate()
    sources = (Path(__file__), panel.LOCK, fit.LOCK, fit.FIT, panel.REPORT/f"{panel.RELEASE}.json")
    settings = {"pins": {str(p):sha(p) for p in sources}, "devices": DEVICES,
                "scope": "Each split independently compares both already-frozen physical weights on one H100. "
                         "Separate devices for separate splits only schedule evaluation in parallel."}
    write_json(EVAL_LOCK,settings)
    return settings


@torch.inference_mode()
def verify_unforced_witnesses(plan, device):
    config = fit.freeze()
    chosen = set(config["witnesses"])
    cases = [q for q in plan["cases"]["adapt"] if q["id"] in chosen]
    outcomes = {}
    for role in ROLES:
        spec = panel.model_spec(plan, role)
        model = panel.oracle.parent.open_model(spec, device)
        tokenizer = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        outcomes[role] = {q["id"]: panel.oracle.generate(model,tokenizer,q,plan)[0] for q in cases}
        del model
    private = panel.WORK/"native_unforced_witnesses.json"
    write_json(private,{"protocol_sha256":sha(panel.LOCK),"fit_protocol_sha256":sha(fit.LOCK),"rows":outcomes})
    summary = {role:{k:{j:r[j] for j in ("strict","finish","score")} for k,r in rows.items()}
               for role,rows in outcomes.items()}
    write_json(panel.REPORT/"native_unforced_witnesses.json",{"protocol_sha256":sha(panel.LOCK),
               "fit_protocol_sha256":sha(fit.LOCK),"raw_sha256":sha(private),"gpu":device.index,"summary":summary})
    print("unforced witness programs",summary,flush=True)


def compare(plan):
    rng = np.random.default_rng(140549)
    witnesses = set(fit.freeze()["witnesses"])
    results = {}
    for split in SPLITS:
        trials, receipts = {}, {}
        for role in ROLES:
            witness = panel.READ(panel.REPORT / f"{role}_{split}.json")
            verify(panel.LOCK, witness["protocol_sha256"])
            raw = panel.output_path(role, split)
            verify(raw, witness["raw_sha256"])
            output = panel.READ(raw)
            verify(panel.LOCK, output["protocol_sha256"])
            trials[role] = {r["id"]: r for r in output["rows"]}
            receipts[role] = witness
        if {r["gpu"] for r in receipts.values()} != {DEVICES[split]}:
            raise ValueError("Matched execution comparison crossed devices")
        x, y = (trials[r] for r in ROLES)
        if x.keys() != y.keys():
            raise ValueError("Case membership changed between physically evaluated arms")
        cohorts = {"all": list(x)}
        if split == "adapt":
            cohorts |= {"fitted_witnesses": [i for i in x if i in witnesses],
                        "other_adaptation": [i for i in x if i not in witnesses]}
        group = {}
        for label, ids in cohorts.items():
            if not ids:
                continue
            checks = {k: [sum(bool(role[i][k]) for i in ids) for role in (x, y)] for k in ("strict", "correct")}
            checks["eos"] = [sum(role[i]["finish"] == "eos" for i in ids) for role in (x, y)]
            delta = np.array([int(y[i]["strict"])-int(x[i]["strict"]) for i in ids])
            draws = rng.integers(len(ids), size=(20000,len(ids)))
            group[label] = {"n": len(ids), "base_then_release": checks,
                            "same_real_token_trajectories": sum((x[i]["tokens"], x[i]["finish"]) ==
                                                                 (y[i]["tokens"], y[i]["finish"]) for i in ids),
                            "delta_pp": float(delta.mean()*100),
                            "item_paired_95_pp": (np.quantile(delta[draws].mean(1), [.025,.975])*100).tolist(),
                            "wins": [i for i,d in zip(ids,delta,strict=True) if d > 0],
                            "losses": [i for i,d in zip(ids,delta,strict=True) if d < 0]}
        results[split] = {"paired": group, "receipts": receipts}
    write_json(panel.REPORT/"paired_execution.json", {"protocol_sha256": sha(panel.LOCK), "results": results})
    print({s: d["paired"]["all"] for s,d in results.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("evaluate", "compare", "freeze"))
    cli.add_argument("--split", choices=SPLITS, default="adapt")
    opt = cli.parse_args()
    plan = panel.freeze()
    settings = freeze_devices()
    if opt.operation == "compare":
        compare(plan)
    elif opt.operation == "evaluate":
        gpu = settings["devices"][opt.split]
        with (panel.CORE.panel.WORK.parent/f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            device = torch.device(f"cuda:{gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if opt.split == "adapt":
                verify_unforced_witnesses(plan, device)
            for role in ROLES:
                panel.baseline_or_evaluate(plan,role,opt.split,device)
