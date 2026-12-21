"""Compare reciprocal teacher readout transfer to single-source and raw-row controls."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from scripts import fit_olmo3_reciprocal_teacher_readout as fit
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts.ifeval_run import sha, verify, write_json


LOCK = panel.REPORT / "evaluation_protocol.json"


def freeze():
    if LOCK.exists():
        result = panel.prior.READ(LOCK)
        for p, digest in result["pins"].items():
            verify(Path(p), digest)
        return result
    receipt = panel.REPORT / f"{panel.JOINT}.json"
    spec = panel.prior.READ(receipt)
    verify(fit.LOCK, spec["protocol_sha256"])
    verify(fit.FIT, spec["fit_sha256"])
    verify(fit.CONTROLS, spec["controls_sha256"])
    source = (receipt, fit.CONTROLS, fit.FIT, fit.LOCK, panel.LOCK, Path(__file__))
    result = {"pins": {str(p): sha(p) for p in source}, "same_device_adapt": 0, "same_device_check": 2,
              "draws": 20000, "seed": 603183,
              "scope": "ADAPT compares the already-fitted physical joint model and fixed row controls. "
                       "CHECK replays all fixed complete source teachers, parent and joint on one H100 "
                       "after publication of the physical model and row control receipts."}
    write_json(LOCK, result)
    return result


@torch.inference_mode()
def controls(plan, device):
    rows = load_file(fit.CONTROLS)
    ids = rows.pop("ids").to(device)
    model, tokenizer = panel.open_role(plan, panel.BASE, device)
    out = {}
    for key, weights in rows.items():
        model.lm_head.weight.index_copy_(0, ids, weights.to(device))
        out[key] = panel.generate(model, tokenizer, plan["cases"]["adapt"], plan)
        print(key, "passing", sum(q["strict"] for q in out[key]), flush=True)
    raw = panel.WORK / "controls_adapt.json"
    write_json(raw, {"evaluation_protocol_sha256": sha(LOCK), "gpu": device.index, "rows": out})
    write_json(panel.REPORT / raw.name, {"evaluation_protocol_sha256": sha(LOCK), "raw_sha256": sha(raw),
                                        "counts": {k: sum(r["strict"] for r in v) for k, v in out.items()}})


@torch.inference_mode()
def native_witnesses(plan, device):
    verified = panel.prior.READ(fit.RECERTIFIED)["outcomes"]
    model, tokenizer = panel.open_role(plan, panel.JOINT, device)
    out = {}
    for q in plan["cases"]["adapt"]:
        identifier = q["id"]
        if identifier not in verified:
            continue
        before = verified[identifier]["native_single"]
        certified = verified[identifier]["winning"]["generated"]
        after = panel.oracle.generate(model, tokenizer, q, plan)[0]
        out[identifier] = {"base": before, "release": certified, "joint": after}
    raw = panel.WORK / "joint_native_witnesses.json"
    write_json(raw, out)
    summary = {k: {"strict": [v[r]["strict"] for r in ("base", "release", "joint")],
                   "joint_matches_release": v["joint"]["tokens"] == v["release"]["tokens"],
                   "finish": [v[r]["finish"] for r in ("base", "release", "joint")]}
               for k, v in out.items()}
    write_json(panel.REPORT / raw.name, {"evaluation_protocol_sha256": sha(LOCK), "raw_sha256": sha(raw),
                                        "gpu": device.index, "summary": summary})
    print("native B1", summary, flush=True)


def compare(plan, config):
    rng = np.random.default_rng(config["seed"])
    summary = {}
    for split, gpu in (("adapt", config["same_device_adapt"]), ("check", config["same_device_check"])):
        entries = {}
        for role in (panel.BASE, panel.JOINT, *panel.DONORS):
            suffix = "_paired" if split == "check" else ""
            path = panel.output_path(role, split, suffix)
            receipt = panel.prior.READ(panel.REPORT / path.name)
            verify(path, receipt["raw_sha256"])
            raw = panel.prior.READ(path)
            verify(panel.LOCK, raw["protocol_sha256"])
            if (split == "check" or role not in panel.DONORS) and receipt["gpu"] != gpu:
                raise ValueError(f"A required same-device arm crossed devices: {role}/{split}")
            entries[role] = raw["rows"]
        if split == "adapt":
            path = panel.WORK / "controls_adapt.json"
            verify(path, panel.prior.READ(panel.REPORT / path.name)["raw_sha256"])
            recorded = panel.prior.READ(path)
            verify(LOCK, recorded["evaluation_protocol_sha256"])
            if recorded["gpu"] != gpu:
                raise ValueError("Row comparison must use the same GPU")
            entries.update(recorded["rows"])
        cases = plan["cases"][split]
        ids = [q["id"] for q in cases]
        for rows in entries.values():
            if [r["id"] for r in rows] != ids:
                raise ValueError("Changed comparison membership")
        counts = {r: {"strict": sum(i["strict"] for i in rows), "eos": sum(i["finish"] == "eos" for i in rows)}
                  for r, rows in entries.items()}
        target = np.array([r["strict"] for r in entries[panel.JOINT]], dtype=int)
        pairs = {}
        draws = rng.integers(len(ids), size=(config["draws"], len(ids)))
        for role, rows in entries.items():
            if role == panel.JOINT:
                continue
            delta = target - np.array([r["strict"] for r in rows], dtype=int)
            pairs[role] = {"delta_pp": float(delta.mean()*100),
                           "interval_pp": (np.quantile(delta[draws].mean(1), [.025, .975])*100).tolist(),
                           "wins": [i for i, d in zip(ids, delta, strict=True) if d > 0],
                           "losses": [i for i, d in zip(ids, delta, strict=True) if d < 0],
                           "identical_trajectory": sum((a["tokens"], a["terminal"]) == (b["tokens"], b["terminal"])
                              for a, b in zip(rows, entries[panel.JOINT], strict=True))}
        matrix = {r: {d: [i["id"] for i, q in zip(rows, cases, strict=True) if q["domain"] == d and i["strict"]]
                      for d in ("arithmetic", "records")} for r, rows in entries.items()}
        summary[split] = {"counts": counts, "joint_minus": pairs, "strict_passes_by_domain": matrix}
    write_json(panel.REPORT / "paired_execution.json", {"evaluation_protocol_sha256": sha(LOCK), "results": summary})
    print({k: v["counts"] for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("adapt", "check", "compare"))
    args = cli.parse_args()
    plan, config = panel.freeze(), freeze()
    if args.command == "compare":
        compare(plan, config)
    else:
        gpu = config[f"same_device_{args.command}"]
        with (panel.prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.command == "adapt":
                panel.evaluate(plan, panel.JOINT, "adapt", gpu)
                controls(plan, device)
                native_witnesses(plan, device)
            else:
                for role in (*panel.ROLES, panel.JOINT):
                    panel.evaluate(plan, role, "check", gpu, "_paired")
