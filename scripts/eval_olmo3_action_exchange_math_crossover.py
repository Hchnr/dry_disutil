"""Exchange the two frozen Q/K candidates' devices on the exposed math fixture."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from scripts import eval_olmo3_action_exchange_math_matched_device as matched
from scripts.ifeval_run import sha, verify, write_json


REPORT = matched.REPORT / "crossover"
WORK = matched.WORK / "crossover"
LOCK = REPORT / "protocol.json"
DEVICES = {"action_exchange": 2, "local_kl_exchange": 1}


def freeze():
    if LOCK.exists():
        plan = matched.read(LOCK)
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan

    initial = matched.freeze()
    prior_path = matched.REPORT / "paired.json"
    prior = matched.read(prior_path)
    if prior["protocol_sha256"] != sha(matched.LOCK) or prior["n"] != 16:
        raise ValueError("Expected the verified 16-case matched-device math study")
    settings = initial["settings"]
    pins = [Path(__file__), Path(matched.__file__), matched.LOCK, prior_path]
    names = [f"{role}_gpu{gpu}" for role, gpu in matched.DEVICES.items()] + ["baseline_gpu1", "baseline_gpu2"]
    archives = {name: prior["raw_receipts"][name] for name in names}
    for name, receipt in archives.items():
        path = Path(receipt["raw_path"])
        verify(path, receipt["raw_sha256"])
        rows = matched.verified_rows(path, receipt["protocol_sha256"], settings)
        if matched.counts(rows) != prior["counts"][name] or name != (
                f"{'baseline' if receipt['role'] == matched.BASELINE else receipt['role']}_gpu{receipt['gpu']}"):
            raise ValueError(f"Wrong archived receipt for {name}")
        pins.append(path)
    models = {}
    for role, device in DEVICES.items():
        path = matched.exchange.REPORT / f"{role}.json"
        original = archives[f"{role}_gpu{matched.DEVICES[role]}"]
        verify(path, original["checkpoint_receipt_sha256"])
        spec = matched.read(path)
        verify(matched.exchange.LOCK, spec["protocol_sha256"])
        if device == original["gpu"] or (spec["parameters"], spec["files"]["tokenizer.json"]) != (
                initial["baseline"]["parameters"], initial["baseline"]["files"]["tokenizer.json"]):
            raise ValueError(f"Wrong checkpoint or crossover device for {role}")
        models[role] = spec
        pins.append(path)

    plan = {
        "kind": "fixed-checkpoint two-device crossover on the same 16 exposed math items",
        "settings": settings,
        "devices": DEVICES,
        "models": models,
        "archives": archives,
        "inference": initial["inference"],
        "pins": {str(path): sha(path) for path in pins},
        "device_balancing": "For each item, take the mean of the two within-device paired strict differences. "
                            "Resample paired items with equal device weights.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def run(plan, role):
    gpu = plan["devices"][role]
    raw_path = WORK / f"{role}_gpu{gpu}_math.json"
    if not raw_path.exists():
        lease_path = matched.exchange.core.panel.WORK.parent / f"cuda{gpu}.lease"
        with lease_path.open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{gpu}")
            torch.cuda.set_device(gpu)
            torch.set_float32_matmul_precision("highest")
            properties = torch.cuda.get_device_properties(gpu)
            device_info = {"gpu": gpu, "name": properties.name, "uuid": str(properties.uuid)}
            if device_info["uuid"] != plan["archives"][f"baseline_gpu{gpu}"]["device"]["uuid"]:
                raise ValueError(f"GPU{gpu} hardware identity differs from the matched baseline")
            print(f"{role} crossover on GPU{gpu} ({properties.name})", flush=True)
            # The original math helper accepts a checkpoint spec in its baseline slot.
            rows = matched.generate(plan | {"baseline": plan["models"][role]}, device)
            write_json(raw_path, {"protocol_sha256": sha(LOCK), "role": role, "device": device_info, "rows": rows})
    raw = matched.read(raw_path)
    if raw["role"] != role or raw["device"]["gpu"] != gpu:
        raise ValueError("Crossover raw has wrong role or device")
    rows = matched.verified_rows(raw_path, sha(LOCK), plan["settings"])
    write_json(REPORT / f"{role}_gpu{gpu}_completion.json", {
        "protocol_sha256": sha(LOCK), "role": role, "gpu": gpu, "device_source": "crossover run under CUDA lease",
        "run": "crossover", "raw_path": str(raw_path), "raw_sha256": sha(raw_path),
        "counts": matched.counts(rows), "device": raw["device"],
        "checkpoint_receipt_sha256": plan["pins"][str(matched.exchange.REPORT / f"{role}.json")],
    })


def summarize(plan):
    receipts = {name: receipt | {"run": "original"} for name, receipt in plan["archives"].items()}
    for role, gpu in DEVICES.items():
        name = f"{role}_gpu{gpu}"
        receipt = matched.read(REPORT / f"{name}_completion.json")
        checkpoint = str(matched.exchange.REPORT / f"{role}.json")
        if (receipt["protocol_sha256"] != sha(LOCK) or receipt["role"] != role or receipt["gpu"] != gpu
                or receipt["checkpoint_receipt_sha256"] != plan["pins"][checkpoint]):
            raise ValueError(f"Wrong crossover receipt for {name}")
        receipts[name] = receipt

    runs = {}
    for name, receipt in receipts.items():
        path = Path(receipt["raw_path"])
        verify(path, receipt["raw_sha256"])
        runs[name] = matched.verified_rows(path, receipt["protocol_sha256"], plan["settings"])
    n = len(plan["settings"]["cases"])
    ids = [case["id"] for case in plan["settings"]["cases"]]
    inference = plan["inference"]
    draws = np.random.default_rng(inference["seed"]).integers(n, size=(inference["draws"], n))
    contrasts = [("action_exchange", "local_kl_exchange"), ("action_exchange", "baseline"),
                 ("local_kl_exchange", "baseline")]
    device_pairs = {}
    balanced = {}
    for first, second in contrasts:
        key = f"{first}_minus_{second}"
        differences = []
        for gpu in (1, 2):
            left, right = f"{first}_gpu{gpu}", f"{second}_gpu{gpu}"
            device_pairs[f"{key}_gpu{gpu}"] = {
                "left_run": receipts[left]["run"], "right_run": receipts[right]["run"],
                **matched.pair(runs[left], runs[right], draws),
            }
            differences.append([int(a["strict"]) - int(b["strict"]) for a, b in zip(runs[left], runs[right], strict=True)])
        item_diffs = np.mean(differences, axis=0)
        balanced[key] = {
            "delta_pp": float(100 * item_diffs.mean()),
            "paired_95ci_pp": (100 * np.quantile(item_diffs[draws].mean(1), [.025, .975])).tolist(),
            "positive_items": [case for case, value in zip(ids, item_diffs, strict=True) if value > 0],
            "negative_items": [case for case, value in zip(ids, item_diffs, strict=True) if value < 0],
        }
    aa = {f"{role}_gpu1_minus_gpu2": matched.pair(runs[f"{role}_gpu1"], runs[f"{role}_gpu2"], draws)
          for role in ("baseline", *DEVICES)}
    write_json(REPORT / "paired.json", {
        "protocol_sha256": sha(LOCK), "kind": plan["kind"], "n": n,
        "device_balancing": plan["device_balancing"], "counts": {name: matched.counts(rows) for name, rows in runs.items()},
        "within_device": device_pairs, "balanced_item_contrasts": balanced, "same_checkpoint_across_devices": aa,
        "raw_receipts": receipts,
    })
    print("chip-balanced math", balanced, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", *DEVICES, "summarize"))
    options = parser.parse_args()
    plan = freeze()
    if options.operation in DEVICES:
        run(plan, options.operation)
    elif options.operation == "summarize":
        summarize(plan)
    else:
        print("Frozen math crossover", sha(LOCK), flush=True)
