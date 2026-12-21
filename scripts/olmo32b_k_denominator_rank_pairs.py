"""Freeze a parity-preserving real K-width reduction after the odd-width BF16 failure."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import olmo32b_k_denominator_rank_bound as bounded


data, gains, trial = bounded.data, bounded.gains, bounded.trial
base, shared = bounded.base, bounded.shared
REPORT = bounded.REPORT.with_name("k_denominator_rank_pairs")
OUT = bounded.OUT.with_name(REPORT.name)
ROLE = "rank128_k_denominator_rank_pairs"
PARENT, PARENT_REPORT = bounded.PARENT, bounded.PARENT_REPORT
SALT = "olmo32b-k-denominator-rank-parity-independent-train-v1"


def partition(old):
    overlay = base.read(PARENT / "overlay.json")
    index = base.read(PARENT / trial.first.INDEX)["weight_map"]
    changed, details = {}, {}
    for depth, record in old["k_layers"].items():
        available = record["drop_sketch_rows"]
        count = len(available) - len(available) % 2
        if not count:
            continue
        layer = int(depth)
        plan = overlay["projections"]["k"][layer]
        name = bounded.weight_name(layer)
        with trial.rows.safe_open(PARENT / index[name], framework="pt", device="cpu") as shard:
            parent = shard.get_tensor(name)
            energy = parent[len(plan["keep"]):].double().square().sum(-1)
            drop = sorted(sorted(available, key=lambda i: (float(energy[i]), i))[:count])
            changed[name] = parent[bounded.coordinates(plan, drop)].contiguous()
        removed = float(energy[drop].sum())
        details[depth] = {"old_rank": record["old_rank"], "new_rank": record["old_rank"] - count, "drop_sketch_rows": drop,
                          "retained_active_rows": record["retained_active_rows"], "discarded_squared_frobenius": removed,
                          "prior_sketch_squared_frobenius": float(energy.sum()), "removed_fraction": removed / float(energy.sum())}
        if changed[name].shape[0] % 2 != parent.shape[0] % 2:
            raise ValueError("Expected preserved physical GEMM output-width parity")
    return overlay, changed, details


def cohort(previous):
    seen = {r["id"] for r in previous["archive_windows"]}
    source = base.read(data.REPORT / "training_windows.json")["windows"]["check"]
    remaining = sorted((r for r in source if r["id"] not in seen),
                       key=lambda r: hashlib.sha256(f"{SALT}/{r['id']}".encode()).hexdigest())
    pg = [r for r in remaining if r["domain"] == "pg19_train"]
    c4 = [r for r in remaining if r["domain"] == "c4_train"]
    if len(pg) < 10 or len(c4) < 8:
        raise ValueError("The preceding K experiment left insufficient new TRAIN observations")
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    long = []
    for row in pg[8:]:
        raw = data.robust.data.download(row["source"])
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError("The held TRAIN book source changed")
        text = raw.decode("utf-8-sig")
        start = min(max(2048, row["character_offset"]), len(text) // 2)
        ids = tokenizer.encode(text[start:start + 16384], add_special_tokens=False).ids[:1537]
        if len(ids) == 1537:
            long.append(row | {"character_offset": start, "ids": ids})
        if len(long) == 2:
            break
    if len(long) != 2:
        raise ValueError("Insufficient held TRAIN books with a natural 1,536-token segment")
    return pg[:8] + c4[:8] + long


def freeze(detail, old, devices):
    report = bounded.REPORT / "native_exact_witness.json"
    witness = base.read(report)
    if (witness["passed_training_archive"] or base.read(bounded.REPORT / "outcome.json")["archive_check_pass"] or
            len(old["k_layers"]) != 5):
        raise ValueError("The previous unpaired physical trial must have failed before cold development")
    paths = (Path(__file__), Path(bounded.__file__), Path(gains.__file__), bounded.REPORT / "protocol.json", report,
             bounded.REPORT / "outcome.json", data.REPORT / "training_windows.json", PARENT / bounded.MANIFEST,
             PARENT / "overlay.json", gains.REPORT / "outcome.json", shared.REPORT / "protocol.json")
    n = sum(len(d["drop_sketch_rows"]) for d in detail.values())
    lock = {"source_sha256": {str(p): shared.sha256(p) for p in paths}, "devices": list(map(str, devices)),
            "parent_parameters": old["parent_parameters"], "physical_parameters": old["parent_parameters"] - 5120 * n,
            "rows_removed": n, "k_layers": detail, "fixed_absolute_per_layer_energy_cap": bounded.CAP_ABS,
            "fixed_fraction_of_prior_sketch_energy_cap": bounded.CAP_REL, "new_training_or_calibration_steps": 0,
            "rule": "Take the largest even count of the already bounded low-energy denominator rows in each layer. "
                    "No data-driven weight refit and no padded placeholder row. The narrower native GEMM preserves output "
                    "width parity. Check independently on source books and hosts unused by the preceding unpaired K check. "
                    "Only a passed original local active-bit and full native probability gate opens the original "
                    "development and subsequent held and utility assessments.", "archive_gate": old["archive_gate"]}
    path = REPORT / "protocol.json"
    if path.exists():
        seen = base.read(path)
        if any(seen[k] != v for k, v in lock.items()):
            raise ValueError("Frozen paired denominator shape mechanism changed")
        return seen
    lock |= {"archive_windows": cohort(old)}
    shared.save(path, lock)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", n) for n in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    with ExitStack() as scope:
        for path in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
            lock = scope.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = base.read(bounded.REPORT / "protocol.json")
        overlay, values, values_by_depth = partition(old)
        plan = freeze(values_by_depth, old, devices)
        print("Frozen paired physical K shrink", plan["rows_removed"], plan["physical_parameters"], flush=True)
        with patch.multiple(bounded, REPORT=REPORT, OUT=OUT, ROLE=ROLE):
            if not (REPORT / "construction.json").exists():
                bounded.export(overlay, values, plan)
            if not (REPORT / "physical_audit.json").exists():
                bounded.physical_audit(plan, overlay)
            witness = REPORT / "native_exact_witness.json"
            try:
                if witness.exists() and not base.read(witness)["passed_training_archive"]:
                    raise bounded.ArchiveRejected("The earlier paired native witness failed")
                with patch.multiple(gains.packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                                    load_packed=gains.load_candidate, witness=bounded.witness):
                    gains.packed.run(plan, devices)
            except bounded.ArchiveRejected:
                shared.save(REPORT / "outcome.json", {"archive_check_pass": False, "selected": None,
                                                      "independent_pass": False, "original_utility": None, "finished": True})


if __name__ == "__main__":
    main()
