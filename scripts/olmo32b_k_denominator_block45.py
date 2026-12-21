"""Independently qualify the known stable block-45 denominator-only shape."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import olmo32b_k_denominator_rank_pairs as pairs


bounded, data, gains, trial = pairs.bounded, pairs.data, pairs.gains, pairs.trial
base, shared, PARENT, PARENT_REPORT = pairs.base, pairs.shared, pairs.PARENT, pairs.PARENT_REPORT
REPORT = bounded.REPORT.with_name("k_denominator_block45")
OUT = bounded.OUT.with_name(REPORT.name)
ROLE = "rank128_k_denominator_block45"
DEPTH = 45
SALT = "olmo32b-block45-k-native-stable-confirmation-v1"


def cohort(first, second):
    used = first["archive_windows"] + second["archive_windows"]
    ids = {r["id"] for r in used}
    hashes = {r["source_sha256"] for r in used}
    hosts = {r["host"] for r in used if "host" in r}
    all_rows = base.read(data.REPORT / "training_windows.json")["windows"]["fit"]
    eligible = sorted((r for r in all_rows if r["id"] not in ids and r["source_sha256"] not in hashes and
                       r.get("host") not in hosts), key=lambda r: hashlib.sha256(f"{SALT}/{r['id']}".encode()).digest())
    pg = [r for r in eligible if r["domain"] == "pg19_train"]
    c4 = [r for r in eligible if r["domain"] == "c4_train"]
    sizes = (127, 191, 223, 255, 256, 256, 129, 197)
    short = [r | {"ids": r["ids"][:size + 1]} for part in (pg, c4) for r, size in zip(part, sizes)]
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    long = []
    for row in pg[len(sizes):]:
        raw = data.robust.data.download(row["source"])
        if hashlib.sha256(raw).hexdigest() != row["source_sha256"]:
            raise ValueError("Unchanged official PG19 TRAIN book hash was required")
        text = raw.decode("utf-8-sig")
        start = min(max(2048, row["character_offset"]), len(text) // 2)
        size = (1533, 1536)[len(long)]
        tokens = tokenizer.encode(text[start:start + 16384], add_special_tokens=False).ids[:size + 1]
        if len(tokens) == size + 1:
            long.append(row | {"ids": tokens, "character_offset": start})
        if len(long) == 2:
            break
    if len(short) != 16 or len(long) != 2:
        raise ValueError("Not enough archive TRAIN sources disjoint from both earlier K probes")
    return short + long


def freeze(devices):
    old, paired = (base.read(p / "protocol.json") for p in (bounded.REPORT, pairs.REPORT))
    detail = old["k_layers"][str(DEPTH)]
    if detail != paired["k_layers"][str(DEPTH)] or detail["new_rank"] != 4:
        raise ValueError("The prior two probes must have exactly the same narrower block45 shape")
    sources = [Path(__file__), Path(bounded.__file__), Path(pairs.__file__), PARENT / bounded.MANIFEST,
               PARENT / "overlay.json", PARENT / trial.first.INDEX, gains.REPORT / "outcome.json",
               data.REPORT / "training_windows.json", shared.REPORT / "protocol.json"]
    for parent in (bounded.REPORT, pairs.REPORT):
        native = base.read(parent / "native_exact_witness.json")["local_k"][str(DEPTH)]
        outcome = base.read(parent / "outcome.json")
        if outcome["archive_check_pass"] or native["active_bf16_values_changed"] or (
                native["maximum_relative_fp32_denominator_delta_before_sqrt"] != 0):
            raise ValueError("The earlier shape probes do not support block45-only isolation")
        sources.extend(parent / f for f in ("protocol.json", "native_exact_witness.json", "outcome.json"))
    n = len(detail["drop_sketch_rows"])
    plan = {"source_sha256": {str(p): shared.sha256(p) for p in sources}, "devices": list(map(str, devices)),
            "parent_parameters": old["parent_parameters"], "physical_parameters": old["parent_parameters"] - 5120 * n,
            "rows_removed": n, "k_layers": {str(DEPTH): detail}, "archive_gate": old["archive_gate"],
            "new_training_or_calibration_steps": 0,
            "rule": "Use only the pre-existing block45 rank-4 shape that preserved active BF16 K and FP32 RMS "
                    "scale inputs on both earlier probes. Restrict actual stored and computed K width, with no "
                    "padding. No other layer changes. Independently replay unvisited TRAIN books and C4 hosts "
                    "including irregular short and long contexts before opening any original development."}
    path = REPORT / "protocol.json"
    if path.exists():
        saved = base.read(path)
        if any(saved[k] != v for k, v in plan.items()):
            raise ValueError("Frozen single-block physical prescription changed")
        return saved
    plan["archive_windows"] = cohort(old, paired)
    shared.save(path, plan)
    return plan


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
            lease = scope.enter_context(path.open("a"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(devices)
        overlay = base.read(PARENT / "overlay.json")
        name = bounded.weight_name(DEPTH)
        index = base.read(PARENT / trial.first.INDEX)["weight_map"]
        with trial.rows.safe_open(PARENT / index[name], framework="pt", device="cpu") as shard:
            old = shard.get_tensor(name)
            take = bounded.coordinates(overlay["projections"]["k"][DEPTH], plan["k_layers"][str(DEPTH)]["drop_sketch_rows"])
            changed = {name: old[take].contiguous()}
        print("Frozen isolated block45 K rank cut", plan["rows_removed"], plan["physical_parameters"], flush=True)
        with patch.multiple(bounded, REPORT=REPORT, OUT=OUT, ROLE=ROLE):
            if not (REPORT / "construction.json").exists():
                bounded.export(overlay, changed, plan)
            if not (REPORT / "physical_audit.json").exists():
                bounded.physical_audit(plan, overlay)
            witness = REPORT / "native_exact_witness.json"
            try:
                if witness.exists() and not base.read(witness)["passed_training_archive"]:
                    raise bounded.ArchiveRejected("Isolated block45 prior TRAIN probe failed")
                with patch.multiple(gains.packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                                    load_packed=gains.load_candidate, witness=bounded.witness):
                    gains.packed.run(plan, devices)
            except bounded.ArchiveRejected:
                shared.save(REPORT / "outcome.json", {"archive_check_pass": False, "selected": None,
                                                      "independent_pass": False, "original_utility": None, "finished": True})


if __name__ == "__main__":
    main()
