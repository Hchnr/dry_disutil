"""Repeat the exact long Qwen deployment route on two new genuine C4 requests."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import bench_qwen15b_weight_parent_long_input as long
from prepare_qwen15b_weight_parent_runtime import RECEIPT, STATE
from score_qwen15b_vocab_subspace import read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from scripts.ifeval_run import verify

REPORT = long.OUT / "c4_transfer"
LOCK = REPORT / "protocol.json"
EXACT_LOW_RANK = long.OUT / "low_rank_continuation_protocol.json"
CATALOG = long.previous.BASE / "fresh_natural_tail/protocol.json"
SALT = "drydistill/weight-parent-deterministic-single-token-c4-transfer/v1"


def checked():
    base = read(LOCK)
    for filename, checksum in base["source_sha256"].items():
        verify(Path(filename), checksum)
    verify(STATE, base["staged_native_state_sha256"])
    return base


def freeze(device):
    if LOCK.exists():
        frozen = checked()
        if frozen["device"] != device:
            raise ValueError("The independent request hardware is already registered")
        return frozen
    baseline = read(long.LOCK)
    earlier = read(long.OUT / "result.json")
    verify(long.LOCK, earlier["protocol_sha256"])
    if not earlier["gate_passed"]:
        raise ValueError("The fixed input route has not passed its development benchmark")
    for filename, checksum in baseline["sources_sha256"].items():
        verify(Path(filename), checksum)
    if device == baseline["device"]:
        raise ValueError("This replication must use a separate H100")
    catalog = read(CATALOG)["new_c4"]
    raw = Path(catalog["path"])
    verify(raw, catalog["sha256"])
    excluded = {case["id"] for case in read(EXACT_LOW_RANK)["cases"]}
    mapping = Path(baseline["student"]["path"]) / "mapping.json"
    roles = read(mapping)
    logical, count = roles["tail_to_prototype"], roles["physical_size"]
    tokenizer = Tokenizer.from_file(str(mapping.with_name("tokenizer.json")))
    indexes = {int(row["id"].rsplit("-", 1)[-1]): row for row in catalog["records"] if row["id"] not in excluded}
    context, step = baseline["archived_case"]["context"], baseline["steps"]
    candidates = {}
    with gzip.open(raw, "rt", encoding="utf-8") as source:
        for i, line in enumerate(source):
            if i > max(indexes):
                break
            if i not in indexes:
                continue
            row = indexes[i]
            text = json.loads(line)["text"]
            tokens = tokenizer.encode(text, add_special_tokens=False).ids[:2048]
            if token_hash(tokens) != row["token_sha256"]:
                raise ValueError("Archived C4 source tokenizer evidence changed")
            j = next((j for j in range(context, len(tokens) - step + 2) if logical[tokens[j]] >= count), None)
            if j is None:
                continue
            sequence = tokens[j - context:j + step - 1]
            candidates[row["id"]] = {
                "id": row["id"], "document": row["id"], "context": context, "ids": sequence,
                "source_host": row["host"], "source_token_offset": j - context, "token_sha256": token_hash(sequence),
                "forced_low_rank_positions": [k for k, token in enumerate(sequence[context:]) if logical[token] >= count],
            }
    ordering = sorted(candidates, key=lambda name: hashlib.sha256(f"{SALT}/{name}".encode()).digest())
    if len(ordering) < 2:
        raise ValueError("The archive does not contain two new genuine low-rank forced windows")
    paths = (Path(__file__), Path(long.__file__), long.LOCK, long.OUT / "result.json", EXACT_LOW_RANK,
             CATALOG, raw, mapping, RECEIPT,
             Path("src/drydistill/qwen_parent_residual_input_kernel.py"))
    result = {"source_sha256": {str(path): sha256(path) for path in paths}, "device": device,
              "staged_native_state_sha256": sha256(STATE), "cases": [candidates[i] for i in ordering[:2]],
              "route": "Unmodified deterministic eager method and 18 orders from the prior matched teacher test. "
                       "Fix two C4 texts on another H100 before running any numerical or timing outcome. "
                       "Time each model's real free continuation; the forced windows separately exercise low-rank inputs."}
    REPORT.mkdir(parents=True, exist_ok=True)
    save(LOCK, result)
    return result


def run(device):
    frozen = freeze(device)
    original = read(long.LOCK)
    torch.set_num_threads(8)
    for index, case in enumerate(frozen["cases"], start=1):
        directory = REPORT / f"case_{index}"
        directory.mkdir(parents=True, exist_ok=True)
        protocol = directory / "protocol.json"
        plan = original | {"archived_case": case, "device": device, "transfer_protocol_sha256": sha256(LOCK)}
        if protocol.exists() and read(protocol) != plan:
            raise ValueError("The child request protocol changed")
        if not protocol.exists():
            save(protocol, plan)
        with patch.multiple(long, OUT=directory, LOCK=protocol, DEVICE=torch.device(device)):
            long.run(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.device)
    else:
        run(args.device)
