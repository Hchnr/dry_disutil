"""Replay the immutable natural-tail protocol by frozen publication indices."""

import bisect
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save

import score_qwen15b_packed_tail_natural as fixed


def prepare_replay():
    lock = fixed.OUT / "protocol.json"
    plan = fixed.read(lock)
    for filename, expected in plan["source_sha256"].items():
        if sha256(Path(filename)) != expected:
            raise ValueError(f"Frozen scoring source changed: {filename}")
    anchor = Path(plan["anchor"]["path"])
    tokenizer = Tokenizer.from_file(str(anchor / "tokenizer.json"))
    mapping = fixed.read(anchor / "mapping.json")
    cases, cache = {}, {}
    for name, info in plan["new_opus"]["cohorts"].items():
        origin = info["publication"]
        pair = info["pair"]
        language = name.split("_", 1)[0]
        if pair not in cache:
            path = Path(origin["file"])
            if sha256(path) != origin["sha256"]:
                raise ValueError(f"Official publication changed: {pair}")
            file = pq.ParquetFile(path)
            offsets = [0]
            for j in range(file.num_row_groups):
                offsets.append(offsets[-1] + file.metadata.row_group(j).num_rows)
            cache[pair] = file, offsets, {}
        file, offsets, groups = cache[pair]
        current = []
        for item in info["documents"]:
            texts = []
            for index in item["source_row_ids"]:
                group = bisect.bisect_right(offsets, index) - 1
                if group not in groups:
                    groups[group] = file.read_row_group(group, columns=["translation"]).column(0).to_pylist()
                texts.append(groups[group][index - offsets[group]][language].strip())
            tokens = tokenizer.encode("\n".join(texts), add_special_tokens=False).ids[:512]
            if fixed.token_hash(tokens) != item["token_sha256"]:
                raise ValueError(f"Frozen OPUS prompt changed: {item['id']}")
            current.append((item["id"], tokens))
        cases[name] = current
    meta = plan["new_c4"]
    path = Path(meta["path"])
    if sha256(path) != meta["sha256"]:
        raise ValueError("Official frozen C4 shard changed")
    order = {int(r["id"].rsplit("-", 1)[1]): r for r in meta["records"]}
    recovered = {}
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for i, line in enumerate(stream):
            if i not in order:
                continue
            item = order[i]
            tokens = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False).ids[:2048]
            if fixed.token_hash(tokens) != item["token_sha256"]:
                raise ValueError(f"Frozen C4 prompt changed: {item['id']}")
            recovered[item["id"]] = tokens
    cases["c4_ordinary"] = [(x["id"], recovered[x["id"]]) for x in meta["records"]]
    save(fixed.OUT / "frozen_replay_receipt.json", {"protocol_sha256": sha256(lock), "script_sha256": sha256(__file__),
         "scope": "Replay immutable JSON arrays of source indexes. The exploratory selector produced tuples before JSON serialization. "
                  "No document, threshold, model, native loader or score computation changes.",
         "token_sha256_verified_by_cohort": {k: len(v) for k,v in cases.items()}})
    return plan, cases, mapping


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    with patch.object(fixed, "prepare", prepare_replay):
        fixed.run(SimpleNamespace(action="run", work=fixed.WORK, device="cuda:7"))
