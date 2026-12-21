"""Replay the already frozen Chinese input-complement documents by source indices."""

import bisect
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

import score_qwen15b_ffn_input_complement as experiment
from drydistill.eval_data import sha256
from score_qwen15b_rank512_fisher import install_link
from score_qwen15b_vocab_subspace import read, token_hash


def frozen():
    lock = experiment.OUT / "protocol.json"
    plan = read(lock)
    if read(experiment.REPORT / "plan.json") != plan:
        raise ValueError("The recipe and fresh Chinese source lock differ")
    for name, digest in plan["source_sha256"].items():
        if sha256(name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    folder = Path(plan["start"]["path"])
    install_link(experiment.WORK / experiment.ARM, folder)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    cases, opened = {}, {}
    for group, cohort in plan["new_opus"]["cohorts"].items():
        receipt = cohort["publication"]
        path = Path(receipt["file"])
        if path not in opened:
            if sha256(path) != receipt["sha256"]:
                raise ValueError("The fixed Chinese OPUS publication changed")
            file = pq.ParquetFile(path)
            offsets = [0]
            for i in range(file.num_row_groups):
                offsets.append(offsets[-1] + file.metadata.row_group(i).num_rows)
            opened[path] = file, offsets, {}
        file, offsets, cache = opened[path]
        docs = []
        for row in cohort["documents"]:
            text = []
            for source in row["source_row_ids"]:
                j = bisect.bisect_right(offsets, source) - 1
                if j not in cache:
                    cache[j] = file.read_row_group(j, columns=["translation"]).column(0).to_pylist()
                text.append(cache[j][source - offsets[j]]["zh"].strip())
            ids = tokenizer.encode("\n".join(text), add_special_tokens=False).ids[:512]
            if token_hash(ids) != row["token_sha256"] or len(ids) - 1 != row["true_targets"]:
                raise ValueError("Previously frozen Chinese text or tokenizer changed")
            docs.append((row["id"], ids))
        cases[group] = docs
    return plan, cases, read(folder / "mapping.json")


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    experiment.run(*frozen())
