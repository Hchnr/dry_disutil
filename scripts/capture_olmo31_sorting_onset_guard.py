"""Freeze and collect early ordinary program decisions, outside all evaluation panels."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import fit_olmo31_sorting_readout_metric as earlier
from scripts.ifeval_run import sha, write_json


source, suite, study, guard = earlier.source, earlier.protocol.suite, earlier.study, earlier.protocol.guard
REPORT = earlier.REPORT / "onset_guard"
WORK = earlier.WORK / "onset_guard"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "capture.json"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    plan = study.freeze()
    p1 = earlier.protocol.freeze()
    base = plan["models"]["fixed_masked"]
    tok = Tokenizer.from_file(str(Path(base["path"]) / "tokenizer.json"))
    rows = guard.load_rows(guard.CORPUS)
    human = guard.load_rows(guard.PUBLIC)
    known = guard.cases(guard.freeze(), "fit") + guard.cases(guard.freeze(), "canary") + study.READ(Path(p1["mbpp"]))
    names = {q["entry"] for q in human} | {q["function"] for q in known}
    blocked = {"names": names, "shingles": set().union(*(guard.shingles(x["question"]) for x in human + known))}
    partitions = {}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    for label, lo, hi, size in (("fit", 601, 974, 48), ("held", 11, 510, 36)):
        ordered = sorted((q for q in rows if lo <= q["task_id"] <= hi),
                         key=lambda q: sha256(f"olmo31-early-source-20261220/{label}/{q['task_id']}".encode()).digest())
        items = []
        for q in ordered:
            candidate = guard.fixture(q, blocked, tok)
            if candidate is None or (label == "fit" and candidate["category"] != "other"):
                continue
            items.append(candidate)
            blocked["names"].add(candidate["function"])
            if len(items) == size:
                break
        if len(items) != size:
            raise ValueError(f"Too few disjoint programs for {label} onset protocol")
        path = WORK / f"{label}.json"
        write_json(path, items)
        partitions[label] = {"path": str(path), "ids": [q["id"] for q in items]}
    refs = (Path(__file__), earlier.OUT, earlier.protocol.LOCK, guard.CORPUS, guard.PUBLIC, guard.LOCK,
            Path(partitions["fit"]["path"]), Path(partitions["held"]["path"]))
    record = {"pins": {str(p): sha(p) for p in refs}, "partitions": partitions, "cap": 32, "batch": 4,
              "scope": "Variant follows aggregate regression analysis using a new calibration archive. "
                       "The first 32 native decisions of 48 disjoint ordinary author-train MBPP programs "
                       "become hard guard inequalities. No HumanEval text or response enters calibration. "
                       "Do not change the earlier Fisher penalty, source proposals or physical parameter budget. "
                       "Predeclare 36 distinct additional official MBPP test IDs and preserve original panels as regressions."}
    write_json(LOCK, record)
    return record


@torch.inference_mode()
def batch(model, rows, plan, eos):
    ids = [q["input_ids"] for q in rows]
    width = max(map(len, ids))
    pad = model.config.pad_token_id
    z = torch.tensor([[pad] * (width-len(x)) + x for x in ids], device=model.device)
    attn = torch.tensor([[0] * (width-len(x)) + [1] * len(x) for x in ids], device=model.device)
    tracker = source.Capture(model, [[0]*plan["cap"] for _ in rows], 6)
    cfg = GenerationConfig(max_new_tokens=plan["cap"], do_sample=False, pad_token_id=pad, eos_token_id=eos,
                           use_cache=True)
    try:
        produced = model.generate(input_ids=z, attention_mask=attn, generation_config=cfg).tolist()
    except BaseException:
        for h in tracker.handles:
            h.remove()
        raise
    fields = tracker.finish()
    packed = []
    for i, (case, seq) in enumerate(zip(rows, produced, strict=True)):
        generated = seq[width:]
        term = next((j for j, t in enumerate(generated) if t in eos), None)
        n = term + 1 if term is not None else len(generated)
        field = {k: v[i, :n].contiguous() for k, v in fields.items()}
        if field["native"].tolist() != generated[:n]:
            raise ValueError(f"Native onset path did not match raw best scores in {case['id']}")
        field["desired_score"] = field["scores"][:, 0]
        field["desired"] = field["native"]
        field["source_change"] = torch.zeros(n, dtype=torch.bool)
        for key in ("swiglu", "down", "skip", "head"):
            field[key] = field[key].view(torch.int16)
        packed.append((case["id"], generated[:n], field))
    return packed


@torch.inference_mode()
def capture(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    protocol, plan = freeze(), study.freeze()
    items = study.READ(Path(protocol["partitions"]["fit"]["path"]))
    rows = []
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(plan, "fixed_masked", device)
        with olmo_layer_rope(model):
            for start in range(0, len(items), protocol["batch"]):
                rows.extend(batch(model, items[start:start+protocol["batch"]], protocol, plan["stops"]))
                print("new onset paths", len(rows), "/", len(items), flush=True)
    fields = {key: torch.cat([values[key] for _, _, values in rows]).numpy() for key in rows[0][2]}
    archive = WORK / "early_states.npz"
    np.savez(archive, **fields)
    result = {"pins": {str(p): sha(p) for p in (LOCK, archive)}, "gpu": gpu, "positions": len(fields["desired"]),
              "archive": str(archive), "tracks": [{"id": item, "tokens": ids, "label": "onset", "positions": len(ids)}
                                                  for item, ids, _ in rows]}
    write_json(OUT, result)
    print(result["positions"], "new native branch constraints", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if args.freeze_only:
        print(freeze()["partitions"], flush=True)
    else:
        capture(args.gpu)
