"""Test weight-only cross-seed down-column transfer against a matched shuffle."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill import independent
from drydistill.eval_report import paired_ppl
from scripts import audit_pythia_vocabulary_alignment as match
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = match.REPORT / "output_transfer"
LOCK = REPORT / "protocol.json"
CACHE = Path("/tmp/dry_disutil_20261218/pythia_output_transfer")
SOURCES = {"pg19": Path("data/pg19/wiki_pg19_test.jsonl"),
           "c4": Path("data/query_frontier_confirmation/wiki_c4_confirmation.jsonl")}
ASSIGNMENTS = {0: "weight_up_only", 11: "weight_lexical_joint"}
SEED = 2026121903
CONTEXT = 256
COUNT = 32


def freeze():
    if LOCK.exists():
        plan = read_json(LOCK)
        for file, digest in plan["sources"].items():
            verify(Path(file), digest)
        return plan
    old = match.freeze()
    out = read_json(match.RESULT)
    verify(match.LOCK, out["protocol_sha256"])
    maps = match.REPORT / "maps.json"
    verify(maps, out["map_sha256"])
    members = old["pairs"]["weight"]
    refs = [Path("data/models") / name for name in members]
    tok = Tokenizer.from_file(str(refs[0] / "tokenizer.json"))
    tasks = {}
    for domain, source in SOURCES.items():
        records = []
        for line in source.read_text().splitlines():
            row = json.loads(line)
            ids = tok.encode(row["text"], add_special_tokens=False).ids[:CONTEXT]
            if len(ids) == CONTEXT:
                records.append({"id": row["id"], "ids": ids})
        records.sort(key=lambda row: hashlib.sha256(f"{SEED}/{domain}/{row['id']}".encode()).digest())
        tasks[domain] = records[:COUNT]
        if len(tasks[domain]) != COUNT:
            raise ValueError(f"Not enough untouched text positions for {domain}")
    files = (Path(__file__), match.LOCK, match.RESULT, maps, *SOURCES.values(),
             *(p / name for p in refs for name in ("source.json", "config.json", "tokenizer.json")))
    plan = {"sources": {str(p): sha(p) for p in files}, "teachers": members, "tasks": tasks,
            "lexical_anchors": old["lexical_fit_ids"], "interpolation": 0.25, "relative_ridge": 0.01,
            "upper_tenth": "Select first and final FFN channel deciles by fitted lexical similarity of the assigned pair.",
            "layers_zero_based": ASSIGNMENTS, "seed": SEED,
            "method": "Fit ridge transport between the two readout coordinate systems using aligned vocabulary rows. "
                      "Transfer only selected FFN down columns, preserving anchor norms before blending. Randomly "
                      "shuffle the same donor columns and exactly match FP32 displacement per block for the control. "
                      "No construction text, complete model forward or backward. Score all checkpoints on the same two "
                      "English held-outs after sealing the assignment and rules; success requires matched better than both "
                      "teachers and equivalently dosed shuffle on both PPL paired 95% upper bounds."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def sheet(weight, ids):
    x = weight[ids].double()
    return x - x.mean(0, keepdim=True)


def transport(left, right, ids, ridge):
    a, b = (sheet(net.embed_out.weight, ids) for net in (left, right))
    gram = a.T @ a
    decay = ridge * gram.diagonal().mean()
    return torch.linalg.solve(gram + torch.eye(gram.shape[0], dtype=gram.dtype) * decay, a.T @ b).float()


def proposals(a, b, coordinate, ids, mapping, method):
    left, right = match.dictionary(a[0], a[1], ids), match.dictionary(b[0], b[1], ids)
    if method == "weight_up_only":
        lhs, rhs = left[0], right[0]
    else:
        lhs, rhs = match.joint(left), match.joint(right)
    proximity = (lhs * rhs[mapping]).sum(dim=1)
    selection = proximity.topk(proximity.numel() // 10).indices
    parent = a[1].mlp.dense_4h_to_h.weight[:, selection].contiguous()
    donors = coordinate @ b[1].mlp.dense_4h_to_h.weight[:, mapping[selection]]
    return selection, parent, donors, proximity[selection]


def displacement(before, donor):
    return F.normalize(donor, dim=0) * before.norm(dim=0) - before


def energy(x):
    return float(x.square().sum(dtype=torch.float64))


@torch.inference_mode()
def build(a, b, plan):
    ids = torch.tensor(plan["lexical_anchors"], dtype=torch.long)
    t = transport(a, b, ids, plan["relative_ridge"])
    maps = read_json(match.REPORT / "maps.json")["weight"]
    variants = {"matched": {}, "shuffle": {}}
    audit = {}
    for layer, method in ASSIGNMENTS.items():
        left, right = [net.gpt_neox.layers[layer] for net in (a, b)]
        index, parent, donor, sc = proposals((a, left), (b, right), t, ids,
                                             torch.tensor(maps[str(layer + 1)][method]), method)
        d = displacement(parent, donor)
        shuffled = torch.randperm(index.numel(), generator=torch.Generator().manual_seed(SEED + layer))
        control = displacement(parent, donor[:, shuffled])
        alpha = plan["interpolation"]
        beta = alpha * (energy(d) / energy(control)) ** 0.5
        edits = [parent + alpha * d, parent + beta * control]
        actual = [energy(x - parent) for x in edits]
        if abs(actual[0] - actual[1]) > 1e-6 * actual[0]:
            raise ValueError("FP32 writeback energies do not match")
        for role, edit in zip(variants, edits, strict=True):
            w = left.mlp.dense_4h_to_h.weight.clone()
            w[:, index] = edit
            variants[role][layer] = w
        audit[layer + 1] = {"indices": index.tolist(), "match": method, "actual_energy": dict(zip(variants, actual, strict=True)),
                            "shuffle_scale": beta, "fitted_similarity_median": float(sc.median())}
    return variants, audit


@torch.inference_mode()
def score(net, plan):
    out = {}
    for domain, cases in plan["tasks"].items():
        rows = []
        for i in range(0, len(cases), 4):
            sample = cases[i : i + 4]
            x = torch.tensor([row["ids"] for row in sample], dtype=torch.long)
            logits = net(input_ids=x[:, :-1], use_cache=False).logits
            nll = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").sum(1)
            rows.extend({"id": row["id"], "tokens": CONTEXT - 1, "nll": float(y)} for row, y in zip(sample, nll, strict=True))
        out[domain] = rows
    return out


def paired(current, reference):
    point = sum(a["nll"] - b["nll"] for a, b in zip(current, reference, strict=True)) / sum(r["tokens"] for r in current)
    b = paired_ppl(current, reference, 10_000, np.random.default_rng(SEED))
    return {"ppl_change_percent": float(np.expm1(point) * 100),
            "paired_95_percent": ((np.quantile(b, [0.025, 0.975]) - 1) * 100).tolist()}


@torch.inference_mode()
def run():
    plan = freeze()
    result = REPORT / "scores.json"
    if result.exists():
        verify(LOCK, read_json(result)["protocol_sha256"])
        return
    start = monotonic()
    for name in plan["teachers"]:
        verify(Path("data/models") / name / "pytorch_model.bin", independent.FINAL_SHA256[name])
    a, b = [independent.load_model(Path("data/models") / name) for name in plan["teachers"]]
    edits, audit = build(a, b, plan)
    rows = {"anchor": score(a, plan), "donor": score(b, plan)}
    del b
    CACHE.mkdir(parents=True, exist_ok=True)
    for role, replacement in edits.items():
        for layer, weight in replacement.items():
            a.gpt_neox.layers[layer].mlp.dense_4h_to_h.weight.copy_(weight)
        print(role, "candidate", flush=True)
        output = CACHE / role
        a.save_pretrained(output, safe_serialization=True)
        released = independent.load_model(output)
        rows[role] = score(released, plan)
        del released
    scores = {domain: {role: {ref: paired(rows[role][domain], rows[ref][domain])
                              for ref in ("anchor", "donor", "shuffle") if ref != role}
                       for role in edits} for domain in plan["tasks"]}
    write_json(REPORT / "per_document.json", rows)
    write_json(result, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(REPORT / "per_document.json"),
                        "scores": scores, "audit": audit, "parameters": sum(p.numel() for p in a.parameters()),
                        "seconds": monotonic()-start})
    print(scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    else:
        run()
