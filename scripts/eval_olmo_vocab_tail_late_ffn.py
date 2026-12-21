"""Trade small embedding directions for full late FFNs in the fixed OLMo tail student."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from compression_nll import load_checkpoint
from eval_olmo_vocab_tail_parent import BATCH, CHUNK, DOCS, EXTRA, TEACHER, WINDOW
from eval_olmo_vocab_tail_parent_metric import LOCK as PRIOR_LOCK
from eval_olmo_vocab_tail_parent_metric import ROOT as PRIOR
from eval_olmo_vocab_tail_parent_metric import TARGET as BASE
from eval_olmo_vocab_tail_parent_metric import WORK as PRIOR_WORK
from eval_olmo_vocab_tail_radius import (
    BASIS,
    COEFFICIENTS,
    RAW,
    WORD,
    digest,
    read,
    result_row,
    seal,
    table,
    verify,
)
from eval_olmo_vocab_tail_sides import host, old_c4_hosts_and_texts
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_parent import load_parent_vocab

ROOT = PRIOR.with_name("olmo3_vocab_tail_late_ffn")
WORK = PRIOR_WORK.with_name(ROOT.name)
OUT = WORK / "restored"
LOCK, RECEIPT = ROOT / "plan.json", ROOT / "construction.json"
ROLES = ("teacher", "weighted", "rank_only", "restored")
PAST = ("pg19", "c4", "fresh_c4", "unseen_c4")
FRESH = "independent_c4"
DROP = 32
SEED = 2026121965


def new_c4(tokenizer):
    hosts, texts, pins = old_c4_hosts_and_texts()
    # Cover previous inputs on this raw shard, regardless of their outcome.
    for path in ROOT.parent.glob("*/plan.json"):
        data = read(path)
        old_count = len(hosts)
        for block in data.values():
            rows = block.get("records", []) if isinstance(block, dict) else []
            for row in rows:
                if row.get("host"):
                    hosts.add(row["host"])
                    fingerprint = row.get("text_sha256") or row.get("source_text_sha256")
                    if fingerprint:
                        texts.add(fingerprint)
        if len(hosts) != old_count:
            pins[str(path)] = digest(path)
    before = len(hosts)
    with gzip.open(RAW, "rt", encoding="utf8") as text:
        documents = [json.loads(line) for line in text]
    order = sorted(range(len(documents)), key=lambda i: hashlib.sha256(f"olmo-vocab-late-ffn/{i}".encode()).digest())
    selected = []
    for i in order:
        row = documents[i]
        domain = host(row)
        mark = hashlib.sha256(row["text"].strip().encode()).hexdigest()
        if not domain or domain in hosts or mark in texts:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:WINDOW]
        if len(ids) < 1024:
            continue
        selected.append({"id": f"olmo-vocab-late-ffn-{i:06d}", "host": domain, "text_sha256": mark, "ids": ids})
        hosts.add(domain)
        texts.add(mark)
        if len(selected) == DOCS:
            break
    if len(selected) != DOCS:
        raise ValueError("Insufficient disjoint host coverage")
    return {"records": selected, "excluded_hosts": before}, pins


def freeze():
    if LOCK.is_file():
        return locked()
    prior, baseline = read(PRIOR_LOCK), read(PRIOR / "construction.json")
    config = read(BASE / "config.json")
    width, original = config["hidden_size"], config["intermediate_size"]
    released = (width + len(prior["selected_ids"])) * DROP
    layers = {}
    retained = released
    for i, current in reversed(tuple(enumerate(config["intermediate_sizes"]))):
        price = 3 * width * (original - current)
        if 0 < price <= retained:
            layers[str(i)] = {"old": current, "new": original, "params": price}
            retained -= price
    if layers.keys() != {"27", "29", "30"} or retained != 24576:
        raise ValueError("Expected to restore the three deepest non-full FFNs, using aligned dense sizes")
    c4, historical = new_c4(Tokenizer.from_file(str(BASE / "tokenizer.json")))
    files = (
        Path(__file__), PRIOR_LOCK, PRIOR / "construction.json", PRIOR / "per_document.csv",
        PRIOR.with_name("olmo3_vocab_tail_parent") / "plan.json",
        BASE / "config.json", BASE / "mapping.json", BASE / "tokenizer.json", RAW,
        TEACHER / "model.safetensors.index.json", Path("src/drydistill/eval_score.py"),
        Path("src/drydistill/olmo_vocab_parent.py"), Path("src/drydistill/olmo_rope.py"),
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {
        "files": historical | {str(p): digest(p) for p in files},
        "c4": c4, "layers": layers, "language": prior["language"], "settings": {"bootstrap": 10000, "seed": SEED},
        "old_rank": prior["rank"], "new_rank": prior["rank"] - DROP, "released_params": released,
        "physical": {"teacher": prior["teacher_count"], "weighted": baseline["params"],
                     "rank_only": baseline["params"] - released, "restored": baseline["params"] - retained},
        "teacher_files": prior["teacher_files"], "old_sha256": baseline["checkpoint_sha256"],
        "aux_sha256": prior["parent"][EXTRA], "gate": {"teacher_upper": 2.0, "new_peer_upper": 0.1},
        "rule": "Remove the smallest 32 ascending dimensions from the previously frozen metric factorization. "
                "Restore original complete BF16 FFNs in the three deepest pruned layers without additional examples. "
                "The rank-only branch applies the identical factor slice without restoring layers.",
    })


def locked():
    plan = read(LOCK)
    for name, checksum in plan["files"].items():
        verify(Path(name), checksum)
    return plan


def sliced_indices(pruned, dense):
    def signatures(weight):
        encoded = weight[:, :16].contiguous().view(torch.uint8).numpy()
        return [row.tobytes() for row in encoded]

    candidates = signatures(dense)
    lookup = {sig: i for i, sig in enumerate(candidates)}
    if len(lookup) != len(candidates):
        raise ValueError("Ambiguous gate row signature")
    keep = [lookup[sig] for sig in signatures(pruned)]
    if sorted(set(keep)) != keep or not torch.equal(pruned, dense[keep]):
        raise ValueError("The compact gate projection is not an exact ascending teacher slice")
    return keep


@torch.inference_mode()
def build():
    plan = locked()
    verify(BASE / WORD, plan["old_sha256"])
    verify(BASE / EXTRA, plan["aux_sha256"])
    index = read(TEACHER / "model.safetensors.index.json")["weight_map"]
    config, mapping = (read(BASE / name) for name in ("config.json", "mapping.json"))
    state = load_file(BASE / WORD)
    number = plan["old_rank"] - plan["new_rank"]
    if state[BASIS].size(0) != plan["old_rank"] or state[COEFFICIENTS].size(1) != plan["old_rank"]:
        raise ValueError("Unexpected archived input factor width")
    state[BASIS] = state[BASIS][number:].contiguous()
    state[COEFFICIENTS] = state[COEFFICIENTS][:, number:].contiguous()
    changed, restored = {BASIS, COEFFICIENTS}, {}
    with ExitStack() as stack:
        shards = {}
        for layer, dimensions in plan["layers"].items():
            names = [f"model.layers.{layer}.mlp.{module}_proj.weight" for module in ("gate", "up", "down")]
            for filename in {index[name] for name in names} - shards.keys():
                verify(TEACHER / filename, plan["teacher_files"][filename])
                shards[filename] = stack.enter_context(safe_open(TEACHER / filename, framework="pt"))
            gate, up, down = (shards[index[name]].get_tensor(name) for name in names)
            keep = sliced_indices(state[names[0]], gate)
            if not torch.equal(state[names[1]], up[keep]) or not torch.equal(state[names[2]], down[:, keep]):
                raise ValueError("A late compact FFN contains anything other than exact teacher channels")
            restored[layer] = sorted(set(range(dimensions["new"])) - set(keep))
            config["intermediate_sizes"][int(layer)] = dimensions["new"]
            state.update(dict(zip(names, (gate, up, down), strict=True)))
            changed.update(names)
        count = sum(t.numel() for t in state.values())
        aux = load_file(BASE / EXTRA)["gain"]
        if count + aux.numel() != plan["physical"]["restored"]:
            raise ValueError("New checkpoint does not use the actual physical budget")
        OUT.mkdir(parents=True, exist_ok=True)
        for file in BASE.iterdir():
            if file.name not in (WORD, "mapping.json", "config.json"):
                copyfile(file, OUT / file.name)
        save(OUT / "config.json", config)
        save(OUT / "mapping.json", {
            **mapping, "parameters": count, "effective_parameters": count + aux.numel(), "plan_sha256": digest(LOCK),
        })
        temp = OUT / "packing.partial"
        save_file(state, temp, metadata={"format": "pt"})
        temp.replace(OUT / WORD)
    with safe_open(OUT / WORD, framework="pt") as new, safe_open(BASE / WORD, framework="pt") as old:
        identical = set(old.keys()) - changed
        if set(new.keys()) != set(old.keys()) or not all(
            torch.equal(new.get_tensor(k), old.get_tensor(k)) for k in identical
        ) or not all(torch.equal(new.get_tensor(k), state[k]) for k in changed):
            raise ValueError("A restored or preserved tensor differs from the declared state")
    verify(OUT / EXTRA, plan["aux_sha256"])
    evidence = {
        "plan_sha256": digest(LOCK), "weights": digest(OUT / WORD), "parameters": count + aux.numel(),
        "unchanged_tensors": len(identical), "restored_by_layer_1_based": {int(k) + 1: v for k, v in restored.items()},
        "config_sha256": digest(OUT / "config.json"), "map_sha256": digest(OUT / "mapping.json"),
        "training_tokens": 0, "forward_passes": 0, "backward_steps": 0,
    }
    save(RECEIPT, evidence)
    print("sealed BF16 physical checkpoint", evidence["parameters"], evidence["weights"], flush=True)


@torch.inference_mode()
def evaluate(role, device):
    plan = locked()
    tokenizer = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    if role == "teacher":
        for name, mark in plan["teacher_files"].items():
            verify(TEACHER / name, mark)
        model = load_checkpoint(TEACHER, device)
    elif role == "restored":
        evidence = read(RECEIPT)
        verify(LOCK, evidence["plan_sha256"])
        verify(OUT / WORD, evidence["weights"])
        verify(OUT / "mapping.json", evidence["map_sha256"])
        verify(OUT / "config.json", evidence["config_sha256"])
        verify(OUT / EXTRA, plan["aux_sha256"])
        model = load_parent_vocab(OUT, device)
    else:
        verify(BASE / WORD, plan["old_sha256"])
        verify(BASE / EXTRA, plan["aux_sha256"])
        model = load_parent_vocab(BASE, device)
        if role == "rank_only":
            terms = model.get_input_embeddings().tail
            number = plan["old_rank"] - plan["new_rank"]
            terms.basis = nn.Parameter(terms.basis[number:].contiguous(), requires_grad=False)
            terms.coefficients = nn.Parameter(terms.coefficients[:, number:].contiguous(), requires_grad=False)
    if sum(t.numel() for t in model.parameters()) != plan["physical"][role]:
        raise ValueError("Physical model inventory changed")
    pools = {FRESH: [
        window for row in plan["c4"]["records"] for window in wiki_windows(row["id"], row["ids"], WINDOW)
    ]}
    if role in ("restored", "rank_only"):
        for name, spec in plan["language"].items():
            pools[name] = list(sequences(Path(spec["dir"]), spec["task"], tokenizer, spec["context"]))
        for name, source in (
            ("fresh_c4", read(PRIOR.with_name("olmo3_vocab_tail_parent") / "plan.json")["fresh"]),
            ("unseen_c4", read(PRIOR_LOCK)["fresh"]),
        ):
            pools[name] = [window for row in source["records"] for window in wiki_windows(row["id"], row["ids"], WINDOW)]
    rows = {}
    with olmo_layer_rope(model):
        for name, corpus in pools.items():
            rows[name] = score_task(model, list(batches(corpus, BATCH)), CHUNK, True)
            print(role, name, len(rows[name]), flush=True)
            save(WORK / f"{role}.partial.json", {"protocol": digest(LOCK), "rows": rows})
    (WORK / f"{role}.partial.json").replace(WORK / f"{role}.json")


def report():
    plan = locked()
    scores = {}
    for role in ROLES:
        data = read(WORK / f"{role}.json")
        verify(LOCK, data["protocol"])
        scores[role] = defaultdict(list, data["rows"])
    with (PRIOR / "per_document.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["role"] in ("weighted", "teacher"):
                scores[row["role"]][row["cohort"]].append(
                    {"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row["nll"])}
                )
    summary = []
    for a, b in (("restored", "teacher"), ("restored", "weighted"), ("restored", "rank_only"),
                 ("rank_only", "weighted"), ("weighted", "teacher")):
        rng = np.random.default_rng(SEED)
        for cohort in (*PAST, FRESH):
            row, _ = result_row(cohort, a, b, scores[a][cohort], scores[b][cohort], rng, plan)
            summary.append(row)
    table(ROOT / "summary.csv", summary)
    table(ROOT / "per_document.csv", [
        {"role": role, "cohort": cohort, **row}
        for role, groups in scores.items() for cohort, rows in groups.items() for row in rows
    ])
    bounds = {r["cohort"]: r["upper"] for r in summary if r["role"] == "restored" and r["reference"] == "teacher"}
    peer = next(r["upper"] for r in summary if r["role"] == "restored" and r["reference"] == "weighted"
                and r["cohort"] == FRESH)
    decision = {
        "plan_sha256": digest(LOCK), "teacher_upper": bounds, "new_weighted_peer_upper": peer,
        "strict_pass": max(bounds.values()) <= plan["gate"]["teacher_upper"] and peer <= plan["gate"]["new_peer_upper"],
        "raw_sha256": {role: digest(WORK / f"{role}.json") for role in ROLES},
    }
    save(ROOT / "decision.json", decision)
    print(decision, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "build", "evaluate", "report"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "build":
        build()
    elif args.action == "report":
        report()
    elif args.role:
        evaluate(args.role, torch.device(args.device))
    else:
        cli.error("Evaluation requires --role")
