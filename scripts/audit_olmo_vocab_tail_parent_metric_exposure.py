"""Relate paired document loss to frozen, input-only embedding error measures."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import torch
from eval_olmo_vocab_tail_attention_metric import first_block_metrics
from eval_olmo_vocab_tail_parent import ATTENTION, WINDOW
from eval_olmo_vocab_tail_parent import ROOT as PARENT
from eval_olmo_vocab_tail_parent_metric import LOCK, ROOT, SOURCE, TARGET, locked
from eval_olmo_vocab_tail_radius import ANCHOR, BASIS, COEFFICIENTS, WORD
from eval_olmo_vocab_tail_sides import read, verify
from safetensors import safe_open
from safetensors.torch import load_file
from scipy.stats import spearmanr
from tokenizers import Tokenizer
from torch.nn.functional import linear

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import sequences, wiki_windows

RAW = ROOT / "per_document.csv"
RECEIPT = ROOT / "construction.json"


@torch.inference_mode()
def error_reductions(plan, device):
    build = read(RECEIPT)
    verify(LOCK, build["plan_sha256"])
    verify(SOURCE / WORD, plan["parent"][WORD])
    verify(TARGET / WORD, build["checkpoint_sha256"])
    verify(ANCHOR / WORD, plan["anchor"])
    tensor_keys = (
        "model.layers.0.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.post_attention_layernorm.weight",
    )
    with safe_open(SOURCE / WORD, framework="pt") as file:
        first_block = {k: file.get_tensor(k) for k in tensor_keys}
        embedding = file.get_tensor("model.embed_tokens.weight")
    metrics = first_block_metrics(first_block, read(ANCHOR / "config.json"), device)
    weights = plan["metric"]
    metrics["weighted"] = (
        weights["identity"] * torch.eye(embedding.shape[1], device=device)
        + weights["retained_weighted_query"] * metrics["q"]
        + weights["retained_weighted_key"] * metrics["k"]
        + weights["independent_head_value_output"] * metrics["ov"]
    )
    extra = SOURCE / "embedding_parent.safetensors"
    verify(extra, plan["parent"][extra.name])
    parts = load_file(extra, device=str(device))
    addend = embedding.to(device)[parts["parents"]].float() * parts["gain"][:, None].float()
    with safe_open(ANCHOR / WORD, framework="pt") as file:
        exact = file.get_tensor("model.embed_tokens.weight")[plan["selected_ids"]].to(device).float()
    rows = {}
    for role, path in (("parent", SOURCE), ("weighted", TARGET)):
        with safe_open(path / WORD, framework="pt") as file:
            factors = file.get_tensor(COEFFICIENTS).to(device)
            basis = file.get_tensor(BASIS).to(device)
        approximation = (linear(factors, basis.T).float() + addend).to(torch.bfloat16)
        delta = exact - approximation.float()
        rows[role] = {"euclidean": delta.square().sum(1).double().cpu()}
        for name, metric in metrics.items():
            rows[role][name] = ((delta @ metric) * delta).sum(1).double().cpu()
    return {
        name: dict(zip(plan["selected_ids"], (rows["parent"][name] - rows["weighted"][name]).tolist(), strict=True))
        for name in rows["parent"]
    }


def score(device):
    plan = locked()
    old = read(PARENT / "plan.json")
    predictor = error_reductions(plan, device)
    with RAW.open() as stream:
        scores = {(r["role"], r["cohort"], r["id"]): (int(r["tokens"]), float(r["nll"])) for r in csv.DictReader(stream)}
    token = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    groups = {
        name: sequences(Path(spec["dir"]), spec["task"], token, spec["context"])
        for name, spec in plan["language"].items()
    }
    for name, spec in (("fresh_c4", old["fresh"]), ("unseen_c4", plan["fresh"])):
        groups[name] = [
            sequence for row in spec["records"] for sequence in wiki_windows(row["id"], row["ids"], WINDOW)
        ]
    results = {}
    for cohort, windows in groups.items():
        counts = {}
        for window in windows:
            counts.setdefault(window.item, Counter()).update(window.ids)
        actual = []
        samples = {name: [] for name in (*predictor, "exposure")}
        for item, counter in counts.items():
            n, nll = scores["parent", cohort, item]
            m, weighted = scores["weighted", cohort, item]
            if n != m or n != counter.total():
                raise ValueError("Exposure and scored document lengths disagree")
            actual.append((nll - weighted) / n)
            for name, recovery in predictor.items():
                samples[name].append(sum(number * recovery.get(id_, 0) for id_, number in counter.items()) / n)
            samples["exposure"].append(sum(number for id_, number in counter.items() if id_ in predictor["q"]) / n)
        results[cohort] = {
            name: float(spearmanr(values, actual).statistic)
            for name, values in samples.items()
        }
    result = {
        "spearman_with_per_position_nll_improvement": results,
        "cohort_sizes": {name: len({r[-1] for r in scores if r[1] == name}) for name in groups},
        "definition": "Predicted improvement is the sum of per-token decreases in actual BF16 reconstruction "
                      "energy over scored input positions, divided by the number of positions in a document. "
                      "Exposure is the number of replaced input positions divided by the same length.",
        "pins": {str(p): sha256(p) for p in (LOCK, RECEIPT, RAW, ATTENTION / "plan.json", Path(__file__))},
    }
    save(ROOT / "input_error_correlations.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    score(torch.device(args.device))
