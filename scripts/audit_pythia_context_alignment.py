"""Audit cross-seed FFN alignment from matched, model-generated token transitions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer

from drydistill import independent
from scripts import audit_pythia_vocabulary_alignment as lexical
from scripts import probe_pythia_output_transfer as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = lexical.REPORT / "context_transitions"
LOCK = REPORT / "protocol.json"
MAPS = REPORT / "maps.json"
SCORES = REPORT / "scores.json"
CORPORA = {
    "pg19": Path("data/pg19/wiki_pg19_test.jsonl"),
    "c4": Path("data/olmo3_reserved_c4_hosts/wiki_c4_confirmation.jsonl"),
}
SEED = 202612191221
PRIMARY_LAYER = 5
PRIMARY = "consensus_delta"
CONTROLS = ("scrambled_delta", "bare", "singleton")


def freeze():
    if LOCK.exists():
        p = read_json(LOCK)
        for name, digest in p["sources"].items():
            verify(Path(name), digest)
        return p
    baseline = lexical.freeze()
    old_docs = prior.freeze()["tasks"]
    models = independent.PAIRS["weight"]
    root = Path("data/models")
    tokenizer_name = root / models[0] / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_name))
    queries = baseline["lexical_fit_ids"]
    untouched = np.setdiff1d(np.arange(256, 32768), queries + baseline["lexical_holdout_ids"])
    contexts = np.random.default_rng(SEED).choice(untouched, len(queries), replace=False).tolist()
    evaluation = {}
    for domain, path in CORPORA.items():
        blocked = {row["id"] for row in old_docs[domain]}
        cases = []
        for row in map(json.loads, path.read_text().splitlines()):
            if row["id"] in blocked:
                continue
            ids = tokenizer.encode(row["text"], add_special_tokens=False).ids[:128]
            if len(ids) == 128:
                cases.append({"id": row["id"], "tokens": ids})
        cases.sort(key=lambda row: sha256(f"{SEED}/{domain}/{row['id']}".encode()).digest())
        evaluation[domain] = cases[:32]
        if len(evaluation[domain]) != 32 or len({tuple(row["tokens"]) for row in evaluation[domain]}) != 32:
            raise ValueError(f"Insufficient distinct evaluation documents for {domain}")
    paths = (Path(__file__), lexical.LOCK, prior.LOCK, Path(lexical.__file__), Path(independent.__file__),
             *CORPORA.values(), *(root / name / f for name in models for f in
                                  ("source.json", "tokenizer.json", "config.json", "checkpoint-manifest.json")))
    p = {"sources": {str(x): sha(x) for x in paths}, "models": models, "targets": queries, "prefixes": contexts,
         "evaluation": evaluation, "seed": SEED, "primary_layer_zero_based": PRIMARY_LAYER,
         "qualified_mean_gap": 0.02, "bootstrap_rounds": 10000, "controls": list(CONTROLS),
         "construction": "With no external examples, score native one-token next-token log probabilities in each seed. "
                         "Center and standardize each target column across possible predecessors. Solve the assignment "
                         "maximizing the smaller standardized score between the two teachers. The control permutes "
                         "the same predecessors, with exact predecessor and target marginals. Subtract the same "
                         "token's singleton activation from the activation after each two-token prefix. Solve the "
                         "channel assignment using these responses and the unchanged vocabulary readout signature. "
                         "Also compare singleton plus readout and original bare embedding plus readout.",
         "qualification": "The average per-document median across-channel Pearson correlation of context-aligned "
                          "layer 6 must exceed all three controls by at least 0.02 in each held-out domain, with "
                          "paired 95% lower bounds greater than 0. Source checkpoints are frozen. The primary gate "
                          "only concerns correspondence, and effect on an actual physical student must be tested separately."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def capture(model, sequences, last=False, logits_ids=None):
    traces = {layer: [] for layer in lexical.LAYERS}
    hooks = []
    for layer in lexical.LAYERS:
        def track(_, inputs, index=layer):
            activation = inputs[0]
            traces[index].append((activation[:, -1] if last else activation).detach().clone())

        down = model.gpt_neox.layers[layer].mlp.dense_4h_to_h
        hooks.append(down.register_forward_pre_hook(track))
    probabilities = []
    try:
        for batch in sequences.split(64 if last else 4):
            if logits_ids is None:
                model.gpt_neox(input_ids=batch, use_cache=False)
            else:
                logits = model(input_ids=batch, use_cache=False).logits[:, -1]
                probabilities.append(logits[:, logits_ids] - logits.logsumexp(dim=-1, keepdim=True))
    finally:
        for hook in hooks:
            hook.remove()
    return {layer: torch.cat(parts) for layer, parts in traces.items()}, (
        torch.cat(probabilities) if probabilities else None)


def columns_standardized(matrix):
    return (matrix - matrix.mean(0)) / matrix.std(0, unbiased=False).clamp_min(1e-6)


def transitions(left, right, seed):
    overlap = torch.minimum(columns_standardized(left), columns_standardized(right))
    targets, chosen = linear_sum_assignment(overlap.T.numpy(), maximize=True)
    if not np.array_equal(targets, np.arange(overlap.shape[1])):
        raise ValueError("The model-consensus predecessor assignment is not complete")
    assigned = torch.as_tensor(chosen)
    order = torch.randperm(len(assigned), generator=torch.Generator().manual_seed(seed))
    shuffled = assigned[order]
    if not torch.equal(shuffled.sort().values, assigned.sort().values):
        raise ValueError("The scrambled predecessor marginal changed")
    points = torch.arange(len(assigned))
    audit = {"changed_pairs": int((assigned != shuffled).sum()),
             "mean_native_log_probability": [{name: float(values[indices, points].mean())
                  for name, indices in (("consensus", assigned), ("scrambled", shuffled))}
                  for values in (left, right)]}
    return assigned, shuffled, audit


@torch.inference_mode()
def build(p, models):
    target, prefixes = (torch.tensor(p[key]) for key in ("targets", "prefixes"))
    native = [capture(model, prefixes[:, None], last=True, logits_ids=target)[1] for model in models]
    paired, random, audit = transitions(*native, p["seed"])
    signatures = []
    for model in models:
        bare, alone, pair, shuffle = {}, capture(model, target[:, None], last=True)[0], {}, {}
        for label, indices in ((pair, paired), (shuffle, random)):
            label.update(capture(model, torch.stack((prefixes[indices], target), dim=1), last=True)[0])
        for layer in lexical.LAYERS:
            bare[layer] = lexical.dictionary(model, model.gpt_neox.layers[layer], target)
        signatures.append({layer: {
            "bare": lexical.joint(bare[layer]),
            "singleton": lexical.joint((lexical.unit_rows(alone[layer].T), bare[layer][1])),
            PRIMARY: lexical.joint((lexical.unit_rows((pair[layer] - alone[layer]).T), bare[layer][1])),
            "scrambled_delta": lexical.joint((lexical.unit_rows((shuffle[layer] - alone[layer]).T), bare[layer][1])),
        } for layer in lexical.LAYERS})
    left, right = signatures
    mappings = {str(layer): {role: lexical.align(left[layer][role], right[layer][role]).tolist()
                            for role in (PRIMARY, *CONTROLS)} for layer in lexical.LAYERS}
    write_json(MAPS, {"protocol_sha256": sha(LOCK), "channel_assignment": mappings,
                      "chosen_prefix_ids": prefixes[paired].tolist(), "control_prefix_ids": prefixes[random].tolist(),
                      "positions_per_model": {"prefix_scores": len(prefixes), "singleton": len(target),
                                              "two_token_consensus": 2 * len(target),
                                              "two_token_control": 2 * len(target)}, "pairing": audit})
    print("maps sealed", sha(MAPS), audit, flush=True)


def doc_score(left, right, assignment):
    a, b = (value.permute(0, 2, 1) for value in (left, right[:, :, assignment]))
    a, b = (torch.nn.functional.normalize(value - value.mean(-1, keepdim=True), dim=-1) for value in (a, b))
    return (a * b).sum(-1).median(dim=1).values.double().numpy()


def summarize(p, cases, samples, mapping):
    bootstrap = np.random.default_rng(p["seed"]).integers(len(cases), size=(p["bootstrap_rounds"], len(cases)))
    out = {}
    for layer in lexical.LAYERS:
        a, b = (data[layer] for data in samples)
        scores = {role: doc_score(a, b, torch.as_tensor(index)) for role, index in mapping[str(layer)].items()}
        scores["identity"] = doc_score(a, b, torch.arange(a.shape[-1]))
        primary_score = scores[PRIMARY]
        gap = {}
        for role in CONTROLS:
            delta = primary_score - scores[role]
            gap[role] = {"mean": float(delta.mean()),
                         "paired95": np.quantile(delta[bootstrap].mean(1), (.025, .975)).tolist()}
        out[layer + 1] = {"average_document_median": {role: float(x.mean()) for role, x in scores.items()},
                          "prospective_vs_controls": gap, "documents": {case["id"]: {
                              role: float(x[i]) for role, x in scores.items()} for i, case in enumerate(cases)}}
    return out


@torch.inference_mode()
def run():
    p = freeze()
    if SCORES.exists():
        previous = read_json(SCORES)
        verify(LOCK, previous["protocol_sha256"])
        verify(MAPS, previous["maps_sha256"])
        return
    start = monotonic()
    models = []
    for name in p["models"]:
        path = Path("data/models") / name
        verify(path / "pytorch_model.bin", independent.FINAL_SHA256[name])
        models.append(independent.load_model(path))
    if not MAPS.exists():
        build(p, models)
    maps = read_json(MAPS)
    verify(LOCK, maps["protocol_sha256"])
    result = {}
    for domain, cases in p["evaluation"].items():
        tokens = torch.tensor([x["tokens"] for x in cases])
        result[domain] = summarize(p, cases, [capture(m, tokens)[0] for m in models], maps["channel_assignment"])
        print(domain, result[domain][PRIMARY_LAYER + 1]["prospective_vs_controls"], flush=True)
    passed = all(item["mean"] >= p["qualified_mean_gap"] and item["paired95"][0] > 0
                 for domain in result.values() for item in domain[PRIMARY_LAYER + 1]["prospective_vs_controls"].values())
    write_json(SCORES, {"protocol_sha256": sha(LOCK), "maps_sha256": sha(MAPS), "seconds": monotonic() - start,
                        "cross_seed_middle_layer_correspondence_qualified": passed, "datasets": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    if parser.parse_args().stage == "freeze":
        freeze()
        print(sha(LOCK), flush=True)
    else:
        run()
