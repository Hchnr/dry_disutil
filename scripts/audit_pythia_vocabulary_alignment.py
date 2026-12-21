"""Match FFN channels through shared vocabulary coordinates and test real activations."""

import argparse
import hashlib
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from drydistill import independent
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json

REPORT = Path("reports/weight_statistics/pythia_vocabulary_alignment")
LOCK = REPORT / "protocol.json"
RESULT = REPORT / "scores.json"
CONFIG = Path("configs/stats.json")
LAYERS = (0, 5, 11)
SEED = 2026121902


def freeze():
    if LOCK.exists():
        plan = read_json(LOCK)
        for file, digest in plan["sources"].items():
            verify(Path(file), digest)
        return plan
    cfg = read_json(CONFIG)
    roots = [Path("data/models") / name for pair in independent.PAIRS.values() for name in pair]
    files = (Path(__file__), CONFIG, Path(independent.__file__), Path(cfg["probes"]),
             *(folder / "source.json" for folder in roots), *(folder / "tokenizer.json" for folder in roots))
    tags = np.random.default_rng(SEED).permutation(np.arange(256, 32768))[:2048]
    plan = {"sources": {str(p): sha(p) for p in files}, "pairs": independent.PAIRS, "layers_zero_based": LAYERS,
            "lexical_fit_ids": tags[:1024].tolist(), "lexical_holdout_ids": tags[1024:].tolist(),
            "rules": "Represent MLP up as GELU on bare shared token embeddings through model-specific pre-MLP norm; "
                     "represent down as vocabulary readout of each down column. Maximize the total positive cosine "
                     "similarity with one-to-one assignment. Fit on disjoint vocabulary IDs only; positions used in "
                     "real text are audit, except for the separately labeled supervised activation reference.",
            "metrics": "Look for repeatable matched channel correlation on the existing replication documents, "
                       "and compare to raw channel ID, fixed shuffle, raw projection, up-only and activation discovery controls. "
                       "Report whether activity matches are shared across depth and initialization."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def unit_rows(matrix):
    x = matrix.float()
    return F.normalize(x - x.mean(dim=1, keepdim=True), dim=1)


def dictionary(model, model_layer, ids):
    x = model.gpt_neox.embed_in.weight[ids]
    x = model_layer.post_attention_layernorm(x)
    a = model_layer.mlp.act(model_layer.mlp.dense_h_to_4h(x)).T
    b = model_layer.mlp.dense_4h_to_h.weight.T @ model.embed_out.weight[ids].T
    return unit_rows(a), unit_rows(b)


def align(a, b):
    rows, assigned = linear_sum_assignment((a @ b.T).numpy(), maximize=True)
    if not np.array_equal(rows, np.arange(a.shape[0])):
        raise ValueError("Expected complete and ordered assignment")
    return torch.as_tensor(assigned)


@torch.inference_mode()
def measure_model(name, ids, plan):
    model = independent.load_model(Path("data/models") / name)
    lexical, collected = {}, {layer: [] for layer in LAYERS}
    hooks = []
    for layer in LAYERS:
        block = model.gpt_neox.layers[layer]
        fingerprints = [dictionary(model, block, torch.tensor(plan[f"lexical_{split}_ids"]))
                        for split in ("fit", "holdout")]
        raw = (unit_rows(block.mlp.dense_h_to_4h.weight), unit_rows(block.mlp.dense_4h_to_h.weight.T))
        lexical[layer] = (*fingerprints, raw)

        def track(_, inputs, index=layer):
            collected[index].append(inputs[0].detach().clone())

        hooks.append(block.mlp.dense_4h_to_h.register_forward_pre_hook(track))
    for batch in ids.split(4):
        model.gpt_neox(input_ids=batch, use_cache=False)
    for hook in hooks:
        hook.remove()
    return lexical, {layer: torch.cat(x) for layer, x in collected.items()}


def capture_split(matrix, groups, subset):
    docs = [i for key, idx in groups.items() if key.endswith(f"_{subset}") for i in idx]
    return unit_rows(matrix[docs].flatten(0, 1).T)


def summarize(corr, chosen=None):
    if chosen is not None:
        corr = corr[chosen]
    return {"mean": float(corr.mean()), "median": float(corr.median()),
            "p90": float(torch.quantile(corr, 0.9)), "positive_over_point_25": int((corr > 0.25).sum())}


def joint(x):
    return torch.cat(x, dim=1) * (2 ** -0.5)


def compare_layer(a, b, layer, groups):
    (a_fit, a_hold, a_raw), (b_fit, b_hold, b_raw) = a[0][layer], b[0][layer]
    activation_a, activation_b = a[1][layer], b[1][layer]
    width = activation_a.shape[-1]
    assigned = {"identity": torch.arange(width), "shuffle": torch.randperm(width, generator=torch.Generator().manual_seed(SEED + layer)),
                "weight_raw": align(joint(a_raw), joint(b_raw)),
                "weight_up_only": align(a_fit[0], b_fit[0]), "weight_lexical_joint": align(joint(a_fit), joint(b_fit)),
                "activation_discovery": align(capture_split(activation_a, groups, "discovery"),
                                              capture_split(activation_b, groups, "discovery"))}
    a_check = {k: unit_rows(activation_a[v].flatten(0, 1).T) for k, v in groups.items() if k.endswith("_replication")}
    b_check = {k: unit_rows(activation_b[v].flatten(0, 1).T) for k, v in groups.items() if k.endswith("_replication")}
    samples = {}
    for role, mapping in assigned.items():
        score = (joint(a_fit) * joint(b_fit)[mapping]).sum(1)
        upper = score.topk(width // 10).indices
        subset = {k: (v * b_check[k][mapping]).sum(1) for k, v in a_check.items()}
        samples[role] = {"fit_fingerprints": summarize(score),
                         "holdout_input": summarize((a_hold[0] * b_hold[0][mapping]).sum(1)),
                         "holdout_output": summarize((a_hold[1] * b_hold[1][mapping]).sum(1)),
                         "replication": {k: summarize(v) for k, v in subset.items()},
                         "replication_top_tenth_by_fit_fingerprint": {k: summarize(v, upper) for k, v in subset.items()},
                         "same_as_identity": int((mapping == assigned["identity"]).sum()),
                         "same_as_activation_discovery": int((mapping == assigned["activation_discovery"]).sum())}
    return samples, {role: indices.tolist() for role, indices in assigned.items()}


def run():
    plan = freeze()
    if RESULT.exists():
        verify(LOCK, read_json(RESULT)["protocol_sha256"])
        return
    start = monotonic()
    ids, groups, info = independent.read_inputs(read_json(CONFIG))
    output, maps = {}, {}
    for family, pair in plan["pairs"].items():
        a, b = (measure_model(name, ids, plan) for name in pair)
        output[family], maps[family] = {}, {}
        for index in plan["layers_zero_based"]:
            s, m = compare_layer(a, b, index, groups)
            output[family][index + 1] = s
            maps[family][index + 1] = m
            print(family, index + 1, {k: round(v["median"], 4) for k, v in s["weight_lexical_joint"]["replication"].items()}, flush=True)
    write_json(REPORT / "maps.json", maps)
    write_json(RESULT, {"protocol_sha256": sha(LOCK), "map_sha256": sha(REPORT / "maps.json"),
                        "inputs": info, "mapping_fit_tokens": 0, "audit_positions_per_model": ids.numel(),
                        "lexical_id_intersection": len(set(plan["lexical_fit_ids"]) & set(plan["lexical_holdout_ids"])),
                        "seconds": monotonic()-start, "scores": output})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(hashlib.sha256(LOCK.read_bytes()).hexdigest())
    else:
        run()
