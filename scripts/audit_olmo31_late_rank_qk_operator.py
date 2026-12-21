"""Measure early and late rotary dot-product recovery from the stored BF16 factors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file

from drydistill.query_compact import read_weights
from scripts import audit_olmo31_independent_factor_qk_operator as metric
from scripts import export_olmo31_global_independent_qk as independent
from scripts import export_olmo31_global_shared_qk as shared
from scripts import export_olmo31_lag_operator_swaps as phase
from scripts import export_olmo31_late_rank_qk_residual as late
from scripts.ifeval_run import sha, verify

REPORT = late.REPORT / "operator_audit"
LOCK, RESULT = REPORT / "protocol.json", REPORT / "comparison.json"
READ, WRITE = late.READ, late.WRITE


def freeze():
    sources = (late.local, independent, shared, late)
    models = {}
    for module in sources:
        record = READ(module.RECEIPT)
        verify(module.LOCK, record["protocol_sha256"])
        models.update(record["models"])
    if len({m["shards"][late.local.MODEL] for m in models.values()}) != 1:
        raise ValueError("Operator arms must share the exact base shard")
    plan = {
        "pins": {str(p): sha(p) for p in (Path(__file__), Path(metric.__file__), Path(phase.__file__),
                                          *(p for s in sources for p in (s.LOCK, s.RECEIPT)))},
        "models": models, "dense": READ(late.LOCK)["dense"], "first_layer_boundary": late.FIRST,
        "near_offsets_closed": list(phase.SHORT), "far_offsets_closed": list(phase.LONG),
        "scope": "Use stored BF16 coefficients and actual OLMo RoPE phases. Measure only the high-quartile "
                 "Q/K dot-product operator with independent white inputs, excluding finite activation "
                 "rounding and the dynamic RMS denominator. Split the result by fixed layer half. "
                 "No model forward or samples.",
    }
    WRITE(LOCK, plan)
    return plan


@torch.inference_mode()
def run():
    if RESULT.exists():
        verify(LOCK, READ(RESULT)["protocol_sha256"])
        return
    plan = freeze()
    models, source = plan["models"], plan["dense"]
    cfg = READ(Path(next(iter(models.values()))["path"]) / "config.json")
    checks = {(Path(m["path"]) / n, h) for m in (source, *models.values())
              for n, h in (m["shards"] | m["metadata"]).items()}
    with ThreadPoolExecutor(max_workers=5) as workers:
        list(workers.map(lambda pair: verify(*pair), checks))
    width, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    half = width // heads // 2
    planes = half // 4
    band = torch.arange(width).remainder(half) < planes
    inverse = torch.full((width,), -1, dtype=torch.long)
    inverse[band] = torch.arange(int(band.sum()))
    weights = read_weights(Path(source["path"]))
    stored = {role: load_file(Path(spec["path"]) / next(n for n in spec["shards"] if n != late.local.MODEL))
              for role, spec in models.items()}
    tables = phase.inverse_frequencies(source["path"], torch.device("cpu"))
    grams = {
        name: {tag: phase.phase_gram(f[:planes], scale, lag)
               for tag, lag in (("near", phase.SHORT), ("far", phase.LONG))}
        for name, (f, scale) in tables.items()
    }
    axes = phase.term_axes(planes, torch.device("cpu"))
    layers = []
    for i, layer in enumerate(cfg["layer_types"]):
        columns = {role: [] for role in ("dense", "action", *models)}
        normalizer = 1.
        for side, field in phase.SIDES.items():
            name = f"model.layers.{i}.self_attn.{side}"
            full = weights[name + "_proj.weight"].double()
            normalizer *= float(full.square().sum())
            gains = weights[name + "_norm.weight"]
            target = full[band] * gains[band, None].double()
            missing = band.clone()
            missing[cfg[field][i]["keep"]] = False
            reduced = target.masked_fill(missing[band, None], 0)
            columns["dense"].append(target.reshape(heads, 2 * planes, -1))
            columns["action"].append(reduced.reshape(heads, 2 * planes, -1))
            prefix = f"{i}.{side}."
            for role, t in stored.items():
                ids = t[prefix + "rows"]
                if not ids.equal(missing.nonzero(as_tuple=True)[0]) or not t[prefix + "gains"].equal(gains[ids]):
                    raise ValueError(f"Restored slots or gains do not match for {i}/{role}/{side}")
                basis = t.get(f"{i}.basis")
                if basis is None:
                    basis = t[prefix + "basis"]
                restoration = (t[prefix + "coefficients"].double() @ basis.double()) * gains[ids, None].double()
                decoded = reduced.index_copy(0, inverse[ids], restoration)
                columns[role].append(decoded.reshape(heads, 2 * planes, -1))
        result = {role: {k: metric.mode_stats(columns["dense"], columns[role], axes, gram, normalizer)
                         for k, gram in grams[layer].items()} for role in ("action", *models)}
        layers.append({"layer": i, "attention": layer, "metrics": result})
        print("operator layer", i, flush=True)
    aggregate = {}
    split = plan["first_layer_boundary"]
    for name, items in (("all", layers), ("early", layers[:split]), ("late", layers[split:])):
        aggregate[name] = {}
        for lag in ("near", "far"):
            totals = {r: sum(layer["metrics"][r][lag][1] for layer in items) for r in ("action", *models)}
            aggregate[name][lag] = {r: 100 * (1 - val / totals["action"]) for r, val in totals.items()}
    WRITE(RESULT, {"protocol_sha256": sha(LOCK), "layers": layers, "action_error_removed_pct": aggregate})
    print(RESULT, sha(RESULT), aggregate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run()
