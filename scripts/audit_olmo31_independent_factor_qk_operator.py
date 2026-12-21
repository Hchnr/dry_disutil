"""Audit the restored high-band RoPE bilinear operators of two BF16 factor artifacts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors.torch import load_file

from drydistill.olmo_independent_qk_residual import FACTOR_FILE as INDEPENDENT
from drydistill.olmo_shared_qk_residual import FACTOR_FILE as SHARED
from drydistill.query_compact import read_weights
from scripts import export_olmo31_global_independent_qk as model
from scripts import export_olmo31_lag_operator_swaps as phase
from scripts.ifeval_run import sha, verify

REPORT = model.REPORT / "operator_audit"
LOCK, RESULT = REPORT / "protocol.json", REPORT / "comparison.json"
READ, WRITE = model.READ, model.WRITE


def freeze():
    target = READ(model.RECEIPT)
    verify(model.LOCK, target["protocol_sha256"])
    protocol = READ(model.LOCK)
    proofs = {"shared": protocol["same_base"], "independent": target["models"][model.ROLE]}
    plan = {
        "pins": {str(p): sha(p) for p in (
            Path(__file__), Path(phase.__file__), model.LOCK, model.RECEIPT, model.local.RECEIPT)},
        "models": proofs, "dense": protocol["dense"],
        "near_offsets_closed": list(phase.SHORT), "far_offsets_closed": list(phase.LONG),
        "scope": "Evaluate the high-quartile contribution to the pre-RMS-adjustment Q/K bilinear "
                 "operator using the actual OLMo rotary tables and BF16-stored factors. Each decoded "
                 "factor matrix is the float product of the stored BF16 matrices. Treat Q/K inputs "
                 "as independent white vectors. Use archived compact omission masks; retained rows "
                 "and residues share the original per-output gains. Ignore RMS denominators, finite "
                 "activation rounding, and all other frequency bands. No model forward or text.",
    }
    WRITE(LOCK, plan)
    return plan


def operator_inner(a, b, axes, gram):
    """Compute a bilinear Frobenius inner product without building input-square matrices."""
    products = []
    for left, right, idx in zip(a, b, axes, strict=True):
        rows = left @ right.mT
        products.append(rows[:, idx[:, None], idx])
    return torch.einsum("hij,hij,ij->h", products[0], products[1], gram)


def mode_stats(reference, test, axes, gram, normalizer):
    full = operator_inner(reference, reference, axes, gram)
    approx = operator_inner(test, test, axes, gram)
    cross = operator_inner(reference, test, axes, gram)
    error = full + approx - 2 * cross
    if (error < -1e-11).any():
        raise ValueError("A squared operator residual is negative outside numerical precision")
    return [float(x.sum() / normalizer) for x in (full, error.clamp_min(0), approx, cross)]


@torch.inference_mode()
def run():
    plan = freeze()
    inputs = [plan["dense"], *plan["models"].values()]
    weights = [(Path(m["path"]) / n, h) for m in inputs for n, h in (m["shards"] | m["metadata"]).items()]
    with ThreadPoolExecutor(max_workers=5) as threads:
        list(threads.map(lambda pair: verify(*pair), weights))
    cfg = READ(Path(plan["models"]["shared"]["path"]) / "config.json")
    hidden, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    half = hidden // heads // 2
    planes = half // 4
    band = torch.arange(hidden).remainder(half) < planes
    inverse = torch.full((hidden,), -1, dtype=torch.long)
    inverse[band] = torch.arange(int(band.sum()))
    dense = read_weights(Path(plan["dense"]["path"]))
    stored = {role: load_file(Path(plan["models"][role]["path"]) / f)
              for role, f in (("shared", SHARED), ("independent", INDEPENDENT))}
    tables = phase.inverse_frequencies(plan["dense"]["path"], torch.device("cpu"))
    phase_grams = {
        name: {k: phase.phase_gram(f[:planes], s, offsets)
               for k, offsets in (("near", phase.SHORT), ("far", phase.LONG))}
        for name, (f, s) in tables.items()
    }
    axes = phase.term_axes(planes, torch.device("cpu"))
    results = []
    for i, layer in enumerate(cfg["layer_types"]):
        all_rows = {k: [] for k in ("dense", "action", *stored)}
        scale = 1.
        for side, field in phase.SIDES.items():
            key = f"model.layers.{i}.self_attn.{side}"
            full = dense[key + "_proj.weight"].double()
            scale *= float(full.square().sum())
            gains = dense[key + "_norm.weight"]
            target = full[band] * gains[band, None].double()
            missing = band.clone()
            missing[cfg[field][i]["keep"]] = False
            compact = target.masked_fill(missing[band, None], 0)
            all_rows["dense"].append(target.reshape(heads, 2 * planes, -1))
            all_rows["action"].append(compact.reshape(heads, 2 * planes, -1))
            stem = f"{i}.{side}."
            for role, t in stored.items():
                ids = t[stem + "rows"]
                if not ids.equal(missing.nonzero(as_tuple=True)[0]) or not t[stem + "gains"].equal(gains[ids]):
                    raise ValueError("Factor artifact differs from the declared omitted rows or gains")
                basis = t[f"{i}.basis" if role == "shared" else stem + "basis"]
                approx = (t[stem + "coefficients"].double() @ basis.double()) * gains[ids, None].double()
                corrected = compact.index_copy(0, inverse[ids], approx)
                all_rows[role].append(corrected.reshape(heads, 2 * planes, -1))
        metrics = {role: {lag: mode_stats(all_rows["dense"], all_rows[role], axes, gram, scale)
                          for lag, gram in phase_grams[layer].items()}
                   for role in ("action", *stored)}
        results.append({"layer": i, "kind": layer, "metrics": metrics})
        print("layer", i, flush=True)
    aggregate = {}
    for group in ("all", *tables):
        selected = [entry for entry in results if group in ("all", entry["kind"])]
        aggregate[group] = {}
        for lag in ("near", "far"):
            m = {role: [sum(e["metrics"][role][lag][j] for e in selected) for j in range(4)]
                 for role in ("action", *stored)}
            baseline = m["action"][1]
            aggregate[group][lag] = {
                role: {"residual_fraction_of_dense_high_band_pct": 100 * x[1] / x[0],
                       "action_error_removed_pct": 100 * (1 - x[1] / baseline)}
                for role, x in m.items()
            }
    result = {"protocol_sha256": sha(LOCK), "metric_order": ["dense", "difference", "approximation", "inner_product"],
              "layers": results, "aggregate": aggregate}
    WRITE(RESULT, result)
    print(RESULT, sha(RESULT), aggregate, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threads", type=int, default=8)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    run()
