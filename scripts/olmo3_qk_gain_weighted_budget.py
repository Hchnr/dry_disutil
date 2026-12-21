"""Build one frozen weights-only Q/K restore and score existing PG-19/C4 development."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch

from scripts import audit_olmo3_qk_weight_sensitivity as sensitivity
from scripts import olmo3_qk_readout_budget as source
from scripts import score_olmo3_qk_budget_prose as prose
from scripts.ifeval_run import sha, verify, write_json


core = source.transfer
REPORT = sensitivity.REPORT / "fixed_weight_budget"
WORK = source.WORK.with_name("physical_compression_transfer_gain_weighted")
LOCK = REPORT / "protocol.json"
ROLE = "gain_weighted_20480"
REFERENCES = ("dense_parent", "transferred_support", "kl_budget")
EXPECTED = 6_933_386_752
BUDGET = 20_480


def freeze():
    if LOCK.exists():
        plan = core.panel.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    parent = core.panel.read(core.LOCK)
    inheritance_path = core.REPORT / "transferred_support.json"
    inherited = core.panel.read(inheritance_path)
    verify(core.LOCK, inherited["protocol_sha256"])
    config_path = Path(inherited["path"]) / "config.json"
    cfg = core.panel.read(config_path)
    seed = parent["seeds"]["qk_tail"]
    if inherited["parameters"] + cfg["hidden_size"] * BUDGET != EXPECTED or seed != 61220:
        raise ValueError("Expected the physical 20,480-row equal budget and its original RMS seed")
    paths = (Path(__file__), Path(source.__file__), Path(core.__file__), core.LOCK, inheritance_path, config_path,
             Path("src/drydistill/query_compact.py"), prose.LOCK, Path(prose.__file__))
    plan = {"pins": {str(p): sha(p) for p in paths}, "compact": inherited, "dense": parent["fused"],
            "compressed_parameters": EXPECTED, "row_budget": BUDGET, "selection_seed": seed,
            "selection": "Globally rank all heads' restorable complete rotary planes by the sum of missing "
                         "row squared norms times squared RMS gains divided by restored rows. Inherit the "
                         "original cap of half omitted rows per layer and deterministic layer/head/plane ties. "
                         "Recompute RMS tail weights with the same existing fitter. No forwards, inputs or gradients.",
            "development": "Only the original already exposed matched PG-19 and difficult C4 documents. "
                           "Reuse frozen dense, inherited, and real-state KL scores on identical target IDs."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def build(plan, device):
    started = monotonic()
    compact, dense = (Path(plan[r]["path"]) for r in ("compact", "dense"))
    for name, digest in plan["compact"]["files"].items():
        verify(compact / name, digest)
    config = core.panel.read(compact / "config.json")
    heads = config["num_attention_heads"]
    with ExitStack() as stack:
        readers = core.readers(stack, dense, plan["dense"]["shards"])
        payload, inherited = source.layer_payload(readers, config, device)

    scores, costs = [], []
    for (wq, gq, wk, gk), kept in zip(payload, inherited, strict=True):
        energies = [w.double().square().sum(-1) * g.double().square()
                    for w, g in ((wq, gq), (wk, gk))]
        missing = [~m.reshape(heads, 2, -1) for m in kept]
        costs.append(sum(m.sum(1) for m in missing).cpu().numpy())
        scores.append(sum((score.reshape(heads, 2, -1) * m).sum(1)
                          for score, m in zip(energies, missing, strict=True)).cpu().numpy())
    raw, costs = np.stack(scores), np.stack(costs)
    selected = source.select(np.stack((raw, raw)), costs, BUDGET)
    for item in selected:
        del item["domain_score"]
    per_head = Counter((r["layer"], r["head"]) for r in selected)
    per_layer = [sum(r["rows"] for r in selected if r["layer"] == i) for i in range(len(inherited))]
    if sum(per_layer) != BUDGET or np.any(np.array(per_layer) > costs.sum((1, 2)) // 2):
        raise ValueError("Static allocation differs from the frozen row budget or the original layer caps")
    mask_path = REPORT / "mask.json"
    write_json(mask_path, {"protocol_sha256": sha(LOCK), "groups": selected, "rows_per_layer": per_layer,
                           "nonempty_heads": len(per_head), "planes_per_head": {f"{a}:{b}": v for (a,b),v in per_head.items()}})
    print("Frozen weight-only mask", len(selected), "planes /", sum(per_layer), "rows", flush=True)
    output_masks = source.restored_masks(inherited, selected, heads)
    received = sum(int((a & ~b).count_nonzero()) for layer, old in zip(output_masks, inherited, strict=True)
                   for a, b in zip(layer, old, strict=True))
    if received != BUDGET:
        raise ValueError("Applied mask did not restore the exact global number of rows")

    physical = load_file(compact / "model.safetensors")
    parents = [load_file(compact / name) for name in core.AUX]
    mapping = core.panel.read(compact / "mapping.json")
    changed = []
    for i, (wq, gq, wk, gk) in enumerate(payload):
        for j, (side, w, g) in enumerate((("q", wq, gq), ("k", wk, gk))):
            keep = output_masks[i][j]
            if torch.equal(keep, inherited[i][j]):
                continue
            shape = config[source.PROJECTION_CONFIGS[side]][i]
            weight, gain, coords = source.query_weights(w, g, ~keep, shape["rank"],
                                                       plan["selection_seed"] + 2*i+j, shape["diagonal"])
            prefix = f"model.layers.{i}.self_attn.{side}"
            a, b = f"{prefix}_proj.weight", f"{prefix}_norm.weight"
            physical[a], physical[b] = weight.cpu(), gain.cpu()
            config[source.PROJECTION_CONFIGS[side]][i] = shape | {"keep": coords.tolist()}
            changed.extend((a, b))
    mapping["parameters"] = sum(t.numel() for t in physical.values())
    mapping["effective_parameters"] = EXPECTED
    metadata = {"archived_calibration_tokens": 0, "selection_statistic": "missing Q/K gain-weighted row energy",
                "selected_masks_sha256": sha(mask_path), "changed_tensors": changed,
                "fit_seconds_before_export": monotonic() - started}
    with patch.multiple(core, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        core.record_package(ROLE, physical, parents, config, mapping, dense, metadata, plan)


def score(device):
    original = core.panel.read(prose.LOCK)
    spec = core.panel.read(REPORT / f"{ROLE}.json")
    verify(LOCK, spec["protocol_sha256"])
    for filename, _ in original["data"].values():
        verify(Path(filename), original["pins"][filename])
    for path in (Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py")):
        verify(path, original["pins"][str(path)])
    plan = original | {"models": original["models"] | {ROLE: spec}}
    stamp = REPORT / "development_protocol.json"
    write_json(stamp, {"original_protocol_sha256": sha(prose.LOCK), "construction_protocol_sha256": sha(LOCK),
                       "candidate_receipt_sha256": sha(REPORT / f"{ROLE}.json"), "context": plan["context"],
                       "data": plan["data"], "tokens_per_batch": plan["tokens_per_batch"],
                       "logits_chunk": plan["logits_chunk"], "draws": plan["draws"], "seed": plan["seed"]})
    with patch.multiple(prose, LOCK=stamp, REPORT=REPORT):
        prose.score(plan, ROLE, device)

    rng = np.random.default_rng(plan["seed"])
    results = {}
    for cohort in plan["data"]:
        location = REPORT / f"{ROLE}_{cohort}.json"
        candidate = core.panel.read(location)
        verify(stamp, candidate["protocol_sha256"])
        rows = sorted(candidate["records"], key=lambda r:r["id"])
        counts = np.array([r["tokens"] for r in rows])
        samples = rng.integers(0, len(rows), (plan["draws"], len(rows)))
        refs, contrast = {}, {}
        for role in REFERENCES:
            path = prose.REPORT / f"{role}_{cohort}.json"
            ref = core.panel.read(path)
            verify(prose.LOCK, ref["protocol_sha256"])
            prior = sorted(ref["records"], key=lambda r:r["id"])
            if any((a["id"],a["tokens"])!=(b["id"],b["tokens"]) for a,b in zip(rows,prior,strict=True)):
                raise ValueError("Document IDs or causal target counts changed")
            delta = np.array([a["nll"]-b["nll"] for a,b in zip(rows,prior,strict=True)])
            point = 100*np.expm1(delta.sum()/counts.sum())
            ci = 100*np.expm1(np.quantile(delta[samples].sum(1)/counts[samples].sum(1), [.025,.975]))
            contrast[role] = {"change_pct": float(point), "ci95_pct": ci.tolist()}
            refs[str(path)] = sha(path)
            print(cohort, ROLE, "relative to", role, contrast[role], flush=True)
        results[cohort] = {"documents": len(rows), "tokens": int(counts.sum()), "contrasts": contrast,
                           "candidate_score_sha256": sha(location), "baseline_scores_sha256": refs}
    write_json(REPORT / "paired.json", {"protocol_sha256": sha(stamp), "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("build", "score", "run"))
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    plan = freeze()
    with (core.panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        if args.operation in ("build", "run"):
            build(plan, device)
        if args.operation in ("score", "run"):
            score(device)
