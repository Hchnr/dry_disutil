"""Match the exact gate/up input-cut budget while spreading the cuts across depth."""

import argparse
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_ffn_input_transport as transport
import torch
from tokenizers import Tokenizer

base = transport.base
REPORT = transport.REPORT / "balanced_depth"
OUT = transport.OUT / "balanced_depth"
BASE_BLOCKS, MAX_BLOCKS = 2, 3


def third_blocks(weights, scores, budget):
    """Choose equal-sized channel blocks with exactly the requested parameter total."""
    best = {0: (0.0, ())}
    for layer, weight in weights.items():
        pending = {}
        for paid, (cost, chosen) in best.items():
            total = paid + weight
            if total > budget:
                continue
            trial = (cost + scores[layer], (*chosen, layer))
            earlier = pending.get(total, best.get(total, (float("inf"), ())))
            if trial < earlier:
                pending[total] = trial
        best.update(pending)
    if budget not in best:
        raise ValueError("No depth-balanced allocation exactly matches the same physical parameter count")
    return best[budget][1]


def freeze(devices):
    parent_lock = transport.REPORT / "protocol.json"
    construction = transport.REPORT / "construction.json"
    old = base.release.read(construction)
    pinned = base.release.read(parent_lock)
    paths = (Path(__file__), Path(transport.__file__), parent_lock, construction)
    hashes = {str(path): base.sha256(path) for path in paths}
    if (hashes[str(parent_lock)] != old["protocol_sha256"] or
            hashes[str(Path(transport.__file__))] != pinned["source_sha256"][str(Path(transport.__file__))]):
        raise ValueError("The actual shallow replacement reference changed")
    plan = {"source_sha256": hashes, "devices": list(map(str, devices)), "split": pinned["split"],
            "parameters": old["parameters"], "removed_from_parent": old["removed_from_parent"],
            "base_blocks_per_local_layer": BASE_BLOCKS, "max_blocks_per_local_layer": MAX_BLOCKS,
            "selection": "Reuse the original calibration and per-layer coordinate rank. Give each local layer "
                         "exactly 32 removals first. Spending one more 16-input block per chosen layer must exactly "
                         "match the total real parameter count. Minimize relative marginal risk divided by the mean "
                         "of the first two blocks within the same layer, with layer index as the deterministic tie "
                         "break. No development scores are read by the constructor.",
            "evaluation": "Same two physical variants, same frozen development and holdout gates as the original "
                          "run, no extra train positions, and the original independent branch probes."}
    target = REPORT / "protocol.json"
    if target.exists() and base.release.read(target) != plan:
        raise ValueError("The depth-balanced experiment is already frozen")
    if not target.exists():
        base.save(target, plan)
    return pinned, plan


@torch.inference_mode()
def run(devices):
    original, plan = freeze(devices)
    parent = base.release.read(base.REPORT / "protocol.json")
    tokenizer = Tokenizer.from_file(str(base.release.DEFAULT_PACKAGE / "tokenizer.json"))
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    model = base.release.load_standalone(base.release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    begin = monotonic()
    book = REPORT / "construction.json"
    with base.olmo_layer_rope(model), patch.object(base, "REPORT", REPORT), patch.object(transport, "OUT", OUT):
        if not book.exists():
            captured = transport.collect_inputs(model, parent["local_zero_based_layers"], original)
            count_fit = len(original["fit_windows"])
            fits = {i: transport.fit_layer(model.model.layers[i].mlp, r[:count_fit]) for i, r in captured.items()}
            unit = 2 * transport.BLOCK * 16
            weights = {i: model.model.layers[i].mlp.gate_proj.out_features // 16 for i in fits}
            if any(w * 16 != model.model.layers[i].mlp.gate_proj.out_features for i, w in weights.items()):
                raise ValueError("The true channel prices are incompatible with the integer budget unit")
            extra = plan["removed_from_parent"] - sum(weights.values()) * BASE_BLOCKS * unit
            if extra % unit:
                raise ValueError("The original physical budget is not a whole block")
            low, high = BASE_BLOCKS * transport.BLOCK, MAX_BLOCKS * transport.BLOCK
            costs = {i: float(risk[low:high].mean() / risk[:low].mean().clamp_min(1e-20))
                     for i, (_, _, _, risk) in fits.items()}
            optional = set(third_blocks(weights, costs, extra // unit))
            allocation = {i: high if i in optional else low for i in weights}
            layers = transport.export(model, captured, fits, allocation, count_fit)
            if sum(row["saved_parameters"] for row in layers.values()) != plan["removed_from_parent"]:
                raise ValueError("The materialized depth control did not pay the exact budget")
            base.save(book, {"parameters": plan["parameters"], "removed_from_parent": plan["removed_from_parent"],
                             "layers": layers, "third_blocks": sorted(optional), "unit_costs": costs,
                             "construction_seconds": monotonic() - begin,
                             "protocol_sha256": base.sha256(REPORT / "protocol.json")})
        weight = base.release.read(book)
        if weight["protocol_sha256"] != base.sha256(REPORT / "protocol.json"):
            raise ValueError("The balanced ticket's weights have a different protocol")
        result = {}
        for role in transport.ROLES:
            with transport.installed(model, weight["layers"], role, plan["parameters"]):
                dev = base.evaluate(model, tokenizer, parent, role, "development")
                hold = (base.evaluate(model, tokenizer, parent, role, "holdout")
                        if all(row["passes_2pct"] for row in dev.values()) else None)
            result[role] = {"development": dev, "holdout": hold,
                            "passes": hold is not None and all(row["passes_2pct"] for row in hold.values())}
            base.save(REPORT / "result.json", {"roles": result, "construction_sha256": base.sha256(book),
                                                "protocol_sha256": weight["protocol_sha256"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, default=("cuda:3", "cuda:7"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(device) for device in args.devices])
