"""Observe relocated FFN pruning on identical Code 3.1 activation states."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_ffn_depth as sweep
from scripts import transfer_olmo31_ffn128_topology as transfer
from scripts.ifeval_run import sha
from scripts.math_code_readiness import read_json

SOURCE = transfer.REPORT.parent / "math_delta_path_qk_energy_calibration" / "protocol.json"
LOCK = sweep.REPORT / "activation_protocol.json"
OUT = sweep.REPORT / "activations.json"


def sq(value):
    return float(value.float().square().sum(dtype=torch.float64))


def summarize(documents, changes):
    result = {}
    for task in ("gsm_diag", "mbpp_diag", "all"):
        split = [x for x in documents if task == "all" or x["task"] == task]
        roles = {}
        for role, per_layer in changes.items():
            active = [i for i, n in enumerate(per_layer) if n]
            entries = [x["per_layer"][i] for x in split for i in active]
            numerators = {k: sum(x["roles"][role][k] for x in entries)
                          for k in ("exchange_activation", "post_delta", "dense_crop")}
            energy = sum(x["activation"] for x in entries)
            dense_energy = sum(x["post"] for x in entries)
            anchor_crop = sum(x["roles"][sweep.ANCHOR]["dense_crop"] for x in entries)
            roles[role] = {"exchange_activation_pct": 100 * numerators["exchange_activation"] / energy,
                           "post_delta_pct": 100 * numerators["post_delta"] / dense_energy,
                           "dense_crop_pct": 100 * numerators["dense_crop"] / dense_energy,
                           "anchor_dense_crop_pct": 100 * anchor_crop / dense_energy,
                           "exchanges": sum(per_layer), "compared_layers": active}
        result[task] = {"tokens": sum(x["tokens"] for x in split), "roles": roles}
    return result


@torch.inference_mode()
def run(device):
    plan = sweep.freeze()
    cases = read_json(SOURCE)["mechanism_only"]
    if len(cases) != 10 or sum(len(r["tokens"]) for r in cases) != 1747:
        raise ValueError("The ten frozen independent replay cases were changed")
    proof = {"files": {str(p): sha(p) for p in (SOURCE, sweep.LOCK, Path(__file__),
                                              transfer.RECEIPTS["code31"], Path("src/drydistill/olmo_rope.py"))},
             "document_ids": [r["id"] for r in cases], "positions": 1747,
             "scope": "Only diagnose on the frozen Code 3.1 states. Measure activation energy on the symmetric "
                      "mask difference and apply the native BF16 down projection and post-FFN RMS to kept coordinates. "
                      "Each layer gets its own original activation scale. No weights fitted or selected on these cases."}
    seal = transfer.budget.energy.previous.seal
    seal(LOCK, proof)
    transfer.verify_source("code31", transfer.freeze())
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    model = load_checkpoint(transfer.SOURCE["code31"], device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("The activation source is not the original dense Code 3.1")
    width = model.config.intermediate_size
    masks = {sweep.ANCHOR: plan["anchor_masks"]} | plan["candidate_masks"]
    observed, current = [], {}
    with ExitStack() as hooks, olmo_layer_rope(model):
        for i, layer in enumerate(model.model.layers):
            cuts = {role: tuple(values[i]) for role, values in masks.items()}
            selections = {}
            for cut in set(cuts.values()):
                keep = torch.ones(width, dtype=torch.bool, device=device)
                keep[list(cut)] = False
                selections[cut] = keep.nonzero().flatten()
            base = set(cuts[sweep.ANCHOR])
            exchanged = {role: torch.tensor(sorted(base ^ set(cut)), device=device, dtype=torch.long)
                         for role, cut in cuts.items()}

            def collect(module, args, output, *, index=i, norm=layer.post_feedforward_layernorm,
                        layer_cuts=cuts, keep_by_cut=selections, positions=exchanged):
                h = args[0]
                post = norm(output)
                all_branches = {cut: norm(F.linear(h.index_select(-1, keep), module.weight.index_select(1, keep)))
                                for cut, keep in keep_by_cut.items()}
                reference = all_branches[layer_cuts[sweep.ANCHOR]]
                roles = {}
                for role, cut in layer_cuts.items():
                    candidate = all_branches[cut].float()
                    roles[role] = {"exchange_activation": sq(h.index_select(-1, positions[role])),
                                   "post_delta": sq(candidate - reference.float()),
                                   "dense_crop": sq(candidate - post.float())}
                current[index] = {"activation": sq(h), "post": sq(post), "roles": roles}

            hooks.callback(layer.mlp.down_proj.register_forward_hook(collect).remove)
        for record in cases:
            current.clear()
            model.model(torch.tensor([record["tokens"]], device=device), use_cache=False)
            if len(current) != len(model.model.layers):
                raise ValueError("Dense FFN hooks did not observe every layer")
            observed.append({"id": record["id"], "task": record["task"], "tokens": len(record["tokens"]),
                             "per_layer": [current[i] for i in range(len(current))]})
            print(record["id"], record["task"], len(record["tokens"]), flush=True)
    summary = summarize(observed, plan["changes_by_layer"])
    result = {"protocol_sha256": sha(LOCK), "statistic": "Pool each numerator and denominator over the affected "
              "layers and over original token positions. Group-specific percentages have their own denominators.",
              "summary": summary, "model_forwards": len(observed), "model_backwards": 0, "per_case": observed}
    seal(OUT, result)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:4")
    run(parser.parse_args().device)
