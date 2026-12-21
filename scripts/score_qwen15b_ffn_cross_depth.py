"""Add cross-layer true-label covariance at the same physical FFN budget."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import score_qwen15b_ffn_depth_extend as depth
from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = depth.REPORT.with_name("qwen15b_rank128_ffn_cross_depth")
OUT = REPORT / "fresh_capacity_screen"
WORK = depth.WORK.with_name(REPORT.name)
ARM = "rank128_weight_parent_ffn264_cross_depth_fold"
ANCHOR, DEVICE, LAYERS = depth.ANCHOR, depth.DEVICE, depth.LAYERS
CANDIDATES, PAIR, MAX_CUT, CUT = depth.CANDIDATES, depth.PAIR, depth.MAX_CUT, depth.CUT
prior, read = depth.prior, depth.read


def freeze():
    plan, training = depth.freeze()
    diagnostic = depth.REPORT / "registered_training_group_diagnostic"
    refs = (Path(__file__), depth.REPORT / "plan.json", diagnostic / "protocol.json",
            diagnostic / "summary.csv", diagnostic / "receipt.json")
    plan["source_sha256"].update({str(p): sha256(p) for p in refs})
    plan["construction"]["method"] = (
        "Same physical parent, eligible layers, 48 worst-domain singleton shortlist per layer, 132-channel "
        "budget, layer caps and fixed BF16 ridge as the previous depth allocation. For matching FIT token "
        "positions, concatenate original native true-label gradient-projected channel residuals across "
        "all 22 layers to construct the full 1056-by-1056 readout Gram. Mix this Gram equally with its "
        "block diagonal to damp dependence on cross-layer cancellation. Mix normalized readout 0.75 "
        "with normalized local output 0.25. Add 0.25 times the absolute signed gradient projected over "
        "all removed channels. Choose one pair for each layer first in layer order, then compare pairs "
        "across eligible layers. Measure worst-domain cumulative risk with selected channels jointly. "
        "Use only earlier registered FIT positions for all selection and writeback. Independent training "
        "probes, prior natural scores and natural target identities do not participate. Apply the "
        "same independent numerical, new natural, original strict and original utility admission rules.")
    plan["construction"]["full_cross_layer_gram_fraction_within_readout"] = .5
    plan["construction"]["used_additional_fit_tokens"] = 0
    plan["construction"]["construction_probe_dependencies"] = []
    return plan, training


build_blocks = depth.risk_matrices


@torch.inference_mode()
def risk_matrices(fit, originals, protected):
    blocks = build_blocks(fit, originals, protected)
    weights = {i: originals[i]["down_proj"][:, torch.as_tensor(v[0], device=DEVICE)].float()
               for i, v in blocks.items()}
    domains = {d: [book for (domain, _), book in fit.items() if domain == d] for d, _ in fit}
    full = []
    for domain, books in domains.items():
        vectors = []
        for book in books:
            vectors.append(torch.cat([(book[i]["gradient"].float() @ weights[i]) *
                                      book[i]["features"][:, blocks[i][0]].float() for i in LAYERS], dim=-1))
        out = sum(x.T @ x for x in vectors) / len(vectors)
        for j, i in enumerate(LAYERS):
            sl = slice(j * CANDIDATES, (j + 1) * CANDIDATES)
            if not torch.allclose(out[sl, sl].double().cpu(), torch.as_tensor(blocks[i][2][len(full)]),
                                  rtol=5e-4, atol=1e-12):
                raise ValueError("Cross-layer token alignment disagrees with the matching block Gram")
        full.append(out.double().cpu().numpy())
        print("Aligned native cross-layer readout matrix", domain, tuple(out.shape), flush=True)
    return blocks, np.stack(full)


def allocate(risks):
    blocks, full_readout = risks
    _, local_scale, readout_scale = depth.normalized_risks(blocks)
    layers_to_index = {i: j for j, i in enumerate(LAYERS)}
    gram = .375 * full_readout / readout_scale[:, None, None]
    signed = np.concatenate([blocks[i][3] for i in LAYERS], axis=1) * .25 / np.sqrt(readout_scale[:, None])
    for i, j in layers_to_index.items():
        sl = slice(j * CANDIDATES, (j + 1) * CANDIDATES)
        local, within = blocks[i][1:3]
        gram[:, sl, sl] += .25 * local / local_scale[:, None, None] + .375 * within / readout_scale[:, None, None]
    selected = {i: [] for i in LAYERS}
    chosen_np = np.zeros(gram.shape[1], dtype=bool)
    risk_sum = np.zeros(len(gram))
    signed_sum = np.zeros(len(gram))
    cross = np.zeros_like(signed)
    single = np.diagonal(gram, axis1=1, axis2=2).copy()
    upper = np.triu(np.ones((CANDIDATES, CANDIDATES), dtype=bool), k=1)
    trace = []

    def best(layer):
        j = layers_to_index[layer]
        sl = slice(j * CANDIDATES, (j + 1) * CANDIDATES)
        scale = (single + 2 * cross)[:, sl]
        score = risk_sum[:, None, None] + scale[:, :, None] + scale[:, None, :] + 2 * gram[:, sl, sl]
        first = signed_sum[:, None, None] + signed[:, sl, None] + signed[:, None, sl]
        score = (np.sqrt(np.maximum(score, 0)) + np.abs(first)).max(0)
        valid = upper & ~chosen_np[sl, None] & ~chosen_np[None, sl]
        score[~valid] = np.inf
        p, q = np.unravel_index(score.argmin(), score.shape)
        return float(score[p, q]), layer, int(p), int(q)

    def accept(choice):
        after, layer, p, q = choice
        old = (np.sqrt(np.maximum(risk_sum, 0)) + np.abs(signed_sum)).max()
        ix = np.array([p, q]) + layers_to_index[layer] * CANDIDATES
        risk_sum[:] += single[:, ix].sum(1) + 2 * cross[:, ix].sum(1) + 2 * gram[:, ix[0], ix[1]]
        signed_sum[:] += signed[:, ix].sum(1)
        cross[:] += gram[:, :, ix].sum(2)
        chosen_np[ix] = True
        selected[layer].extend((p, q))
        trace.append((layer + 1, after - old, blocks[layer][0][[p, q]].tolist()))

    for layer in LAYERS:
        accept(best(layer))
    for _ in range((CUT - PAIR * len(LAYERS)) // PAIR):
        accept(min(best(layer) for layer in LAYERS if len(selected[layer]) < MAX_CUT))
    removed = {i: torch.tensor(sorted(blocks[i][0][v].tolist()), device=DEVICE) for i, v in selected.items()}
    if sum(map(len, removed.values())) != CUT or int(chosen_np.sum()) != CUT:
        raise ValueError("The full-covariance selection changed the number of physical channels")
    return removed, trace, [local_scale.tolist(), readout_scale.tolist()]


def run_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "freeze", "run"))
    action = parser.parse_args().action
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    REPORT.mkdir(exist_ok=True)
    if action == "export":
        plan, training = freeze()
        lock = REPORT / "plan.json"
        if lock.exists() and read(lock) != plan:
            raise ValueError("The locked cross-depth candidate changed")
        if (REPORT / "static_rank_transfer.json").exists():
            raise ValueError("The locked cross-depth experiment already concluded")
        if not lock.exists():
            save(lock, plan)

        def scores(fit, weights, protected):
            blocks, full = risk_matrices(fit, weights, protected)
            # Allocation consumes the joint matrix while the shared receipt writes the original shortlist.
            return JointScores(blocks, full)

        with patch.multiple(depth, REPORT=REPORT, OUT=OUT, WORK=WORK, ARM=ARM,
                            risk_matrices=scores, allocate=lambda r: allocate((r, r.full))):
            depth.construct(plan, training)
    else:
        with patch.object(prior.capacity, "REPORT", REPORT):
            prior.capacity.locked_plan()
        history = [*prior.screen.HISTORY, prior.capacity.OLD_CAPACITY,
                   *(module.OUT / "protocol.json" for module in
                     (prior.capacity, prior.calibration, prior.replay, prior.q_planes, prior.q_fold,
                      prior.allocated, prior.joint, prior, depth))]
        with patch.multiple(prior.screen, REPORT=REPORT, OUT=OUT, ARM=ARM, DEVICE=DEVICE, load_native=native,
                            SALT="qwen15b-full-cross-depth-readout-v1", HISTORY=history):
            prior.screen.prepare() if action == "freeze" else prior.screen.run()


class JointScores(dict):
    def __init__(self, blocks, full):
        super().__init__(blocks)
        self.full = full


def native(device):
    with patch.object(prior.capacity, "REPORT", REPORT):
        return prior.capacity.load_native(device)


if __name__ == "__main__":
    run_main()
