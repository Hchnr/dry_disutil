"""Compare frozen weight scores with exact single-plane attention-KL interventions."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.olmo_rope import olmo_sliding_rotary_config
from scripts import olmo3_qk_stagewise_budget as stage
from scripts.ifeval_run import sha, verify, write_json


source, transfer = stage.original, stage.core
REPORT = Path("reports/weight_statistics/olmo3_fused_qk_sensitivity")
FEATURES = ("row_energy", "gain_square", "weighted_row_energy", "missing_pair_diagonal", "missing_pair_gram")
OFFSETS = 2048
CHUNK = 8


def freeze(output):
    lock = output / "protocol.json"
    if lock.exists():
        raise ValueError("Use a fresh independent sensitivity directory")
    parent = source.freeze()
    histories = [r for r in parent["histories"] if r["role"] == "check"]
    if len(histories) != 2 or {r["domain"] for r in histories} != {"math", "code"}:
        raise ValueError("Expected exactly two historical CHECK traces")
    paths = (Path(__file__), Path(stage.__file__), Path(source.__file__), Path(transfer.__file__), source.LOCK,
             source.REPORT / "masks_frozen_before_check.json", source.REPORT / "probe_check.json")
    plan = {"source_sha256": {str(p): sha(p) for p in paths}, "history_lengths": {
        r["domain"]: len(r["input_ids"]) for r in histories}, "queries": {
        r["domain"]: len(r["query_positions"]) for r in histories}, "features": FEATURES, "offsets": OFFSETS,
        "target": "Exact teacher-attention KL decrease for independently restoring one inherited missing rotary plane "
                  "on the same compact model state and full attention denominator, divided by restored row count.",
        "controls": "Mean per-layer and per-head Spearman, macro head top-fifth positive KL retrieval versus "
                    "uniform expectation and per-head oracle. Bootstrap by layer. No features fitted on inputs.",
        "inputs": "Only two existing CHECK trajectories. No new text, teacher forward, model selection, or holdout."}
    write_json(lock, plan)
    return parent, histories


def grams(w, gain, heads):
    d = w.shape[0] // heads // 2
    rows = w.double().view(heads, 2, d, -1).transpose(1, 2)
    fitted = rows * gain.double().view(heads, 2, d).transpose(1, 2)[..., None]
    return rows.square().sum(-1), fitted @ fitted.transpose(-1, -2)


def phase(rotary, device):
    freq = rotary.inv_freq.to(device=device, dtype=torch.float64)
    angle = torch.arange(OFFSETS, device=device)[:, None] * freq[None, :]
    signs = torch.stack((angle.cos(), angle.sin(), -angle.sin(), angle.cos()), dim=-1)
    norm = rotary.attention_scaling**4
    return (signs.transpose(0, 1).transpose(1, 2) @ signs.transpose(0, 1)) * (norm / OFFSETS)


def weight_scores(payload, inherited, model):
    device = model.device
    cfg = model.config
    heads = cfg.num_attention_heads
    local = olmo_sliding_rotary_config(cfg)
    default = phase(model.model.rotary_emb, device)
    local_phase = phase(Olmo3RotaryEmbedding(local, device=device), device) if local else default
    rows = []
    for i, ((q, q_gain, k, k_gain), (qm, km)) in enumerate(zip(payload, inherited, strict=True)):
        qr, q_gram = grams(q, q_gain, heads)
        kr, k_gram = grams(k, k_gain, heads)
        q_keep, k_keep = [m.view(heads, 2, -1).transpose(1, 2) for m in (qm, km)]
        missing = ~(q_keep[..., :, None] & k_keep[..., None, :])
        qg, kg = [g.double().view(heads, 2, -1).transpose(1, 2).square() for g in (q_gain, k_gain)]
        qd, kd = [g.diagonal(dim1=-2, dim2=-1) for g in (q_gram, k_gram)]
        phase_moment = local_phase if cfg.layer_types[i] == "sliding_attention" else default
        pair_mask = missing.flatten(-2)
        paired = (qd[..., :, None] * kd[..., None, :]).flatten(-2)
        diagonal = (pair_mask * paired * phase_moment.diagonal(dim1=-2, dim2=-1)).sum(-1)
        gram = torch.einsum("hqab,hqcd->hqacbd", q_gram, k_gram).reshape(*qd.shape[:-1], 4, 4)
        joint = (gram * phase_moment * pair_mask[..., None, :] * pair_mask[..., :, None]).sum((-1, -2))
        if torch.any(joint < -1e-10 * diagonal):
            bad = joint < -1e-10 * diagonal
            raise ValueError(f"A layer {i} Frobenius energy became negative: "
                             f"joint {joint[bad].min().item()}, diagonal {diagonal[bad].min().item()}")
        rows.append(torch.stack(((qr * ~q_keep + kr * ~k_keep).sum(-1),
                                (qg * ~q_keep + kg * ~k_keep).sum(-1),
                                (qd * ~q_keep + kd * ~k_keep).sum(-1), diagonal, joint.clamp_min(0))))
    return torch.stack(rows).cpu().numpy().transpose(1, 0, 2, 3)


def exact_labels(model, case, payload, inherited):
    states = stage.capture(model, case, payload, inherited)
    labels = []
    for state in states:
        heads, _, dimension = state.exact[0].shape
        subsets = torch.arange(dimension // 2, device=model.device).split(CHUNK)
        values = torch.cat([stage.exact_gains(state, idx.expand(heads, -1)) * heads for idx in subsets], dim=-1)
        labels.append(values.cpu().numpy())
    return np.stack(labels)


def rho(x, y):
    a, b = rankdata(x), rankdata(y)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def summarize(output, weights, costs, labels):
    priced = np.maximum(costs, 1)
    weights, labels = weights.astype(np.float64)/priced, labels.astype(np.float64)/priced
    valid = costs > 0
    complete = costs == 4
    results = {}
    generator = np.random.default_rng(61220)
    resamples = generator.integers(0, len(costs), (5000, len(costs)))

    def interval(values):
        values = np.asarray(values)
        draws = np.nanmean(values[resamples], axis=1)
        return {"mean": float(np.nanmean(values)), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}

    for name, observed in zip(("math", "code"), labels, strict=True):
        context = {}
        for universe, eligibility in (("all_removed", valid), ("completely_removed", complete)):
            stats = {}
            for feature, scores in zip(FEATURES, weights, strict=True):
                layer_rho, head_rho, fraction, random, topk_enrichment = [], [], [], [], []
                chosen_count = 0
                for xs, ys, elig in zip(scores, observed, eligibility, strict=True):
                    layer_rho.append(rho(xs[elig], ys[elig]))
                    detailed, capture, expected, enrichment = [], [], [], []
                    for x, y, m in zip(xs, ys, elig, strict=True):
                        x, y = x[m], y[m]
                        if len(y) < 5:
                            continue
                        detailed.append(rho(x, y))
                        k = int(np.ceil(len(y)/5))
                        order = np.argsort(-x, kind="stable")[:k]
                        oracle = np.argsort(-y, kind="stable")[:k]
                        gain = np.maximum(y, 0)
                        if gain[oracle].sum() > 0:
                            chosen_count += k
                            capture.append(gain[order].sum()/gain[oracle].sum())
                            expected.append((k/len(y))*gain.sum()/gain[oracle].sum())
                            enrichment.append(len(np.intersect1d(order, oracle))/k/(k/len(y)))
                    head_rho.append(np.nanmean(detailed) if detailed else np.nan)
                    fraction.append(np.mean(capture) if capture else np.nan)
                    random.append(np.mean(expected) if expected else np.nan)
                    topk_enrichment.append(np.mean(enrichment) if enrichment else np.nan)
                stats[feature] = {"global_rho": rho(scores[eligibility], observed[eligibility]),
                                  "layer_rho": interval(layer_rho), "head_rho": interval(head_rho),
                                  "top_fifth_oracle_fraction": interval(fraction), "uniform_expected": interval(random),
                                  "top_fifth_overlap_lift": interval(topk_enrichment), "selected_planes": chosen_count}
            positive = np.maximum(observed, 0)[eligibility]
            n = int(np.ceil(len(positive)*0.10))
            tail = np.partition(positive, len(positive)-n)[-n:]
            layer_sums = np.where(eligibility, np.maximum(observed, 0), 0).sum((1, 2))
            stats["population"] = {"planes": int(eligibility.sum()), "positive_share": float((positive>0).mean()),
                                  "top_tenth_positive_gain_share": float(tail.sum()/positive.sum()),
                                  "layer_positive_gain_sums": layer_sums.tolist(),
                                  "largest_eight_layer_share": float(np.sort(layer_sums)[-8:].sum()/layer_sums.sum())}
            context[universe] = stats
        results[name] = context
    for condition, eligibility in (("all", valid), ("complete", complete)):
        results[f"math_code_rho_{condition}"] = rho(labels[0][eligibility], labels[1][eligibility])
    write_json(output/"statistics.json", results)


@torch.inference_mode()
def run(output, device):
    parent, histories = freeze(output)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    compact, dense = (Path(parent[r]["path"]) for r in ("compact", "dense"))
    for name, digest in parent["compact"]["files"].items():
        verify(compact / name, digest)
    cfg = transfer.panel.read(compact / "config.json")
    with ExitStack() as stack:
        readers = transfer.readers(stack, dense, parent["dense"]["shards"])
        payload, inherited = source.layer_payload(readers, cfg, device)
    model = transfer.load_paired_parent_vocab(compact, device)
    print("Strict compact model and canonical fused Q/K loaded", flush=True)
    if any(len(r["input_ids"]) > model.config.sliding_window for r in histories):
        raise ValueError("Capture requires complete causal visibility on both historical windows")
    if [r["domain"] for r in histories] != ["math", "code"]:
        raise ValueError("History domain order changed")
    weights = weight_scores(payload, inherited, model)
    costs = stage.group_cost(inherited, model.config.num_attention_heads)
    labels = []
    for case in histories:
        labels.append(exact_labels(model, case, payload, inherited))
        print("All exact single-plane replays", case["domain"], labels[-1].shape, flush=True)
    np.savez_compressed(output / "plane_scores.npz", features=weights, costs=costs, labels=np.stack(labels))
    summarize(output, weights, costs, np.stack(labels))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=REPORT)
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (transfer.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, torch.device(f"cuda:{args.gpu}"))
