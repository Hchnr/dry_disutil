"""Compare the frozen plane policies on a small, CPU-only slice of the FIT pages."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import olmo7b_page_response_plane_exchange as study

DEPTHS = (4, 12, 20, 24, 28, 31)
RANK = (0, 2, 5, 8, 11, 16, 23, 32)
PROBE = (1, 4, 7, 10, 13, 19, 25, 38)
CONTEXT = 96
CAP, GROUP_CAP = 24, 4
OUTPUT = study.REPORT / "cpu_fit_diagnostic.json"


def retained_energy(weight, gain):
    return (weight.float().square().sum(-1) * gain.float().square()).reshape(32, 2, 64).sum(1)


def static_ranking(banks, options, budget):
    ranking = []
    for depth in DEPTHS:
        q, k = (retained_energy(*pair) for pair in banks[depth])
        energy = q * k
        drops, restores, allowed = options[depth]
        for head, valid in enumerate(allowed):
            if not valid.any():
                continue
            d, r = int(drops[head, 0]), int(restores[head, 0])
            ratio = float((energy[head, r].double() + 1e-30).log() - (energy[head, d].double() + 1e-30).log())
            ranking.append({"depth": depth, "head": head, "removed": d, "restored": r, "energy_log_ratio": ratio})
    counts = Counter()
    matched = []
    for item in sorted(ranking, key=lambda x: (-x["energy_log_ratio"], x["depth"], x["head"])):
        depth = item["depth"]
        if counts[depth] < GROUP_CAP and len(matched) < budget:
            counts[depth] += 1
            matched.append(item)
    return matched


def witnesses(rows, window_metrics, windows):
    output = {}
    for domain in study.old.DOMAINS:
        which = [i for i, r in enumerate(windows) if r["domain"] == domain]
        local = rows[which]
        natural = [window_metrics[windows[i]["id"]] for i in which]
        delta = [r["nll_delta_nats"] for r in natural]
        output[domain] = {
            "local_mean_attention_kl_change": float(local[..., 0].mean()),
            "local_fraction_individual_page_pair_improved": float((local[..., 0] < 0).mean()),
            "local_worst_page_mean_attention_kl_change": float(local[..., 0].mean(axis=1).max()),
            "local_worst_individual_page_query_p90": float(local[..., 1].max()),
            "full_model_cpu_mean_nll_change": float(np.mean(delta)),
            "full_model_cpu_worst_document_nll_change": max(delta),
            "full_model_cpu_mean_logits_kl": float(np.mean([r["kl_nats"] for r in natural])),
            "full_model_cpu_documents_improved": int(sum(x < 0 for x in delta)),
        }
    return output


@torch.inference_mode()
def execute(plan):
    device = torch.device("cpu")
    masks = study.alg.white.all_masks(study.read(study.old.PARENT / "config.json"))
    teacher = study.alg.Weights(study.refit.TEACHER)
    banks = {i: study.alg.inherited.weight_pairs(teacher, i, device) for i in DEPTHS}
    options = {i: study.axes_by_weight(masks[i], banks[i]) for i in DEPTHS}
    model = study.old.load_paired_parent_vocab(study.old.PARENT, device)
    windows = [plan["fit"][i] | {"ids": plan["fit"][i]["ids"][:CONTEXT]} for i in RANK + PROBE]
    state, values = {}, []

    def inspect(module, args, kwargs, depth):
        state[depth] = study.local_stats(module, kwargs, banks[depth], options[depth], state["positions"])

    with ExitStack() as stack, study.old.olmo_layer_rope(model):
        for depth in DEPTHS:
            module = model.model.layers[depth].self_attn
            hook = module.register_forward_pre_hook(lambda m, a, k, i=depth: inspect(m, a, k, i), with_kwargs=True)
            stack.callback(hook.remove)
        for window in windows:
            ids = torch.tensor(window["ids"])[None]
            state = {"positions": torch.linspace(ids.shape[1] // 2, ids.shape[1] - 1, 12).long()}
            model.model(input_ids=ids, use_cache=False)
            values.append(torch.stack([state[i] for i in DEPTHS]))
            print("CPU attention FIT pages", len(values), "/", len(windows), flush=True)
    values = torch.stack(values).numpy()
    with patch.multiple(study, DEPTHS=DEPTHS, MAX_PAIRS=CAP, MAX_PER_LAYER=GROUP_CAP):
        variations, counts = study.select({"fit": windows[:len(RANK)]}, values[:len(RANK)], options)
    variations["static"] = static_ranking(banks, options, len(variations["mean"]))
    probe, results = windows[len(RANK):], {}
    with study.old.olmo_layer_rope(model):
        base, _ = study.old.baseline(model, probe, False)
        for name, rows in variations.items():
            if not rows:
                continue
            local = []
            for r in rows:
                depth, head = r["depth"], r["head"]
                drops, restores, _ = options[depth]
                j = (drops[head] == r["removed"]).nonzero().item()
                k = (restores[head] == r["restored"]).nonzero().item()
                local.append(values[len(RANK):, DEPTHS.index(depth), head, j, k])
            with study.install(model, study.physical(model, banks, rows)):
                metrics = study.old.measure(model, probe, base, {}, {}, {})
            results[name] = {"documents": metrics, "summary": witnesses(np.stack(local, axis=1), metrics, probe)}
            print("CPU probe policy", name, len(rows), results[name]["summary"], flush=True)
    return {"protocol_sha256": study.digest(study.REPORT / "protocol.json"),
            "cpu_script_sha256": study.digest(Path(__file__)),
            "use": "Diagnostics only. No source of model weights, GPU shortlist, or gate decision.",
            "candidate_selection_pages": [r["id"] for r in windows[:len(RANK)]],
            "within_fit_probe_pages": [r["id"] for r in probe], "depths_zero_based": DEPTHS,
            "context_cap": CONTEXT, "per_layer_swap_cap": GROUP_CAP, "max_swaps": CAP,
            "eligible_heads": counts, "selections": variations, "panels": results}


if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    torch.set_num_threads(8)
    study.save(OUTPUT, execute(study.freeze()))
