"""Resolve the native-49k score gap into a fixed sequence of counterfactuals."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts import eval_qwen05_ascii_partition_calibration as ascii_model
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

REPORT = ascii_model.ROOT / "visible_support_gap"
ROLES = ("full_native", "full_on_49k_tokens", "full_on_49k_support", "actual_49k")
CONTRASTS = (("full_native", "full_on_49k_tokens", "change_of_tokenization"),
             ("full_on_49k_tokens", "full_on_49k_support", "probability_outside_visible_support"),
             ("full_on_49k_support", "actual_49k", "remaining_model_difference"),
             ("full_native", "actual_49k", "total"))


def freeze(device):
    origin = ascii_model.base.read(ascii_model.LOCK)
    receipt = ascii_model.ROOT / "construction.json"
    old_summary = ascii_model.ROOT / "summary.json"
    models = ascii_model.base.read(receipt)["models"]
    ref = origin["models"]["native49k"]
    path = Path(ref["path"])
    for name, wanted in ref["graphs_sha256"].items():
        verify(path / name, wanted)
    vis, _ = ascii_model.old.load_visible_qwen(path)
    mapping = list(map(int, vis.student_to_graph_ids))
    if len(set(mapping)) != len(mapping) or not all(0 <= i < ascii_model.V for i in mapping):
        raise ValueError("The visible rows must map one-to-one into physical full-vocabulary IDs")
    bos = ref["boundary_id"]
    if mapping[bos] != 151643:
        raise ValueError("Both paths must start at the same source document boundary")
    plan = {"source_sha256": {str(p): sha(p) for p in (ascii_model.LOCK, receipt, old_summary, Path(__file__))},
            "device": str(device), "roles": list(ROLES), "contrast_names": [r[-1] for r in CONTRASTS],
            "full_checkpoint": models[ascii_model.CANDIDATE], "native_49k": ref,
            "physical_to_logical": mapping, "cases": {domain: len(rows) for domain, rows in origin["docs"].items()},
            "diagnostic": "Reuse only the already scored four-domain English-gap protocol. No parameters or "
                          "tokenizer choices are fitted. In sequence, replace the full model's original native "
                          "tokenization by the original-graph 49k tokenization mapped to exact source IDs. "
                          "Then condition the full model's actual logits on the 49k visible support, with the "
                          "same forced input IDs. Compare that counterfactual to the physical native49k. "
                          "The additive attribution applies to this ordering of interventions, not independent causes."}
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and ascii_model.base.read(lock) != plan:
        raise ValueError("Frozen support diagnostic changed")
    if not lock.exists():
        ascii_model.base.seal(lock, plan)
    return origin, plan


def score(model, ids, device, bos, allowed=None, physical=None):
    x = torch.tensor([[bos, *ids[:-1]]], device=device)
    labels = torch.tensor(ids, device=device)
    hidden = model.model(x, use_cache=False).last_hidden_state[0]
    losses, conditional = [], []
    offset = 0
    for block, terms in zip(hidden.split(128), labels.split(128), strict=True):
        logits = model.lm_head(block)
        if logits.size(-1) != model.config.vocab_size or logits.dtype != torch.bfloat16:
            raise ValueError("Expected the native logical vocabulary in BF16")
        losses.append(F.cross_entropy(logits.float(), terms, reduction="none"))
        if allowed is not None:
            targets = physical[offset:offset + len(terms)]
            if not torch.equal(allowed[targets], terms):
                raise ValueError("The forced text contains an unrepresentable visible target")
            conditioned = logits.index_select(-1, allowed)
            conditional.append(F.cross_entropy(conditioned.float(), targets, reduction="none"))
        offset += len(terms)
    native_losses = torch.cat(losses).double()
    inside = torch.cat(conditional).double() if conditional else native_losses
    if not torch.isfinite(native_losses).all() or not torch.isfinite(inside).all():
        raise ValueError("Nonfinite counterfactual score")
    if allowed is not None and (inside > native_losses + 1e-4).any():
        raise ValueError("Conditional loss exceeds unconditional loss on an allowed target")
    return float(native_losses.sum()), float(inside.sum())


def summarize(outcomes):
    rng = np.random.default_rng(867309)
    all_results = {}
    for domain, rows in outcomes.items():
        n = len(rows)
        bytes_ = np.asarray([row["bytes"] for row in rows], dtype=np.float64) * np.log(2)
        weights = {role: np.asarray([row[role] for row in rows]) for role in ROLES}
        sample = rng.integers(n, size=(10000, n))
        denominators = bytes_[sample].sum(axis=1)
        paired = {}
        for left, right, name in CONTRASTS:
            delta = weights[left] - weights[right]
            cis = np.quantile(delta[sample].sum(axis=1) / denominators, (0.025, 0.975))
            paired[name] = {"difference_bpb": float(delta.sum() / bytes_.sum()), "ci95": cis.tolist()}
        pieces = [paired[name]["difference_bpb"] for _, _, name in CONTRASTS]
        if abs(sum(pieces[:3]) - pieces[-1]) > 1e-12:
            raise ValueError("The counterfactual decomposition failed to telescope")
        all_results[domain] = {"bpbs": {role: float(w.sum() / bytes_.sum()) for role, w in weights.items()},
                               "paired": paired, "documents": n,
                               "native_full_tokens": sum(x["full_tokens"] for x in rows),
                               "visible_tokens": sum(x["visible_tokens"] for x in rows)}
    return all_results


@torch.inference_mode()
def run(gpu):
    device = f"cuda:{gpu}"
    with ascii_model.parent.lease(gpu):
        torch.set_num_threads(6)
        old, plan = freeze(device)
        full = ascii_model.load_ascii(plan["full_checkpoint"]["path"], device)
        path = Path(plan["native_49k"]["path"])
        verify(path / "model.safetensors", plan["native_49k"]["model_sha256"])
        visible = load_checkpoint(path, device)
        data = ascii_model.rate.encodings(old)
        allowed = torch.tensor(plan["physical_to_logical"], device=device)
        mapping = plan["physical_to_logical"]
        actual = {}
        for domain, rows in data.items():
            result = []
            for row in rows:
                original, trimmed = row["teacher"], row["native49k"]
                forced = [mapping[i] for i in trimmed]
                full_loss, _ = score(full, original, device, 151643)
                shifted, restricted = score(full, forced, device, 151643, allowed, torch.tensor(trimmed, device=device))
                pruned, _ = score(visible, trimmed, device, plan["native_49k"]["boundary_id"])
                result.append({"id": row["id"], "bytes": row["bytes"], "full_tokens": len(original),
                               "visible_tokens": len(trimmed), "full_native": full_loss,
                               "full_on_49k_tokens": shifted, "full_on_49k_support": restricted, "actual_49k": pruned})
            actual[domain] = result
            print("Finished whole-document support diagnostic", domain, len(result), flush=True)
    ascii_model.base.seal(REPORT / "per_document.json", actual)
    ascii_model.base.seal(REPORT / "result.json", {"protocol_sha256": sha(REPORT / "protocol.json"),
                          "document_scores_sha256": sha(REPORT / "per_document.json"), "domains": summarize(actual)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(parser.parse_args().gpu)
