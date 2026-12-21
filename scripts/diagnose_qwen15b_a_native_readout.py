"""Compare output loss and final-state error of four already frozen Qwen entities."""

import argparse
import gc
import math
from collections import defaultdict
from pathlib import Path

import torch

from prepare_qwen15b_weight_parent_runtime import RECEIPT, prepared_student
import score_qwen15b_joint_query_ffn as joint
import score_qwen15b_q_plane_allocation as allocated
import score_qwen15b_q_planes as uniform
import score_qwen15b_rank128_ffn_calibrated as calibration
from report_query_frontier import save as csv_save
from score_qwen15b_rank512_fisher import check_files
from score_qwen15b_vocab_subspace import read, token_hash

from drydistill.eval_data import sha256
from drydistill.eval_run import save

REPORT = calibration.REPORT.with_name("qwen15b_a_native_readout_probe")
REFERENCE = "qualified_rank128"
ARMS = {
    "uniform_query_280": uniform,
    "allocated_query_280": allocated,
    "joint_query_244_ffn_24": joint,
}
VOCAB, CHUNK = 151936, 128


def freeze(device):
    anchor, training, documents, counts = calibration.inputs()
    old_plan = read(calibration.REPORT / "plan.json")
    if old_plan["training_only_documents"] != documents or counts["probe"] != 3584:
        raise ValueError("Expected the exact original independent training probe, never fit or natural evaluation")
    sequences = {(language, j + 1): ids
                 for language, roles in training.items() for j, ids in enumerate(roles["probe"])}
    frozen = {REFERENCE: anchor, **{name: read(module.REPORT / "construction.json") for name, module in ARMS.items()}}
    vocab_map = None
    for name, receipt in frozen.items():
        expected = anchor["parameters"] if name == REFERENCE else anchor["parameters"] - 860160
        if receipt["parameters"] != expected:
            raise ValueError(f"Wrong already-frozen physical parameter budget for {name}")
        path = Path(receipt["path"])
        check_files(path, receipt["files"])
        same = read(path / "mapping.json")
        same.pop("parameters")
        vocab_map = same if vocab_map is None else vocab_map
        if same != vocab_map or any(receipt["files"][key] != anchor["files"][key] for key in ("tokenizer.json", "vocabulary.safetensors")):
            raise ValueError(f"Logical or persisted vocabulary is unequal for {name}")
    sources = (Path(__file__), Path(calibration.__file__), RECEIPT, calibration.REPORT / "plan.json",
               calibration.ANCHOR / "construction.json",
               *(p for module in ARMS.values() for p in (Path(module.__file__), module.REPORT / "construction.json")))
    return {"arms": frozen, "device": device, "logical_vocabulary": VOCAB, "bf16_logit_chunk_rows": CHUNK,
            "sources": {str(p): sha256(p) for p in sources},
            "documents": [{"domain": domain, "probe_document_one_indexed": j, "input_tokens": len(ids),
                           "target_count": len(ids) - 1, "token_sha256": token_hash(ids)} for (domain, j), ids in sequences.items()],
            "observed_input_positions_per_arm": sum(map(len, sequences.values())),
            "next_token_targets_per_arm": sum(len(ids) - 1 for ids in sequences.values()),
            "new_training_or_test_data": 0,
            "body": "Native BF16 no-cache Qwen causal body, including final RMSNorm. Compute relative sq error "
                    "to qualified rank128 on every position, including document terminal positions.",
            "output": "Native BF16 qualified shared rank128 layer and logical vocabulary, then FP32 log-softmax "
                      "over exactly 151936 IDs. True next-token NLL is computed in all but terminal positions. "
                      "Reference KL uses every logical probability of qualified rank128 as the distribution and "
                      "FP64 reduction of the FP32 contributions. Positive delta-NLL means the real target is worse.",
            "aggregation": "Show per-domain and equal-domain macro NLL, paired NLL deltas versus qualified and "
                           "uniform Q, anchor-softmax KL, relative final hidden-state MSE, and ordinal ranks. "
                           "The observed original independent training probes are diagnostic exposures. "
                           "No accepted candidate, promotion, fresh natural or old 800 outcome participates."}, sequences


def stream_hidden(model, ids, device):
    data = torch.tensor(ids, device=device)
    hidden = model.model(input_ids=data[None], use_cache=False).last_hidden_state[0]
    if hidden.dtype != torch.bfloat16 or hidden.shape != (len(ids), 1536):
        raise ValueError("The fixed native body did not emit the expected BF16 shape")
    return data, hidden


@torch.inference_mode()
def run_reference(model, sequences, device):
    anchors = {}
    for key, ids in sequences.items():
        labels, hidden = stream_hidden(model, ids, device)
        logits = []
        for x in hidden[:-1].split(CHUNK):
            y = model.lm_head(x)
            if y.dtype != torch.bfloat16 or y.shape != (len(x), VOCAB):
                raise ValueError("The qualified native head does not span all original logical IDs")
            logits.append(y)
        anchors[key] = (labels, hidden, logits)
    return anchors


@torch.inference_mode()
def measure(model, name, device, sequences, anchors):
    output = []
    for (domain, j), ids in sequences.items():
        labels, reference_hidden, reference_chunks = anchors[domain, j]
        actual = reference_hidden if name == REFERENCE else stream_hidden(model, ids, device)[1]
        error = (actual.float() - reference_hidden.float()).square().sum(dim=-1, dtype=torch.float64).cpu().tolist()
        energy = reference_hidden.float().square().sum(dim=-1, dtype=torch.float64).cpu().tolist()
        at, nll, anchors_nll, kl = 0, [], [], []
        for h, reference_logits in zip(actual[:-1].split(CHUNK), reference_chunks, strict=True):
            reference_logp = reference_logits.float().log_softmax(dim=-1)
            chosen = labels[at + 1:at + len(h) + 1, None]
            if name == REFERENCE:
                logp = reference_logp
            else:
                trial = model.lm_head(h)
                if trial.shape != reference_logits.shape or trial.dtype != torch.bfloat16:
                    raise ValueError("The native physical candidate changed logical output support")
                logp = trial.float().log_softmax(dim=-1)
            nll.extend((-logp.gather(-1, chosen)).flatten().cpu().tolist())
            anchors_nll.extend((-reference_logp.gather(-1, chosen)).flatten().cpu().tolist())
            entropy = (reference_logp.exp() * (reference_logp - logp)).sum(dim=-1, dtype=torch.float64)
            if not entropy.isfinite().all() or entropy.min() < -5e-6:
                raise ValueError("Invalid native reference-softmax KL")
            kl.extend(entropy.cpu().tolist())
            at += len(h)
        if at != len(ids) - 1 or len(error) != len(energy) or len(error) != len(ids):
            raise ValueError("Actual true-target and final-state coverage did not reproduce the probe")
        for i, label in enumerate(ids):
            target = i < at
            output.append({"model": name, "domain": domain, "probe_document_one_indexed": j, "input_position_zero_indexed": i,
                           "input_id": label, "target_id": ids[i+1] if target else None, "nll": nll[i] if target else None,
                           "reference_nll": anchors_nll[i] if target else None,
                           "kl_reference_to_candidate_nats": kl[i] if target else None, "final_hidden_sq_error": error[i],
                           "final_reference_hidden_sq_norm": energy[i]})
        print("Native training readout", name, domain, j, "actual targets", at, flush=True)
    return output


def describe(rows):
    targets = [row for row in rows if row["target_id"] is not None]
    nll = sum(row["nll"] for row in targets)
    baseline = sum(row["reference_nll"] for row in targets)
    relative = sum(row["final_hidden_sq_error"] for row in rows) / sum(row["final_reference_hidden_sq_norm"] for row in rows)
    return {"positions": len(rows), "next_token_targets": len(targets), "nll_total": nll,
            "mean_nll": nll / len(targets), "reference_nll_mean": baseline / len(targets),
            "delta_nll_vs_qualified": (nll - baseline) / len(targets), "ppl": math.exp(nll / len(targets)),
            "ppl_relative_vs_qualified_pct": 100 * math.expm1((nll - baseline) / len(targets)),
            "anchor_softmax_kl_mean": sum(row["kl_reference_to_candidate_nats"] for row in targets) / len(targets),
            "relative_final_hidden_mse": relative, "relative_final_hidden_rms_pct": 100 * math.sqrt(relative)}


def summarize(raw, inputs):
    grouped = defaultdict(list)
    documents = defaultdict(list)
    for row in raw:
        model, domain, j = (row[key] for key in ("model", "domain", "probe_document_one_indexed"))
        grouped[model, domain].append(row)
        documents[model, domain, j].append(row)
    by_doc = [{"model": model, "domain": domain, "probe_document_one_indexed": j, **describe(rows)}
              for (model, domain, j), rows in documents.items()]
    domain_stats = {(name, language): describe(rows) for (name, language), rows in grouped.items()}
    fields = ("mean_nll", "delta_nll_vs_qualified", "anchor_softmax_kl_mean", "relative_final_hidden_mse")
    domains = list(dict.fromkeys(row["domain"] for row in inputs["documents"]))
    summary = []
    for name in inputs["arms"]:
        for domain in domains:
            s = domain_stats[name, domain]
            uniform = domain_stats["uniform_query_280", domain]
            summary.append({"model": name, "domain": domain, **s,
                            "delta_nll_vs_uniform": s["mean_nll"] - uniform["mean_nll"],
                            "ppl_relative_vs_uniform_pct": 100 * math.expm1(s["mean_nll"] - uniform["mean_nll"]),
                            "final_mse_relative_vs_uniform_pct": 100 * (
                                s["relative_final_hidden_mse"] / uniform["relative_final_hidden_mse"] - 1)})
        estimates = {f: sum(domain_stats[name, d][f] for d in domains) / len(domains) for f in fields}
        macro_uniform = sum(domain_stats["uniform_query_280", d]["mean_nll"] for d in domains) / len(domains)
        macro_mse = sum(domain_stats["uniform_query_280", d]["relative_final_hidden_mse"] for d in domains) / len(domains)
        mean_ref = sum(domain_stats[REFERENCE, d]["mean_nll"] for d in domains) / len(domains)
        summary.append({"model": name, "domain": "macro_equal_domain", "positions": inputs["observed_input_positions_per_arm"],
                        "next_token_targets": inputs["next_token_targets_per_arm"], "nll_total": None, **estimates,
                        "reference_nll_mean": mean_ref, "ppl": math.exp(estimates["mean_nll"]),
                        "ppl_relative_vs_qualified_pct": 100 * math.expm1(estimates["delta_nll_vs_qualified"]),
                        "relative_final_hidden_rms_pct": 100 * math.sqrt(estimates["relative_final_hidden_mse"]),
                        "delta_nll_vs_uniform": estimates["mean_nll"] - macro_uniform,
                        "ppl_relative_vs_uniform_pct": 100 * math.expm1(estimates["mean_nll"] - macro_uniform),
                        "final_mse_relative_vs_uniform_pct": 100 * (estimates["relative_final_hidden_mse"] / macro_mse - 1)})
    orders = {domain: {key: [r["model"] for r in sorted([row for row in summary if row["domain"] == domain],
                                                       key=lambda row: (row[key], row["model"]))]
                       for key in ("mean_nll", "anchor_softmax_kl_mean", "relative_final_hidden_mse")}
              for domain in (*domains, "macro_equal_domain")}
    return by_doc, summary, orders


def run(device):
    lock = REPORT / "protocol.json"
    inputs, sequences = freeze(device)
    if lock.exists() and read(lock) != inputs:
        raise ValueError("Native readout diagnostic changed after freeze")
    if not lock.exists():
        save(lock, inputs)
    old = prepared_student(inputs["arms"][REFERENCE], device)
    anchors = run_reference(old, sequences, device)
    raw = measure(old, REFERENCE, device, sequences, anchors)
    del old
    gc.collect()
    torch.cuda.empty_cache()
    for name, release in ARMS.items():
        model = release.native(device)
        raw.extend(measure(model, name, device, sequences, anchors))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if (len(raw) != 4 * inputs["observed_input_positions_per_arm"]
            or sum(row["target_id"] is not None for row in raw) != 4 * inputs["next_token_targets_per_arm"]):
        raise ValueError("The registered probe failed to include all labels and states")
    documents, summary, ordering = summarize(raw, inputs)
    csv_save(REPORT / "per_position.csv", raw)
    csv_save(REPORT / "per_document.csv", documents)
    csv_save(REPORT / "summary.csv", summary)
    save(REPORT / "rankings.json", ordering)
    save(REPORT / "receipt.json", {"protocol_sha256": sha256(lock), "four_models": len(inputs["arms"]),
                                  "positions_per_arm": inputs["observed_input_positions_per_arm"],
                                  "true_targets_per_arm": inputs["next_token_targets_per_arm"],
                                  "per_position_sha256": sha256(REPORT / "per_position.csv"),
                                  "summary_sha256": sha256(REPORT / "summary.csv"),
                                  "models_modified": 0, "fresh_or_original_800_scores_used": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:6")
    args = parser.parse_args()
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run(args.device)
