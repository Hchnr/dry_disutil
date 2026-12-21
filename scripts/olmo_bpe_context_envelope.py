"""Extend a known BPE mask using the worst observed deletion risk across three training views."""

import argparse
import gc
import math
import time
from pathlib import Path

import torch
from compression_nll import load_checkpoint
from olmo_bpe_head_transport import contexts, read_json
from olmo_bpe_weight_trim import expected_logit_mass, source_plan
from prepare_olmo_bpe_context_risk import calibration_inputs, context_risk, deletion_risk, forced_splits
from prepare_olmo_bpe_semantic_guard import normalized_log_mass
from prepare_olmo_bpe_visibility import (
    merge_index,
    non_ascii_byte_ids,
    protected_ids,
    slice_weights,
    write_student,
)

from drydistill.query_compact import read_weights
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


@torch.inference_mode()
def export(plan_path, device):
    started = time.perf_counter()
    plan = source_plan(plan_path)
    initial = source_plan(Path(plan["earlier_experiment"]))
    base = Path(initial["body"])
    output = Path(plan["output"])
    if output.exists():
        raise FileExistsError(output)
    old_mask = read_json(Path(initial["verified_parent"]) / "mapping.json")["removed_teacher_ids"]
    direct = read_json(Path(initial["direct"]) / "mapping.json")["removed_teacher_ids"]
    config, graph, generation, tokenizer = (read_json(base / f) for f in (
        "config.json", "tokenizer.json", "generation_config.json", "tokenizer_config.json"
    ))
    ranks, dependencies = merge_index(graph["model"])
    forbidden = protected_ids(graph, tokenizer, config, generation) | non_ascii_byte_ids(graph) | set(old_mask)
    reference = source_plan(Path(initial["ranking_spec"]))
    rank_body = Path(reference["teacher"])
    graph_file = base / "tokenizer.json"
    if file_hash(graph_file) != file_hash(rank_body / "tokenizer.json"):
        raise ValueError("The fixed ranking and export graphs differ")
    original, original_docs = calibration_inputs(graph_file, reference["calibration"])
    variants = [contexts(graph_file, Path(v["path"]), v["documents"], v["length"]) for v in plan["views"]]
    inputs = [original] + [sequence for sequence, _ in variants]
    receipts = [original_docs] + [observed for _, observed in variants]
    if any({row["id"] for row in a} & {row["id"] for row in b}
           for i, a in enumerate(receipts) for b in receipts[i + 1:]):
        raise ValueError("The three training views have overlapping documents")

    torch.set_float32_matmul_precision("high")
    net = load_checkpoint(rank_body, device)
    mass = normalized_log_mass(expected_logit_mass(net, reference))
    threshold_ids = read_json(Path(reference["ascii45_control"]) / "mapping.json")["removed_teacher_ids"]
    threshold = max(mass[index] for index in threshold_ids) + math.log(reference["maximum_analytic_mass_ratio"])
    eligible = {index for index, first in ranks.items()
                if first >= reference["first_rank"] and index not in forbidden and mass[index] <= threshold}
    roots = forced_splits(graph, dependencies, set(old_mask), eligible)
    ids = sorted(eligible)
    first, lengths = zip(*(roots[i] for i in ids), strict=True)
    extra = [length - 1 for length in lengths]
    empirical = []
    for sequence in inputs:
        scores, _, _ = context_risk(net, sequence, ids, first, extra, reference["calibration"]["head_chunk"], device)
        empirical.append(scores[0] + scores[1])
    del net
    gc.collect()
    torch.cuda.empty_cache()
    analytic = torch.tensor(mass, dtype=torch.float64)
    predicted = deletion_risk(analytic[ids], analytic[list(first)], torch.tensor(extra),
                              -(analytic.exp() * analytic).sum())
    envelope = torch.stack(empirical).max(dim=0).values
    rank = ((predicted[0] + predicted[1]) * envelope).argsort(stable=True)
    count = initial["removed"] - len(old_mask)
    selected = rank[:count].tolist()
    added = [ids[i] for i in selected]
    if len(added) != initial["extra"] or len(set(added) - eligible):
        raise ValueError("The extended mask must retain the frozen budget and candidate pool")
    removed = old_mask + added
    direct_new = set(direct) - set(old_mask)
    direct_positions = [i for i, token in enumerate(ids) if token in direct_new]
    if len(direct_positions) != count:
        raise ValueError("The matched control used a different eligible set")
    keep = sorted(set(range(config["vocab_size"])) - set(removed))
    state, total = slice_weights(read_weights(base), config, keep, initial["parameters"])
    diagnostic = {"old_mask_size": len(old_mask), "added": len(added), "matched_added": len(set(added) & direct_new),
                  "eligible_extensions": len(ids), "forward_passes": len(inputs), "backward_steps": 0,
                  "calibration_tokens": sum(len(doc) for batch in inputs for doc in batch), "input_receipts": receipts,
                  "local_cost_arms": {name: [[float(scores[positions].sum()) for scores in empirical],
                                              float(envelope[positions].sum())]
                                      for name, positions in (("envelope", selected), ("direct", direct_positions))}}
    record = {"arm": "envelope", "parameters": initial["parameters"], "original_parameters": total,
              "removed_rules": 0, "plan_sha256": file_hash(plan_path), **diagnostic}
    model = write_student(state, base, output, config, generation, keep, removed, record, started)
    dump(plan_path.parent / "construction.json", {"model_sha256": model, **diagnostic})
    print(model, diagnostic["local_cost_arms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    export(args.plan, args.device)
