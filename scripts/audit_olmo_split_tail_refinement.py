"""Refine one balanced pair of OLMo embedding subspaces with six fixed assignments."""

import argparse
import csv
import json
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from audit_olmo_split_tail_spectrum import PARAM, RANKS, ROOT as PREVIOUS, ROWS, WIDTH, loss_vectors, morphology, read
from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = PREVIOUS.with_name("olmo3_vocab_tail_split_refinement")
REASSIGNMENTS = 6


def register():
    split = read(PREVIOUS / "protocol.json")
    previous = read(PREVIOUS / "result.json")
    if previous["protocol_sha256"] != sha256(PREVIOUS / "protocol.json"):
        raise ValueError("The previous fixed split result fingerprint changed")
    refs = [Path(__file__), Path("scripts/audit_olmo_split_tail_spectrum.py"), PREVIOUS / "protocol.json",
            PREVIOUS / "result.json", PREVIOUS / "source_equivalence.json"]
    spec = {"rank": list(RANKS), "group_rows": ROWS//2, "reassignments": REASSIGNMENTS,
            "factor_elements": (ROWS//2 + WIDTH) * sum(RANKS), "fewer_elements_than_shared512": split["old_minus_new"],
            "initial_partition": "Use same globally discarded axis, canonical orientation, stable row ID and median as prior.",
            "rule": "For each of six iterations, use residual squared norm to each FP32 principal subspace and assign "
                    "the 10,624 smallest (group0 residual minus group1 residual) rows to group0, remainder to group1. "
                    "PyTorch stable ties retain ascending original token ID order. Refit both uncentered PCA subspaces.",
            "endpoint": "FP32 PCA factors, BF16 storage/F32 product, and native BF16 product; no candidate, no forward, no data.",
            "inputs_verified_in_previous_spectrum": split["teacher_expected_sha256"],
            "references": {str(p): sha256(p) for p in refs}}
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "protocol.json"
    if path.exists() and read(path) != spec:
        raise ValueError("Changed the locked six-step weight-only geometry")
    if not path.exists():
        save(path, spec)
    return spec, split, previous


def fit_groups(weight, groups):
    directions = []
    for rank, rows in zip(RANKS, groups, strict=True):
        x = weight.index_select(0, rows)
        _, eig = torch.linalg.eigh(x.T @ x)
        directions.append(eig[:, -rank:].contiguous())
    return directions


def reconstruction_distances(weight, directions):
    energy = weight.square().sum(1)
    return [energy - (weight @ axes).square().sum(1) for axes in directions]


@torch.inference_mode()
def run(spec, split, previous, device):
    side_plan = read(Path("reports/query_compact/olmo3_vocab_tail_sides/plan.json"))
    ids = torch.tensor(side_plan["selected_ids"])
    if ids.shape != (ROWS,) or not ids.equal(ids.unique(sorted=True)):
        raise ValueError("Original logical IDs are not in stable order")
    embedding_file = Path(split["teacher_file"])
    with safe_open(embedding_file, framework="pt") as file:
        weight = file.get_slice(f"{PARAM}.weight")[:].index_select(0, ids).to(device, torch.float32)
    # The same source file was fully fingerprinted and checked against the official dense
    # embeddings in the immediately preceding scout. This run also proves its reproduced loss.
    total = weight.square().sum(dtype=torch.float64)
    _, eig = torch.linalg.eigh(weight.T @ weight)
    axis = eig[:, -513].contiguous()
    axis = axis * axis[axis.abs().argmax()].sign()
    init_order = (weight @ axis).argsort(stable=True)
    del eig
    groups = init_order.split(ROWS//2)
    directions = fit_groups(weight, groups)
    log = []
    prev_assignment = torch.zeros(ROWS, device=device, dtype=torch.bool)
    prev_assignment[groups[0]] = True
    for pass_no in range(REASSIGNMENTS+1):
        distance = reconstruction_distances(weight, directions)
        score = 100*float(sum(d[rows].sum(dtype=torch.float64) for d, rows in zip(distance, groups, strict=True))/total)
        if not pass_no:
            if abs(score - previous["global"]["split_fp32"]) > 0.001:
                raise ValueError("Did not reproduce the prior initial partition's FP32 weight loss")
            before_fit = score
            exchanged = 0
        else:
            if score > log[-1]["relative_fp32_squared_error"] + 0.001 or score > before_fit + 0.001:
                raise ValueError("The fixed balanced reassignment failed the objective monotonicity check")
        log.append({"iteration": pass_no, "relative_fp32_squared_error": score,
                    "new_assignment_old_subspaces_error": before_fit, "rows_changing_group": exchanged})
        print(log[-1], flush=True)
        if pass_no == REASSIGNMENTS:
            break
        order = (distance[0] - distance[1]).argsort(stable=True)
        groups = order.split(ROWS//2)
        assignment = torch.zeros_like(prev_assignment)
        assignment[groups[0]] = True
        exchanged = int((assignment != prev_assignment).sum())
        prev_assignment = assignment
        before_fit = 100*float(sum(d[rows].sum(dtype=torch.float64) for d, rows in zip(distance, groups, strict=True))/total)
        directions = fit_groups(weight, groups)
    losses = [torch.empty(ROWS, device=device) for _ in range(3)]
    for rows, directions_ in zip(groups, directions, strict=True):
        x = weight[rows]
        args = (x, x @ directions_, directions_.T.contiguous())
        for into, val in zip(losses, loss_vectors(*args), strict=True):
            into[rows] = val
    energy = weight.square().sum(1)
    tokenizer_file = next(p for p in split["references"] if p.endswith("/tokenizer.json"))
    tokenizer = Tokenizer.from_file(tokenizer_file)
    names = [morphology(tokenizer.decode([i], skip_special_tokens=False)) for i in ids.tolist()]
    cohorts = {"all": torch.ones_like(prev_assignment)}
    for name in sorted(set(names)):
        cohorts[name] = torch.tensor([n == name for n in names], device=device)
    endpoint = {}
    for cohort, mask in cohorts.items():
        denom = energy[mask].sum(dtype=torch.float64)
        fp32, stored, bf16 = (100*float(x[mask].sum(dtype=torch.float64)/denom) for x in losses)
        endpoint[cohort] = {"rows": int(mask.sum()), "low_projection_group_rows": int((mask & prev_assignment).sum()),
                            "fp32_relative_squared_error": fp32, "bf16_stored_relative_squared_error": stored,
                            "bf16_matmul_relative_squared_error": bf16}
    path = ROOT / "refinement_iterations.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    save(ROOT / "result.json", {"protocol_sha256": sha256(ROOT / "protocol.json"), "factor_elements": spec["factor_elements"],
                               "model_forwards": 0, "texts": 0, "iterations_csv_sha256": sha256(path), "endpoint": endpoint})
    print("Frozen final BF16 reconstruction", endpoint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:7")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    p, old, result = register()
    if args.action == "run":
        run(p, old, result, args.device)
