"""Compare shared and median-split embedding spectra without running a language model."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save

PRIOR = Path("reports/query_compact/olmo3_vocab_tail_sides")
ROOT = PRIOR.with_name("olmo3_vocab_tail_split_spectrum")
ENTITY = Path("/tmp/dry_disutil_20261218/olmo3_vocab_tail_sides/input")
PARAM = "model.embed_tokens"
OLD_RANK, RANKS, ROWS, WIDTH = 512, (440, 441), 21248, 4096


def read(path):
    return json.loads(path.read_text())


def lock():
    prior = read(PRIOR / "plan.json")
    receipt = read(PRIOR / "input.json")
    old = OLD_RANK * (ROWS + WIDTH)
    new = sum(RANKS) * (ROWS//2 + WIDTH)
    spec = {"rows": ROWS, "width": WIDTH, "old_rank": OLD_RANK,
            "balanced_group_rows": ROWS//2, "new_ranks": list(RANKS),
            "old_factor_elements": old, "new_factor_elements": new,
            "old_minus_new": old-new,
            "rule": "Canonical sign on largest absolute loading of the first discarded global principal axis "
                    "(513th by descending eigenvalue), stable sort selected rows by its raw signed projection cut at exact median, "
                    "lower half gets rank440 and upper half gets rank441. One partition, independent raw uncentered SVD per half.",
            "quantization_rule": "Same FP32 spectral solve and unscaled projection factors as the published global model. "
                                 "Compare FP32, the same factors stored BF16 and contracted FP32, and actual BF16 multiplication.",
            "buckets": "Raw logical token ID decoded alone. Replacement character first; then stripped non-ASCII, "
                       "ASCII containing a digit, ASCII containing an alphabetic character, and remaining ASCII.",
            "teacher_file": str(Path(prior["baseline"]) / "model.safetensors"),
            "teacher_expected_sha256": prior["source_weights_sha256"],
            "published_factor_file": str(ENTITY / "model.safetensors"),
            "published_factor_sha256": receipt["weight_sha256"],
            "references": {str(x): sha256(x) for x in (
                Path(__file__), PRIOR / "plan.json", PRIOR / "input.json", ENTITY / "mapping.json", ENTITY / "tokenizer.json",
            )}}
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "protocol.json"
    if path.exists() and read(path) != spec:
        raise ValueError("The pre-registered geometry or inputs changed")
    if not path.exists():
        save(path, spec)
    return spec, prior


def morphology(piece):
    core = piece.strip()
    if "\ufffd" in piece:
        return "replacement"
    if core and not core.isascii():
        return "non_ascii"
    if any(x.isdigit() for x in core):
        return "ascii_digit"
    if any(x.isalpha() for x in core):
        return "ascii_alpha"
    return "ascii_other"


def basis_fit(x, vectors):
    coefficients = x @ vectors
    return coefficients, vectors.T.contiguous()


def loss_vectors(x, c, b):
    fp32 = (x - c @ b).square().sum(1)
    cq, bq = c.to(torch.bfloat16), b.to(torch.bfloat16)
    stored = (x - cq.float() @ bq.float()).square().sum(1)
    rounded = (x - (cq @ bq).float()).square().sum(1)
    return fp32, stored, rounded


@torch.inference_mode()
def run(spec, prior, device):
    for file, checksum in ((spec["teacher_file"], spec["teacher_expected_sha256"]),
                           (spec["published_factor_file"], spec["published_factor_sha256"])):
        if sha256(file) != checksum:
            raise ValueError(f"The frozen checkpoint checksum did not match {file}")
    ids = torch.tensor(prior["selected_ids"])
    if ids.shape != (ROWS,) or not ids.equal(ids.unique(sorted=True)):
        raise ValueError("Unexpected published embedding-tail rows")
    with safe_open(spec["teacher_file"], framework="pt") as file:
        x = file.get_slice(f"{PARAM}.weight")[:].index_select(0, ids).to(device, torch.float32)
    with safe_open(spec["published_factor_file"], framework="pt") as file:
        old_b = file.get_tensor(f"{PARAM}.basis").to(device)
        old_c = file.get_tensor(f"{PARAM}.coefficients").to(device)
    if old_b.shape != (OLD_RANK, WIDTH) or old_c.shape != (ROWS, OLD_RANK):
        raise ValueError("Unexpected original shared rank512 embedding factors")
    print("Exact original selected tail and archived rank512 verified", x.shape, flush=True)
    _, eigen = torch.linalg.eigh(x.T @ x)
    g, axis = eigen[:, -OLD_RANK:].contiguous(), eigen[:, -OLD_RANK-1].contiguous()
    orient = axis[axis.abs().argmax()].sign()
    score = x @ (orient * axis)
    order = score.argsort(stable=True)
    del eigen
    old_fp, fresh_old_q, fresh_old_round = loss_vectors(x, *basis_fit(x, g))
    old_stored = (x - old_c.float() @ old_b.float()).square().sum(1)
    old_rounded = (x - (old_c @ old_b).float()).square().sum(1)
    energy = x.square().sum(1)
    assignment = torch.empty_like(order, dtype=torch.int)
    new = [torch.empty_like(energy) for _ in range(3)]
    for group, (rank, members) in enumerate(zip(RANKS, order.split(ROWS//2), strict=True)):
        assignment[members] = group
        sub = x[members]
        _, direction = torch.linalg.eigh(sub.T @ sub)
        vecs = direction[:, -rank:].contiguous()
        for dest, loss in zip(new, loss_vectors(sub, *basis_fit(sub, vecs)), strict=True):
            dest[members] = loss
        print("Fit split group", group, len(members), rank, flush=True)
    terms = {"old_fp32": old_fp, "old_archived_bf16_stored": old_stored, "old_archived_bf16_matmul": old_rounded,
             "old_refit_bf16_stored": fresh_old_q, "old_refit_bf16_matmul": fresh_old_round,
             "split_fp32": new[0], "split_bf16_stored": new[1], "split_bf16_matmul": new[2]}
    tok = Tokenizer.from_file(str(ENTITY / "tokenizer.json"))
    label = [morphology(tok.decode([i], skip_special_tokens=False)) for i in ids.tolist()]
    buckets = {"all": torch.ones_like(energy, dtype=torch.bool), "low_projection_half": assignment == 0,
               "high_projection_half": assignment == 1}
    for item in sorted(set(label)):
        buckets[item] = torch.tensor([other == item for other in label], device=device)
    summary = []
    for name, mask in buckets.items():
        denom = energy[mask].sum(dtype=torch.float64)
        row = {"cohort": name, "rows": int(mask.sum()),
               "low_projection_rows": int((mask & (assignment == 0)).sum()),
               **{key: 100*float(v[mask].sum(dtype=torch.float64)/denom) for key, v in terms.items()}}
        row["split_minus_global_bf16_pp"] = row["split_bf16_stored"]-row["old_archived_bf16_stored"]
        summary.append(row)
    with (ROOT / "relative_weight_error.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    counts = Counter(zip(assignment.cpu().tolist(), label, strict=True))
    save(ROOT / "result.json", {"protocol_sha256": sha256(ROOT / "protocol.json"), "global": summary[0],
         "character_buckets_by_split": {f"{g} {key}": val for (g, key), val in counts.items()},
         "frozen_single_partition": True, "model_forwards": 0, "texts": 0,
         "relative_weight_error_csv_sha256": sha256(ROOT / "relative_weight_error.csv")})
    print(summary[0], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:7")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    protocol, previous = lock()
    if args.action == "run":
        run(protocol, previous, args.device)
