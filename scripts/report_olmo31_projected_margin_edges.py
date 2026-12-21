"""Audit what the two BF16 correction arms did to old compact arithmetic margins."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import fit_olmo31_projected_math_margin_transport as fit
from scripts.ifeval_run import sha, verify, write_json


def weights(record, rows, device):
    verify(record["weights"], record["weights_sha256"])
    with safe_open(record["weights"], framework="pt", device="cpu") as table:
        if not table.get_tensor("row_ids").equal(rows.cpu()):
            raise ValueError("Expected identical head support for all three correction arms")
        return table.get_tensor("rows").to(device)


@torch.inference_mode()
def run(gpu):
    source, _, seed, method = fit.freeze()
    roles = {"prior_projection": seed}
    for role in fit.ROLES:
        path = fit.REPORT / f"{role}.json"
        roles[role] = fit.READ(path)
        verify(fit.LOCK, roles[role]["protocol_sha256"])
        if not roles[role]["admitted"]:
            raise ValueError("Only compare physically fitted and admitted correction arms")
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    base = source["parent"]
    root = Path(base["path"])
    inventory = fit.READ(root / "model.safetensors.index.json")["weight_map"]
    shard = inventory["lm_head.weight"]
    verify(root / shard, base["shards"][shard])
    with safe_open(root / shard, framework="pt", device="cpu") as frozen:
        head = frozen.get_tensor("lm_head.weight").to(device)
    rows = torch.tensor(seed["support"], device=device)
    original = head[rows].clone()
    models = {role: weights(desc, rows, device) for role, desc in roles.items()}
    audit = {}
    for size in fit.capture.PARENTS:
        for group in fit.capture.GROUPS:
            source_receipt = fit.REPORT / f"{size}_{group}_capture.json"
            tape = fit.READ(source_receipt)
            verify(fit.capture.LOCK, tape["protocol_sha256"])
            verify(tape["bundle"], tape["bundle_sha256"])
            with safe_open(tape["bundle"], framework="pt", device="cpu") as archive:
                h, native = (archive.get_tensor(k).to(device) for k in ("hidden", "related"))
            head[rows] = original
            reference, ids = fit.SOLVER.full_competition(h, head, rows)
            fit.verify_tape(reference, ids, native)
            target = native[:, -4].long()
            pos = ids.eq(target[:, None]).int().argmax(1)
            pair_floor = fit.math_pairs(reference, ids, pos, len(rows), method["near_math_margin"],
                                        method["retained_margin_fraction"])
            windows = [(span["offset"], span["offset"] + span["states"]) for span in tape["spans"]]
            by_model = {}
            for role, value in models.items():
                head[rows] = value
                score = fit.SOLVER.shared_scores(h, head, rows, reference)
                wrong = fit.SOLVER.winner_positions(score, ids) != target
                violations = pair_floor > (score.gather(1, pos[:, None]) - score)
                by_model[role] = {"wrong_native_head_states": int(wrong.sum()),
                                  "original_strict_paths_with_any_flip": sum(bool(wrong[lo:hi].any()) for lo, hi in windows),
                                  "pair_margin_erosions": int(violations.sum())}
            audit[f"{size}_{group}"] = {"source_sha256": sha(source_receipt), "strict_states": len(h),
                                         "strict_trajectories": len(windows),
                                         "near_margin_pairs": int(torch.isfinite(pair_floor).sum()), "roles": by_model}
    output = fit.REPORT / "actual_margin_edges.json"
    write_json(output, {"method_sha256": sha(fit.LOCK), "data": audit,
                        "scope": "No prospective input or result. Compare exact native readout scores on the same "
                        "original successful development trajectories after changing only the BF16 head."})
    print(output, sha(output), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=3)
    args = cli.parse_args()
    lease_path = Path(f"/tmp/dry_disutil_20261218/cuda{args.gpu}.lease")
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        run(args.gpu)
