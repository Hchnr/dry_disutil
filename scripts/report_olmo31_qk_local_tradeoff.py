"""Measure unscaled local effects of the already frozen Q/K exchanges."""

import argparse
import fcntl

import torch
from safetensors import safe_open

from scripts import calibrate_olmo31_qk_plane_exchange as c
from scripts import export_olmo31_qk_plane_exchange as export
from scripts.ifeval_run import sha, verify, write_json


@torch.inference_mode()
def report(gpu):
    frozen = c.freeze()
    selection = c.READ(c.MASKS)
    verify(export.SELECTION_LOCK, selection["selection_protocol_sha256"])
    chosen = selection["exchanges"]
    spec = c.READ(export.SELECTION_LOCK)
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    before = {}
    improvement = {}
    layers = {}
    for role, entries in chosen.items():
        for row in entries:
            layers.setdefault(row["layer"], {}).setdefault(row["head"], {})[role] = (row["restore"], row["evict"])
    if any(set(x) != set(chosen) for heads in layers.values() for x in heads.values()):
        raise ValueError("Frozen candidates have different layer/head quotas")
    lease_path = c.native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        for domain, rows in spec["records"].items():
            improvement[domain] = {r: torch.zeros(2, dtype=torch.float64) for r in chosen}
            before[domain] = 0.0
            if len(rows) != frozen["fit_per_domain"]:
                raise ValueError("All originally fitted trace batches must appear")
            for record in rows:
                verify(record["path"], record["sha256"])
                with safe_open(record["path"], framework="pt", device="cpu") as tape:
                    queries = tape.get_tensor("queries")
                    before[domain] += float(tape.get_tensor("baseline_kl").sum())
                    for layer, heads in layers.items():
                        keys = ("q", "k", "restoreq", "restorek", "denseq", "densek", "v", "reverse", "geometry")
                        tensors = {k: tape.get_tensor(f"{layer}/{k}") for k in keys}
                        z, current, teacher, benefit, _, scale = c.distribution(tensors, queries, device)
                        for head, candidates in heads.items():
                            scores = export.exact_softmax_swaps(
                                z, current, teacher, benefit, scale, head, list(candidates.values())
                            )
                            for role, score in zip(candidates, scores, strict=True):
                                improvement[domain][role] += score
    result = {}
    for domain, scores in improvement.items():
        n = len(spec["records"][domain])
        result[domain] = {r: {"linearized_next_action_loss_gain": float(s[0]) / n,
                              "mean_1024_heads_attention_kl_before": before[domain] / (n * 1024),
                              "mean_1024_heads_attention_kl_after": (before[domain] - float(s[1])) / (n * 1024)}
                          for r, s in scores.items()}
    write_json(c.REPORT / "local_tradeoff.json", {"protocol_sha256": sha(c.LOCK), "choices_sha256": sha(c.MASKS),
                                                "fit_history_replay_only": True, "data": result})
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=5)
    report(cli.parse_args().gpu)
