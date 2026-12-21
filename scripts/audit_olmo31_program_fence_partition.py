"""Separate the original fence row from the static program-body update."""

import argparse
import fcntl
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import fit_olmo31_program_margins as study
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = study.REPORT/"fence_partition", study.WORK/"fence_partition"
LOCK, OUT = REPORT/"protocol.json", REPORT/"comparison.json"
TOKEN = 74694


@torch.inference_mode()
def run(source, plan, gpu):
    evidence = study.READ(study.BUILD)
    verify(study.LOCK, evidence["protocol_sha256"])
    verify(study.WEIGHTS, evidence["weights_sha256"])
    if not evidence["admitted"] or TOKEN not in evidence["support"]:
        raise ValueError("Expected the admitted code edit with its registered fence row")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    pins = (Path(__file__), study.LOCK, study.BUILD, study.WEIGHTS, study.dev.LOCK, study.branch.old.LOCK)
    scope = {"pins": {str(f): sha(f) for f in pins}, "fence_token": TOKEN,
             "scope": "Separate exactly the original fence output row and all other real rows. "
                      "Same physical dense parent and natural greedy generation on the released "
                      "development prompts only. No new weight fitting or change to model choice."}
    if LOCK.exists() and study.READ(LOCK) != scope:
        raise ValueError("The frozen program partition changed")
    if not LOCK.exists():
        write_json(LOCK, scope)
    if OUT.exists():
        verify(LOCK, study.READ(OUT)["protocol_sha256"])
        return
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    model, tok = study.branch.load(source, device)
    cases, reference, _, _ = study.source_records()
    head = model.lm_head.weight
    with safe_open(study.WEIGHTS, framework="pt", device="cpu") as f:
        ids = f.get_tensor("row_ids").to(device)
        forward = f.get_tensor(study.ROLES[0]).to(device)
    original = head[ids].clone()
    fence = ids == TOKEN
    results = {}
    for role, mask in (("fence_only", fence), ("all_except_fence", ~fence)):
        head[ids] = torch.where(mask[:,None], forward, original)
        metrics, raw = study.evaluate_source(model, tok, source, cases, reference)
        path = WORK/f"{role}.json"
        study.SAVE(path, raw)
        results[role] = {"scores": metrics, "raw": str(path), "raw_sha256": sha(path),
                         "squared_update": float((head[ids].float()-original.float()).square().sum())}
        print(role, metrics, flush=True)
    write_json(OUT, {"protocol_sha256": sha(LOCK), "matched_source": evidence["source_scores"][study.ROLES[0]],
                     "selected_ids": plan["selected_ids"], "results": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    src, fit_plan = study.freeze()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    with (study.dev.ROOT_WORK/f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(src,fit_plan,args.gpu)
