"""Reload both program-action checkpoints and let them run the original prompts."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import olmo31_natural_code_weight_transfer as fit
from scripts.ifeval_run import sha, verify, write_json

old, source = fit.old, fit.proofs


@torch.inference_mode()
def run(plan, role, device):
    report = old.READ(fit.BUILD)
    verify(fit.LOCK, report["protocol_sha256"])
    if report["checkpoints"] is None:
        raise ValueError("The physical writeback did not pass preflight")
    spec = report["checkpoints"][role]["model"]
    root = Path(spec["path"])
    for name, expected in spec["shards"].items():
        verify(root / name, expected)
    model = old.OLD.BASE.common.load_model(root, device)
    if sum(v.numel() for v in model.parameters()) != plan["parameters"]:
        raise ValueError("Physical model size differs")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    cohort = old.READ(source.panel.CASES)
    config = source.freeze()
    width = (max(len(q["input_ids"]) for q in cohort) + 63) // 64 * 64
    cap = (width + config["limits"][old.GROUP] + 127) // 128 * 128
    b = config["batch"]
    with decoder_layer_rope():
        native = SpliceDecoder(model, batch=b, physical_batch=b, context=cap, max_prompt=width)
        data = old.REPLAY.release(native, tok, [{"case": q, "common": [], "native_first": None, "donor_suffix": [],
                                                 "foil_suffix": []} for q in cohort], old.GROUP, config)
    intact = source.load_natural()
    summary = {}
    for qid, r in data.items():
        donor_path = plan["causal_prefixes"].get(qid)
        exact = None
        if donor_path is not None:
            n = sum(donor_path)
            exact = intact["code31"][qid]["tokens"][:n] == r["tokens"][:n]
        summary[qid] = {"correct": r["correct"], "anchor_correct": intact["anchor"][qid]["correct"],
                        "exact_donor_window": exact}
    raw = fit.WORK / f"{role}_development.json"
    old.SAVE(raw, data)
    write_json(fit.REPORT / f"{role}_development.json", {"protocol_sha256": sha(fit.LOCK),
               "build_sha256": sha(fit.BUILD), "raw": str(raw), "raw_sha256": sha(raw), "checkpoint": spec,
               "tested": len(summary), "correct": sum(x["correct"] for x in summary.values()), "cases": summary})
    print(role, summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("writeback", "reverse"))
    cli.add_argument("--gpu", type=int, default=0)
    a = cli.parse_args()
    p = fit.freeze()
    with (old.OLD.linear.WORK.parent / f"cuda{a.gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{a.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(p, a.role, device)
