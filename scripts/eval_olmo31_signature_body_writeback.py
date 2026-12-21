"""Execute complete programs from a cold-loaded body-prefix writeback."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_paired_format_readout as evaluation
from scripts import olmo31_signature_body_eos_writeback as fit
from scripts.ifeval_run import sha, verify, write_json

BUILD = fit.REPORT / "construction.json"
GROUP = "code_full_b"
JUDGE = "code_closed"
READ = fit.READ


@torch.inference_mode()
def run(role, device):
    fit.freeze()
    p = evaluation.freeze()
    build = READ(BUILD)
    verify(fit.LOCK, build["protocol_sha256"])
    spec = p["fixed"][role] if role == "math31" else build["checkpoints"][role]
    path = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(path / name, digest)

    model = evaluation.native.official.BASE.common.load_model(path, device)
    if (sum(x.numel() for x in model.parameters()) != p["parameters"]
            or any(x.dtype != torch.bfloat16 for x in model.parameters())):
        raise ValueError("Different native parameter budget or precision")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    targets = {q["case"]["id"]: q["prefix"] for q in READ(fit.CASES)}
    rows = evaluation.prompts("new")[GROUP]
    shape = p | {"shape": {JUDGE: p["shape"]["new"][GROUP]}}
    records = []
    for start in range(0, len(rows), p["batch"]):
        block = rows[start:start + p["batch"]]
        if any(q["input_ids"] != tok.encode(q["prompt"], add_special_tokens=False).ids for q in block):
            raise ValueError("Native input IDs differ from the archived prompt")
        records.extend(evaluation.native.packet(model, tok, block, shape, JUDGE))
    if len(records) != len(rows) or {q["id"] for q in records} != {q["id"] for q in rows}:
        raise ValueError("Incomplete native execution panel")
    outcomes = {}
    for q in records:
        ident = q["id"]
        target = targets.get(ident)
        outcomes[ident] = {
            "fit_source": target is not None,
            "target_prefix": target is not None and q["tokens"][:len(target)] == target,
            "correct": q["correct"], "strict": q["strict"], "finish": q["finish"],
            "verdict": q["verdict"], "tokens": len(q["tokens"]),
        }
    raw = fit.WORK / f"autonomous_{role}.json"
    fit.CORE.old.SAVE(raw, records)
    write_json(fit.REPORT / raw.name, {
        "construction_sha256": sha(BUILD), "evaluation_sha256": sha(evaluation.LOCK),
        "script_sha256": sha(Path(__file__)), "checkpoint_shards": spec["shards"],
        "raw": str(raw), "raw_sha256": sha(raw), "outcomes": outcomes,
    })
    for name, selected in (("fit", True), ("earlier non-fit", False)):
        group = [q for q in outcomes.values() if q["fit_source"] == selected]
        print(role, name, "prefix", sum(q["target_prefix"] for q in group),
              "executed", sum(q["correct"] for q in group), "strict", sum(q["strict"] for q in group),
              "of", len(group), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("math31", "writeback", "reverse"))
    cli.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    with (fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(args.role, device)
