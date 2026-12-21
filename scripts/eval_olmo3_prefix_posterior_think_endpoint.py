"""Run the unmodified Think endpoint on the new shared fusion panel."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_masked_probability_qk as cold
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts.ifeval_run import sha, verify, write_json

ROLE = "prefix_think"
LOCK = exp.REPORT / "prospective_think_protocol.json"


def freeze():
    p = cold.get_panel()
    if LOCK.exists():
        lock = exp.prior.read(LOCK)
        for name, digest in lock["pins"].items():
            verify(Path(name), digest)
        return lock
    model = exp.freeze()["sources"]["think"]
    tokenizer = Path(model["path"]) / "tokenizer.json"
    cfg = Path(model["path"]) / "config.json"
    paths = (Path(__file__), exp.LOCK, cold.LOCK, cold.REVIEW, tokenizer, cfg)
    lock = {"pins": {str(f): sha(f) for f in paths}, "model": model, "role": ROLE,
            "expected_inputs": p["sizes"], "scope": "Use the exact unmodified Think checkpoint. "
                     "Verify shared prompts and stop IDs on its released tokenizer. Generate with "
                     "the identical BF16 Flash KV native path and scoring on the frozen new panel."}
    write_json(LOCK, lock)
    return lock


@torch.inference_mode()
def run(gpu):
    plan = freeze()
    panel = cold.get_panel()
    path = Path(plan["model"]["path"])
    for part, digest in plan["model"]["shards"].items():
        verify(path / part, digest)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    reference = Tokenizer.from_file(str(Path(panel["models"]["mixed"]["path"]) / "tokenizer.json"))
    if any(tok.id_to_token(i) != reference.id_to_token(i) for i in panel["stops"]):
        raise ValueError("Think stop semantics differ from the frozen scorer")
    cases = exp.prior.read(cold.CASES)
    for domain, rows in cases.items():
        for row in rows:
            if tok.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError(f"Think input differs at {domain}/{row['id']}")
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    with (exp.WORK.parent.parent / f"cuda{gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        model = exp.prior.common.load_model(path, device)
        if sum(t.numel() for t in model.parameters()) != cold.BASE.PARAMETERS:
            raise ValueError("Unexpected physical teacher parameter inventory")
        for d in ("code", "math"):
            public = cold.REPORT / f"{ROLE}_{d}_completion.json"
            raw = cold.WORK / f"{ROLE}_{d}.json"
            if public.exists():
                data = exp.prior.read(public)
                verify(LOCK, data["endpoint_protocol_sha256"])
                verify(raw, data["raw_sha256"])
                continue
            print("start native Think", d, len(cases[d]), flush=True)
            out = exp.prior.generate(model, tok, panel | {"rows": cases}, ROLE, d, "shared")
            if len(out) != len(cases[d]) or {r["id"] for r in out} != {r["id"] for r in cases[d]}:
                raise ValueError("Native Think generation is missing held-out cases")
            exp.reserved.write_private(raw, {"rows": out})
            write_json(public, {"protocol_sha256": sha(cold.LOCK), "endpoint_protocol_sha256": sha(LOCK),
                                "raw_path": str(raw), "raw_sha256": sha(raw), "model": plan["model"], "n": len(out)})
            print("complete native Think", d, len(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.gpu is None:
        freeze()
    else:
        run(args.gpu)
