"""Test one and three formatting tokens, with no program content."""

import argparse
import fcntl
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_cross_format_body as base
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = base.REPORT / "opening_dose", base.WORK / "opening_dose"
LOCK = REPORT / "protocol.json"
READ = base.READ
DOSES = (1, 3)


def freeze():
    p = base.freeze()
    reference = {}
    pins = [Path(__file__), base.LOCK, base.ROWS]
    for role in base.ROLES:
        path = base.REPORT / f"{role}_natural.json"
        q = READ(path)
        verify(base.LOCK, q["protocol_sha256"])
        raw = Path(q["raw"])
        verify(raw, q["raw_sha256"])
        pins.extend((path, raw))
        reference[role] = READ(raw)
    tok = Tokenizer.from_file(str(Path(p["roles"]["anchor"]["path"]) / "tokenizer.json"))
    opening = tok.encode("```python\n", add_special_tokens=False).ids
    if len(opening) != 3 or any(r["tokens"][:3] != opening for r in reference["anchor"].values()):
        raise ValueError("Opening does not match the observed Math3.1 delimiters")
    plan = {"pins": {str(path): sha(path) for path in pins}, "opening": opening, "doses": list(DOSES),
            "admission": 3, "scope": "Force only the first one or all three fenced opening tokens on the "
            "original Code3.1 model. Same-dose control copies its own original first tokens."}
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("Opening experiment changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return p, plan, reference["code31"]


@torch.inference_mode()
def run(p, plan, reference, device):
    spec = p["roles"]["code31"]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    net = base.held.official.BASE.common.load_model(root, device)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    cases = READ(base.ROWS)
    groups = defaultdict(list)
    for q in cases:
        groups[q["source"]].append(q)
    width = max(512, ((max(len(q["case"]["input_ids"]) for q in cases)+63)//64)*64)
    context = (width+p["limits"]["code_closed"]+127)//128*128
    combined = {}
    with decoder_layer_rope():
        dec = SpliceDecoder(net, batch=8, physical_batch=8, max_prompt=width, context=context)
        for dose in DOSES:
            for role in ("style", "natural"):
                tag = f"{role}_{dose}"
                receipt, raw = REPORT / f"{tag}.json", WORK / f"{tag}.json"
                if receipt.exists():
                    previous = READ(receipt)
                    verify(LOCK, previous["protocol_sha256"])
                    verify(raw, previous["raw_sha256"])
                    combined[tag] = previous["scores"]
                    continue
                stored = {}
                for rows in groups.values():
                    keys = [q["case"]["id"] for q in rows]
                    seeds = {key: (plan["opening"] if role == "style" else reference[key]["tokens"])[:dose]
                             for key in keys}
                    pick = lambda row, *_, known=seeds: base.old.ForcedSeed(tuple(known[row["case"]["id"]]))
                    with patch.object(base.old.REPLAY, "make_splice", pick):
                        scored = base.old.REPLAY.release(dec, tok, rows, "code_closed", p)
                    for key, got in scored.items():
                        if got["applied"] != seeds[key] or got["tokens"][:dose] != seeds[key]:
                            raise ValueError("Actual program missed the finite opening")
                        if role == "natural" and got["tokens"] != reference[key]["tokens"]:
                            raise ValueError("Same-dose native control did not reproduce the archive")
                    stored |= scored
                base.old.SAVE(raw, stored)
                short = {k: {h: row[h] for h in ("correct", "strict", "finish", "margins")}
                         for k, row in stored.items()}
                combined[tag] = short
                write_json(receipt, {"protocol_sha256": sha(LOCK), "raw": str(raw),
                                     "raw_sha256": sha(raw), "scores": short})
                print(tag, sum(q["correct"] for q in short.values()), flush=True)
    qualified = [dose for dose in DOSES if sum(q["correct"] for q in combined[f"style_{dose}"].values())
                 >= plan["admission"]]
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "admitted_doses": qualified, "arms": combined})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    p, plan, ref = freeze()
    if args.action == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (base.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cuda = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(cuda)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(p, plan, ref, cuda)
