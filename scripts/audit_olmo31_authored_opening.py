"""Test the delimiter intervention on the completed authored holdout."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_format_opening_dose as dose
from scripts import eval_olmo31_opening_readout as confirmation
from scripts.ifeval_run import sha, verify, write_json

REPORT = confirmation.REPORT / "authored_opening_oracle"
WORK = confirmation.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
READ = confirmation.READ
ROLES = ("code31", "math31")


def freeze():
    p = confirmation.freeze()
    evaluated = confirmation.REPORT / "authored_summary.json"
    verify(confirmation.LOCK, READ(evaluated)["protocol_sha256"])
    plan = {"pins": {str(q): sha(q) for q in (Path(__file__), dose.LOCK, confirmation.LOCK, evaluated)},
            "opening": READ(dose.LOCK)["opening"], "doses": [1, 3],
            "scope": "Post-evaluation diagnosis on the completed authored panel. Force only a formatting "
                     "delimiter on both untouched teachers. No changes to the evaluated checkpoints."}
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("Post-evaluation registration changed")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return p, plan


@torch.inference_mode()
def run(p, plan, role, device):
    spec = p["models"][role]
    path = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(path / name, digest)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    model = confirmation.archive.official.BASE.common.load_model(path, device)
    rows = [{"case": q} for q in confirmation.prompts("authored")["code_closed"]]
    s = p["shape"]["code_closed"]
    cfg = {"batch": p["batch"], "limits": {"code_closed": s["cap"]}, "stops": p["stops"]}
    outcomes = {}
    with decoder_layer_rope():
        native = SpliceDecoder(model, batch=p["batch"], physical_batch=p["batch"], context=s["context"],
                               max_prompt=s["prompt_width"])
        for n in plan["doses"]:
            seed = tuple(plan["opening"][:n])
            with patch.object(dose.base.old.REPLAY, "make_splice",
                              lambda *_, tokens=seed: dose.base.old.ForcedSeed(tokens)):
                scores = dose.base.old.REPLAY.release(native, tok, rows, "code_closed", cfg)
            if any(tuple(r["applied"]) != seed or tuple(r["tokens"][:n]) != seed for r in scores.values()):
                raise ValueError("Actual native generation missed the fixed delimiter")
            raw = WORK / f"{role}_{n}.json"
            dose.base.old.SAVE(raw, scores)
            outcomes[str(n)] = {"raw": str(raw), "sha256": sha(raw), "scored": len(scores),
                                "correct": sum(r["correct"] for r in scores.values()),
                                "strict": sum(r["strict"] for r in scores.values())}
            print(role, n, outcomes[str(n)]["correct"], flush=True)
    write_json(REPORT / f"{role}.json", {"protocol_sha256": sha(LOCK), "outcomes": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *ROLES))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    p, plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (dose.base.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(p, plan, args.role, device)
