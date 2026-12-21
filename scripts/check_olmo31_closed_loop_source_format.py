"""Measure format transfer on the same five official development functions."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_closed_loop_held as eval_held
from scripts import olmo31_fit_code_prefix_closed_loop as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "source_format_transfer"
WORK = fit.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
GROUP = "code_closed"
READ = eval_held.official.READ


def freeze():
    source = fit.freeze()
    prior = eval_held.freeze()
    build = READ(fit.BUILD)
    verify(fit.LOCK, build["protocol_sha256"])
    official = eval_held.official
    if LOCK.exists():
        p = READ(LOCK)
        for path, claimed in p["pins"].items():
            verify(Path(path), claimed)
        verify(ROWS, p["cases_sha256"])
        return p
    locked_ids = set(source["official_development_exclusions"])
    rows = [row for row in READ(official.CASES)[GROUP] if row["id"] in locked_ids]
    if len(rows) != len(locked_ids) or len(rows) != 5 or not build["checkpoints"]:
        raise ValueError("The same five registered source functions are required")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    fit.old.SAVE(ROWS, rows)
    p = {"pins": {str(q): sha(q) for q in (Path(__file__), fit.LOCK, fit.BUILD, eval_held.LOCK, official.CASES)},
         "cases_sha256": sha(ROWS), "shape": {GROUP: prior["shape"][GROUP]}, "stops": prior["stops"],
         "batch": prior["batch"], "parameters": source["parameters"], "models": prior["teacher_models"] | {
             role: v["model"] for role, v in build["checkpoints"].items()
         }, "scope": "Follow-up on the same five official development functions. Rerun all four already "
                     "frozen artifacts using the existing complete-program prompt and executable assertions. "
                     "The underlying functions are already used; only the request format is changed."}
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def run(p, role, device):
    path = REPORT / f"{role}.json"
    if path.exists():
        verify(LOCK, READ(path)["protocol_sha256"])
        verify(Path(READ(path)["raw"]), READ(path)["raw_sha256"])
        return
    spec = p["models"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    net = eval_held.official.BASE.common.load_model(root, device)
    if sum(w.numel() for w in net.parameters()) != p["parameters"]:
        raise ValueError("Format comparison must retain the same physical parameter count")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    result = eval_held.packet(net, tok, READ(ROWS), p, GROUP)
    raw = WORK / path.name
    fit.old.SAVE(raw, result)
    passed = {r["id"]: r["correct"] for r in result}
    write_json(path, {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw), "correct": passed})
    print(role, sum(passed.values()), len(passed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *eval_held.ROLES))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (fit.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(plan, args.role, device)
