"""Cold-run native math and code from the independent student directory."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_clause_official_boundary as official
from scripts import eval_olmo31_transplanted_row_math as math
from scripts import export_olmo31_math_row_student as package
from scripts.ifeval_run import sha, verify, write_json

OUT = package.RECEIPT.with_name("portable_smoke.json")
ROLE = "math_forward"


def reference(study, lock, rows):
    p = official.READ(study)
    verify(lock, p["protocol_sha256"])
    digest_key = "raw_sha256" if "raw_sha256" in p else "sha256"
    verify(p["raw"], p[digest_key])
    wanted = {q["id"] for q in rows}
    result = {q["id"]: q for q in official.READ(p["raw"]) if q["id"] in wanted}
    if set(result) != wanted:
        raise ValueError("Cannot pair the portable end-to-end outputs")
    return result


@torch.inference_mode()
def run(gpu):
    proof = official.READ(package.RECEIPT)
    verify(package.origin.BUILD, proof["source_construction_sha256"])
    root = Path(proof["path"])
    if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("All portable checkpoint assets must be materialized files")
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    parent, public = official.freeze()
    api = official.EVAL.native
    model = api.official.BASE.common.load_model(root, device)
    tok = Tokenizer.from_file(str(root/"tokenizer.json"))
    if sum(x.numel() for x in model.parameters()) != proof["parameters"]:
        raise ValueError("Cold-loaded portable parameter count differs")
    batch = parent["batch"]
    code = "direct_break"
    arithmetic = "math_canonical"
    groups = (
        (arithmetic, "math_canonical", official.EVAL.prompts("official")[arithmetic][:batch],
         parent["shape"]["official"][arithmetic],
         math.REPORT/"official"/ROLE/f"{arithmetic}_00.json", math.LOCK),
        (code, "code_closed", official.READ(official.ROWS)["official"][code][:batch],
         public["shape"]["official"], math.row.REPORT/"official"/f"{ROLE}_official_{code}.json", math.row.LOCK),
    )
    outcomes = {}
    for label, judge, rows, shape, previous, lock in groups:
        expected = reference(previous, lock, rows)
        plan = parent | {"shape": {judge: shape}}
        raw = api.packet(model, tok, rows, plan, judge)
        if len(raw) != len(expected) or any(
            any(q[k] != expected[q["id"]][k] for k in ("tokens", "finish", "correct", "strict")) for q in raw
        ):
            raise ValueError("The independently loaded student changed native outputs")
        outcomes[label] = {"compared": len(raw), "exact": len(raw), "strict": sum(q["strict"] for q in raw),
                           "reference_sha256": sha(previous)}
        print(label, outcomes[label], flush=True)
    write_json(OUT, {"portable_receipt_sha256": sha(package.RECEIPT), "file": str(root),
                     "parameters": proof["parameters"], "outcomes": outcomes})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    path = official.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
    with path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        run(args.gpu)
