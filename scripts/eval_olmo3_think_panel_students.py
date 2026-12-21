"""Compare fixed dense students using the complete-teacher Think panel."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_think_closed_code_prompt as closed
from scripts import eval_olmo3_think_complementarity as panel
from scripts import olmo31_prompt_invariant_channel_map as student

io, trial, native = student.io, student.trial, student.native
REPORT = panel.REPORT / "dense_student_comparison"
WORK = panel.WORK / "dense_student_comparison"
LOCK = REPORT / "protocol.json"


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    p = student.freeze()
    ref = student.REPORT / "prompt_invariant.json"
    sources = (Path(__file__), student.LOCK, panel.LOCK, closed.LOCK, ref, Path(panel.__file__), Path(closed.__file__))
    plan = {"pins": {str(f): io.sha(f) for f in sources}, "roles": {"anchor": p["anchor"],
            "prompt_invariant": trial.read(ref)["model"]}, "scope": "Two already fixed, physically stored dense "
            "students. Match the complete-teacher shared-math and closed-code inputs, token limits, original "
            "native BF16 batch and strict scoring. Used to compare generalization outside previous author "
            "families. The teacher outcomes are known and neither student was fitted to these prompts."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan, role, device):
    primary = panel.freeze()
    secondary = closed.freeze(primary)
    info = plan["roles"][role]
    path = Path(info["path"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    model, _ = native.load_model(info, device)
    if sum(x.numel() for x in model.parameters()) != primary["params"]:
        raise ValueError("The physical student was not the same size")
    models = {"math": primary, "code": primary | {"rows": {"code": secondary["rows"]}, "caps": {"code": secondary["cap"]}}}
    results = {}
    for d, p in models.items():
        for row in p["rows"][d]:
            if tok.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError(f"Student tokenizer changes the comparison for {d}/{row['id']}")
        scored = panel.generate(model, tok, p, role, d, "shared")
        raw = WORK / f"{role}_{d}.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "role": role, "domain": d, "rows": scored})
        results[d] = {"correct": sum(r["correct"] for r in scored), "strict": sum(r["strict"] for r in scored),
                      "eos": sum(r["finish"] == "eos" for r in scored), "rows": len(scored), "raw_sha256": io.sha(raw)}
        print(role, d, results[d], flush=True)
    io.write_json(REPORT / f"{role}.json", {"protocol_sha256": io.sha(LOCK), "role": role, "domains": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("anchor", "prompt_invariant", "freeze"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    if args.role != "freeze":
        with (WORK.parent.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            run(plan, args.role, device)
