"""Compare paired and unrestricted formatting updates on new underlying tasks."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_closed_loop_held as native
from scripts import fit_olmo31_paired_format_readout as fit
from scripts import olmo31_paired_prompt_new_tasks as fresh
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "evaluation"
WORK = fit.WORK / "evaluation"
LOCK = REPORT / "protocol.json"
READ = fit.READ
BASELINES = ("code31", "math31", "single_code", "fusion_parent")
DYNAMIC = {
    "code_unrestricted": ("code", "unrestricted_fitted"),
    "code_paired": ("code", "paired_fitted"),
    "fusion_unrestricted": ("fusion", "unrestricted_fitted"),
    "fusion_paired": ("fusion", "paired_fitted"),
}


def code_judge(group):
    if group.startswith("math"):
        return "math_canonical"
    return "code_completion" if group in ("code_signature", "code_completion") else "code_closed"


def prompts(panel):
    return READ(fresh.ROWS if panel == "new" else native.ROWS)


def freeze():
    p = fit.freeze()
    author = fresh.freeze()
    prior = native.freeze()
    old = READ(fit.previous.BUILD)
    verify(fit.previous.LOCK, old["protocol_sha256"])
    files = (Path(__file__), fit.LOCK, fresh.LOCK, fresh.ROWS, native.LOCK, native.ROWS, fit.previous.BUILD)
    if LOCK.exists():
        q = READ(LOCK)
        for path, digest in q["pins"].items():
            verify(Path(path), digest)
        return q
    specs = {}
    for group, rows in prompts("new").items():
        max_prompt = ((max(len(q["input_ids"]) for q in rows)+63)//64)*64
        limit = {"code_closed": 1024, "code_completion": 512, "math_canonical": 2048}[code_judge(group)]
        specs[group] = {"prompt_width": max_prompt, "cap": limit, "context": (max_prompt+limit+127)//128*128}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    q = {"pins": {str(v): sha(v) for v in files}, "batch": 8, "parameters": p["parameters"],
         "target": p["target"], "stops": p["stops"], "shape": {"new": specs, "official": prior["shape"]},
         "fixed": prior["teacher_models"] | {"single_code": old["models"]["writeback"],
                                             "fusion_parent": p["models"]["fusion"]},
         "dynamic": DYNAMIC, "new_counts": author["counts"],
         "scope": "Frozen before this evaluation. Evaluate the fitted-margin representatives in both "
                  "geometries when they satisfy the preregistered source guard; do not select alternatives "
                  "after opening results. Compare on both unseen full-code wordings, bare signature, "
                  "and two mathematical prompts. Official archive is a preregistered replication panel."}
    write_json(LOCK, q)
    return q


def spec_for(p, role):
    if role in p["fixed"]:
        return p["fixed"][role]
    anchor, name = p["dynamic"][role]
    receipt = fit.REPORT / f"{anchor}.json"
    b = READ(receipt)
    verify(fit.LOCK, b["protocol_sha256"])
    if name not in b["models"]:
        raise ValueError(f"{role} did not meet the prospective source guard")
    return b["models"][name]


@torch.inference_mode()
def run(p, panel, role, device):
    model_spec = spec_for(p, role)
    root = Path(model_spec["path"])
    for name, digest in model_spec["shards"].items():
        verify(root / name, digest)
    model = native.official.BASE.common.load_model(root, device)
    if sum(q.numel() for q in model.parameters()) != p["parameters"]:
        raise ValueError("Wrong physical parameter count")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    exposed, private = REPORT / panel / role, WORK / panel / role
    exposed.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    for group, slots in prompts(panel).items():
        judge = code_judge(group)
        shape = p | {"shape": {judge: p["shape"][panel][group]}}
        for begin in range(0, len(slots), p["batch"]):
            name = f"{group}_{begin:02d}.json"
            receipt, raw = exposed / name, private / name
            if receipt.exists():
                seen = READ(receipt)
                verify(LOCK, seen["protocol_sha256"])
                verify(raw, seen["sha256"])
                if seen["model"] != model_spec:
                    raise ValueError("Found an output from another physical checkpoint")
                continue
            scored = native.packet(model, tok, slots[begin:begin+p["batch"]], shape, judge)
            fit.CORE.old.SAVE(raw, scored)
            write_json(receipt, {"protocol_sha256": sha(LOCK), "raw": str(raw), "sha256": sha(raw),
                                 "model": model_spec})
            criterion = "strict" if group.startswith("math") else "correct"
            print(panel, role, group, begin, sum(q[criterion] for q in scored), len(scored), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *BASELINES, *DYNAMIC))
    parser.add_argument("--panel", choices=("new", "official"), default="new")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(plan, args.panel, args.role, device)
