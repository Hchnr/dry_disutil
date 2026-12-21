"""Separate template KL from arithmetic problem text on unchanged cases."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import olmo_layer_rope
from scripts import audit_olmo31_ffn_rounding_interactions as audit
from scripts import olmo31_ffn_tie_rounding as trial
from scripts.ifeval_run import sha, write_json

REPORT = trial.REPORT / "prompt_template"


def freeze(plan):
    tok = Tokenizer.from_file(str(Path(plan["models"]["half"]["path"]) / "tokenizer.json"))
    cases = {q["id"]: q for q in trial.READ(trial.controls.panel.CASES)["math"]}
    groups = {}
    for row in plan["held"]["math"]:
        q = cases[row["id"]]
        prefix, suffix = q["prompt"].split(q["question"])
        if prefix.count("step by step. Give") != 1:
            raise ValueError("Original wrapper changed")
        wrappers = {
            "canonical": (prefix, suffix),
            "punctuation": (prefix.replace("step by step. Give", "step by step!\nGive"), suffix),
            "reworded": (("Show your steps to solve this math exercise. Put the exact final value on its own line "
                          "starting with Answer:.\n\n"), suffix),
            "question_first": ("", ("\n\nShow your reasoning. On the last line, write Answer: "
                                    "followed by the exact value.\n")),
        }
        for name, (head, tail) in wrappers.items():
            seq = tok.encode(head + q["question"] + tail, add_special_tokens=False)
            if name == "canonical" and seq.ids != q["input_ids"]:
                raise ValueError("Canonical IDs differ")
            stop = len(head) + len(q["question"])
            parts = [1 if len(head) <= lo < hi <= stop else 0 if
                     lo < hi and (hi <= len(head) or lo >= stop) else 2 for lo, hi in seq.offsets[1:]]
            groups.setdefault(name, []).append({"id": q["id"], "ids": seq.ids, "parts": parts})
    width = (max(len(row["ids"]) for docs in groups.values() for row in docs) + 63) // 64 * 64
    inputs = (Path(__file__), trial.LOCK, audit.OUT, trial.controls.panel.CASES)
    plan = {"pins": {str(p): sha(p) for p in inputs}, "width": width, "batch": 12, "groups": groups,
            "parts": ["template", "question", "boundary"],
            "scope": "Fixed weights and unchanged questions. Compare four author-written wrappers on supplied "
                     "prompt tokens. The post hoc test grades probability only, with no tuning or generation."}
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and trial.READ(lock) != plan:
        raise ValueError("Prompt protocol changed")
    if not lock.exists():
        write_json(lock, plan)
    return plan


def distribution(model, ids):
    with olmo_layer_rope(model, enabled=True):
        return model(ids, use_cache=False).logits.cpu()


@torch.inference_mode()
def run(device):
    plan = trial.freeze()
    protocol = freeze(plan)
    models = trial.stored_models(plan)
    xs = {name: torch.tensor([row["ids"] + [0] * (protocol["width"] - len(row["ids"])) for row in docs],
                             device=device) for name, docs in protocol["groups"].items()}
    teacher = []
    for role in ("code", "math31"):
        net = audit.load(models[role], device)
        teacher.append({name: distribution(net, x) for name, x in xs.items()})
        del net
    result = {}
    for role in ("half", *trial.CANDIDATES):
        net = audit.load(models[role], device)
        for name, x in xs.items():
            pred = distribution(net, x)
            for i, row in enumerate(protocol["groups"][name]):
                length = len(row["parts"])
                logs = [y[name][i, :length].to(device, torch.float64).log_softmax(-1) for y in teacher]
                a, b = logs
                target = torch.logaddexp(a, b) - torch.log(a.new_tensor(2.))
                z = pred[i, :length].to(device, torch.float64).log_softmax(-1)
                kl = (target.exp() * (target - z)).sum(-1)
                nll = -z.gather(-1, x[i, 1:length + 1, None]).flatten()
                groups = torch.tensor(row["parts"], device=device)
                stats = {}
                for part_id, part in enumerate(protocol["parts"]):
                    mask = groups == part_id
                    stats[part] = {"positions": int(mask.sum()), "kl_sum": float(kl[mask].sum()),
                                   "nll_sum": float(nll[mask].sum())}
                result.setdefault(name, {}).setdefault(row["id"], {})[role] = stats
        del net
        print(role, "four prompt formats captured", flush=True)
    write_json(REPORT / "results.json", {"protocol_sha256": sha(REPORT / "protocol.json"), "outcomes": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    args = parser.parse_args()
    with (trial.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(device)
