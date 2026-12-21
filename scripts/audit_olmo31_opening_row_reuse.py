"""Factor one LM-head row into its first-decision and later-generation uses."""

import argparse
import ast
import fcntl
import re
from contextlib import ExitStack
from pathlib import Path

import torch

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import eval_olmo31_output_contract as study
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = study.REPORT / "opening_row_reuse"
WORK = study.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
COHORT = "development"
FENCED = ("fenced", "fenced_break")
SOURCE = "math_forward"
READ = study.READ


def freeze():
    base = study.freeze()
    before = [study.REPORT / f"{SOURCE}_forced_{COHORT}_{view}.json" for view in FENCED]
    for old in before:
        q = READ(old)
        verify(study.LOCK, q["protocol_sha256"])
        verify(q["raw"], q["raw_sha256"])
    files = (Path(__file__), study.LOCK, study.ROWS, study.transplant.BUILD, *before)
    p = {"pins": {str(f): sha(f) for f in files}, "cohort": COHORT, "views": list(FENCED),
         "arms": ["math_row_after_opening", "math_row_first_eight_after_opening"],
         "target": base["targets"]["fenced"],
         "scope": "Equal development prompts and forced first fence token; no function text is provided. "
                  "Keep the edited row at prompt prefill. In the main control restore the original Math3.1 "
                  "row before the second output decision. A second control restores it only for the "
                  "next eight decisions before reinstating the edited row. No other row or logit is "
                  "altered in the intervention. Compare against frozen full edited-row trajectories."}
    if LOCK.exists() and READ(LOCK) != p:
        raise ValueError("The temporal-factorial control changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, p)
    return base, p


class TimedRowDecoder(SpliceDecoder):
    def __init__(self, net, edited, original, token, end_after, *args, **kwargs):
        super().__init__(net, *args, **kwargs)
        self.row = net.lm_head.weight[token]
        self.edited = edited
        self.original = original
        self.end_after = end_after
        self.steps = 0

    def prefill(self, seq, slots):
        self.steps = 0
        self.row.copy_(self.edited)
        return super().prefill(seq, slots)

    def step(self, tokens, lengths):
        self.steps += 1
        self.row.copy_(self.original if self.end_after is None or self.steps <= self.end_after else self.edited)
        return super().step(tokens, lengths)


def early_closure(tok, result):
    text = tok.decode(result["tokens"], skip_special_tokens=False)
    blocks = re.findall(r"```(?:python|py)[ \t]*\n([\s\S]*?)```", text, flags=re.IGNORECASE)
    if not blocks:
        return False
    try:
        body = ast.parse(blocks[0]).body
    except SyntaxError:
        return True
    return not any(
        isinstance(n, ast.FunctionDef) and any(
            not isinstance(s, ast.Pass) and not (
                isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, (str, type(Ellipsis)))
            ) for s in n.body
        ) for n in body
    )


@torch.inference_mode()
def run(base, p, device):
    spec = base["models"][SOURCE]
    net, tok = study.load(base, spec, device)
    token = p["target"]
    edited = net.lm_head.weight[token].clone()
    with ExitStack() as stack:
        checkpoint = Checkpoint(stack, base["models"]["math31"])
        original = checkpoint.tensor("lm_head.weight")[token].to(device)
    rows = READ(study.ROWS)[COHORT]
    shape = base["shape"][COHORT]
    for arm, duration in zip(p["arms"], (None, 8), strict=True):
        with decoder_layer_rope():
            native = TimedRowDecoder(net, edited, original, token, duration, batch=base["batch"],
                                     physical_batch=base["batch"], context=shape["context"], max_prompt=shape["prompt_width"])
            for view in FENCED:
                dest = REPORT/f"{arm}_{view}.json"
                if dest.exists():
                    v = READ(dest)
                    verify(LOCK, v["protocol_sha256"])
                    verify(v["raw"], v["raw_sha256"])
                    continue
                prior = READ(study.REPORT/f"{SOURCE}_forced_{COHORT}_{view}.json")
                original_trajectories = {q["id"]: q for q in READ(prior["raw"])}
                after = []
                for first in range(0, len(rows[view]), base["batch"]):
                    cases = rows[view][first:first+base["batch"]]
                    after.extend(study.packet(native, tok, cases, base, COHORT, True))
                gains = []
                for q in after:
                    before = original_trajectories[q["id"]]
                    if q["tokens"][:1] != before["tokens"][:1] or q["natural_opening"] != before["natural_opening"]:
                        raise ValueError("The opening state was not native-matched across the row replay")
                    if q["all_three"] and not before["all_three"]:
                        gains.append(q["id"])
                raw = WORK/dest.name
                study.SAVE(raw, after)
                data = {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw),
                        "count": len(after), "before": sum(r["all_three"] for r in original_trajectories.values()),
                        "after": sum(r["all_three"] for r in after), "gains": sorted(gains),
                        "before_exec": sum(r["correct"] for r in original_trajectories.values()),
                        "after_exec": sum(r["correct"] for r in after),
                        "before_closed_without_body": sum(early_closure(tok, x) for x in original_trajectories.values()),
                        "after_closed_without_body": sum(early_closure(tok, x) for x in after)}
                write_json(dest, data)
                print(arm, view, {k:v for k,v in data.items() if not k.endswith("sha256") and k!="raw"}, flush=True)
    net.lm_head.weight[token].copy_(edited)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan, pinned = freeze()
    if args.action == "freeze":
        print(sha(LOCK), flush=True)
    else:
        path = study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
        with path.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(plan, pinned, device)
