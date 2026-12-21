"""Measure base competition and the physical row's effect with the same BF16 prefill."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo31_clause_answer_boundary as boundary
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = boundary.REPORT / "opening_margin.json"
READ = boundary.READ


def prefill(native, rows, batch):
    output = []
    for start in range(0, len(rows), batch):
        pack = rows[start:start+batch]
        output.append(native.prefill([r["input_ids"] for r in pack], list(range(len(pack)))).clone())
    return torch.cat(output)


def readout(arr, target):
    other = arr.clone()
    other[:, target] = -float("inf")
    return arr[:, target].float(), other.max(1).values.float(), arr.argmax(1)


@torch.inference_mode()
def main(gpu):
    parent, p = boundary.freeze()
    if REPORT.exists():
        saved = READ(REPORT)
        verify(boundary.LOCK, saved["boundary_sha256"])
        return
    baseline, tuned = (p["models"][r] for r in ("fusion_parent", "fusion_unrestricted"))
    gpu = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(gpu)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(baseline["path"])
    for name, digest in baseline["shards"].items():
        verify(root / name, digest)
    loader = boundary.base.shared.state.ladder.ORACLE.BASE.common
    model = loader.load_model(root, gpu)
    target = parent["target"]
    row = model.lm_head.weight[target].clone()
    with ExitStack() as handles:
        head = Checkpoint(handles, tuned).tensor("lm_head.weight")
        base_head = Checkpoint(handles, baseline).tensor("lm_head.weight")
        for first in range(0, head.shape[0], 1024):
            last = min(first+1024, head.shape[0])
            differs = (head[first:last].view(torch.int16) != base_head[first:last].view(torch.int16)).any(1)
            if [first + i for i in differs.nonzero().flatten().tolist()] != (
                [target] if first <= target < last else []
            ):
                raise ValueError("The fitted artifact has a different output-row support")
        edited = head[target].to(gpu)
    clean, separated = READ(boundary.base.ROWS), READ(boundary.ROWS)
    findings = {}
    with decoder_layer_rope():
        for cohort, layout in p["shape"].items():
            b = parent["batch"]
            native = FixedShapeDecoder(model, batch=b, physical_batch=b, max_prompt=layout["prompt_width"],
                                       context=layout["context"])
            groups = {}
            for wording in ("original", "direct"):
                for a, cases in ((wording, clean[cohort][wording]), (wording+"_break", separated[cohort][wording+"_break"])):
                    model.lm_head.weight[target].copy_(row)
                    old = prefill(native, cases, b)
                    model.lm_head.weight[target].copy_(edited)
                    new = prefill(native, cases, b)
                    if (not torch.equal(old[:, :target], new[:, :target])
                            or not torch.equal(old[:, target+1:], new[:, target+1:])):
                        raise ValueError("Other native logits changed when replacing one output row")
                    before, rival, first = readout(old, target)
                    after, _, winner = readout(new, target)
                    result = {}
                    for i, q in enumerate(cases):
                        result[q["id"]] = {"original_margin": float(before[i]-rival[i]),
                                           "updated_margin": float(after[i]-rival[i]),
                                           "row_effect": float(after[i]-before[i]), "original_choice": int(first[i]),
                                           "updated_choice": int(winner[i]), "chosen_target": bool(winner[i]==target)}
                    groups[a] = result
                    print(cohort, a, "old margin", median(q["original_margin"] for q in result.values()),
                          "row effect", median(q["row_effect"] for q in result.values()),
                          "chosen", sum(r["chosen_target"] for r in result.values()), flush=True)
            findings[cohort] = groups
    write_json(REPORT, {"boundary_sha256": sha(boundary.LOCK), "unseeded_sha256": sha(boundary.base.LOCK),
                        "script_sha256": sha(Path(__file__)), "target": target, "paired": findings})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=6)
    arg = cli.parse_args()
    lease = boundary.base.shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{arg.gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        main(arg.gpu)
