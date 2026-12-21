"""Post-evaluation prefix intervention and logit audit on the two new formats."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import eval_olmo31_paired_format_readout as evaluation
from scripts import fit_olmo31_paired_format_readout as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = evaluation.REPORT / "format_diagnostic"
WORK = evaluation.WORK / "format_diagnostic"
LOCK = REPORT / "protocol.json"
FORMATS = ("code_full_a", "code_full_b")
READ = evaluation.READ


def freeze():
    p = evaluation.freeze()
    pins = [Path(__file__), evaluation.LOCK, fit.REPORT / "fusion.json"]
    for group in FORMATS:
        for role in ("fusion_parent", "fusion_unrestricted"):
            inputs = evaluation.prompts("new")[group]
            for i in range(0, len(inputs), p["batch"]):
                path = evaluation.REPORT / "new" / role / f"{group}_{i:02d}.json"
                verify(evaluation.LOCK, READ(path)["protocol_sha256"])
                pins.append(path)
    plan = {"pins": {str(q): sha(q) for q in pins}, "scope": "Post-evaluation, compare first-token margins "
            "of both fixed fusion checkpoints and force only the three output-format tokens on the parent. "
            "No code content, model-selection signal, or fit change."}
    if LOCK.exists() and READ(LOCK) != plan:
        raise ValueError("The format diagnosis changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, plan)
    return p


@torch.inference_mode()
def run(p, device):
    anchor = evaluation.spec_for(p, "fusion_parent")
    edited = evaluation.spec_for(p, "fusion_unrestricted")
    root = Path(anchor["path"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    net = evaluation.native.official.BASE.common.load_model(root, device)
    cases = evaluation.prompts("new")
    target = p["target"]
    stops = set(p["stops"])
    original = net.lm_head.weight[target].detach().clone()
    opening = tok.encode("```python\n", add_special_tokens=False).ids
    if len(opening) != 3 or opening[0] != target:
        raise ValueError("Diagnostic uses a different delimiter")
    with ExitStack() as stack:
        old = fit.CORE.Checkpoint(stack, anchor)
        new = fit.CORE.Checkpoint(stack, edited)
        if not torch.equal(old.tensor(fit.previous.KEY)[target].to(device), original):
            raise ValueError("Native parent did not load the frozen opening row")
        row = new.tensor(fit.previous.KEY)[target].to(device)
    outcomes = {}
    for group in FORMATS:
        items = cases[group]
        net.lm_head.weight[target].copy_(original)
        before = fit.previous.metrics(net, items, target, 1, stops)
        net.lm_head.weight[target].copy_(row)
        after = fit.previous.metrics(net, items, target, 1, stops)
        gains = {}
        for a, b in zip(before, after, strict=True):
            if a["id"] != b["id"] or not torch.equal(a["hidden"], b["hidden"]):
                raise ValueError("A fixed-history prefill changed upstream of the output row")
            gains[a["id"]] = {"before": a["margin"], "after": b["margin"],
                              "opening": b["winner"] == target}
        net.lm_head.weight[target].copy_(original)
        s = p["shape"]["new"][group]
        cfg = {"batch": p["batch"], "stops": p["stops"], "limits": {"code_closed": s["cap"]}}
        with decoder_layer_rope(), patch.object(fit.CORE.old.REPLAY, "make_splice",
                                                 lambda *_: fit.CORE.old.ForcedSeed(tuple(opening))):
            dec = SpliceDecoder(net, batch=p["batch"], physical_batch=p["batch"],
                                context=s["context"], max_prompt=s["prompt_width"])
            result = fit.CORE.old.REPLAY.release(dec, tok, [{"case": q} for q in items], "code_closed", cfg)
        if any(v["applied"] != opening or v["tokens"][:3] != opening for v in result.values()):
            raise ValueError("The diagnostic did not apply exactly the registered delimiter")
        raw = WORK / f"{group}.json"
        fit.CORE.old.SAVE(raw, result)
        outcomes[group] = {"margins": gains, "raw": str(raw), "raw_sha256": sha(raw),
                           "median_before": median(q["before"] for q in gains.values()),
                           "median_after": median(q["after"] for q in gains.values()),
                           "median_shift": median(q["after"]-q["before"] for q in gains.values()),
                           "forced_passed": sum(v["correct"] for v in result.values()),
                           "forced_strict": sum(v["strict"] for v in result.values())}
        print(group, {k: v for k, v in outcomes[group].items() if k != "margins"}, flush=True)
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "groups": outcomes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=5)
    a = parser.parse_args()
    p = freeze()
    with (fit.CORE.old.OLD.linear.WORK.parent / f"cuda{a.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dev = torch.device(f"cuda:{a.gpu}")
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(p, dev)
