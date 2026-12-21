"""Cover the archived zero-fork case at its last valid prompt positions."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_branch_composition_official as archive
from scripts.ifeval_run import sha, verify, write_json

old, original = archive.old, archive.official
REPORT = archive.REPORT / "prefill"
LOCK = REPORT / "protocol.json"
MODE = "code_closed"


def freeze():
    plan = archive.freeze()
    if LOCK.exists():
        sealed = old.READ(LOCK)
        for path, expected in sealed["pins"].items():
            verify(Path(path), expected)
        return sealed
    sources = [original.REPORT / f"{r}_{MODE}.json" for r in ("math31", "code")]
    p = plan | {"pins": {str(x): sha(x) for x in (Path(__file__), archive.LOCK, *sources)},
                "zero_fork_ids": plan["excluded_no_cached_fork"][MODE],
                "scope": "Apply the same live four FFN operators at the final one/four valid prompt positions "
                         "when the first generated token already differs. No padded positions are patched. "
                         "Decode after the supplied prompt is unmodified. Both operators and their reversed "
                         "direction are tested with exact disabled baseline."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    return p


def apply_window(model, operators, decoder, q, bench, tok, window, reverse):
    steps = len(q["input_ids"])
    width = (steps + 63) // 64 * 64
    device = decoder.device
    mask = torch.zeros((bench["batch"], width, 1), dtype=torch.bool, device=device)
    mask[0, steps-window:steps, 0] = True
    state = {}
    original = decoder.prefill

    def prefill(sequences, slots):
        if len(sequences) != 1 or slots != [0] or sequences[0] != q["input_ids"]:
            raise ValueError("Unexpected prompt lane in position-matched experiment")
        with ExitStack() as hooks:
            for depth, operator in operators.items():
                layer = model.model.layers[depth]

                def record(_, args, i=depth):
                    state[i] = args[0]

                def switch(_, args, out, i=depth, pair=operator):
                    donor = pair["post_feedforward_layernorm"](pair["mlp"](state[i]))
                    used = (2*out.float() - donor.float()).to(out.dtype) if reverse else donor
                    return torch.where(mask, used, out)

                hooks.enter_context(layer.mlp.register_forward_pre_hook(record))
                hooks.enter_context(layer.post_feedforward_layernorm.register_forward_hook(switch))
            return original(sequences, slots)

    case = {"case": q, "common": [], "native_first": None, "donor_suffix": [], "foil_suffix": []}
    with patch.object(decoder, "prefill", side_effect=prefill):
        return old.REPLAY.release(decoder, tok, [case], MODE, bench)[q["id"]]


@torch.inference_mode()
def run(plan, device):
    model, tok = archive.previous.load_model(plan, "anchor", device)
    teachers = {}
    for name in ("math31", "code"):
        rec = original.READ(original.REPORT / f"{name}_{MODE}.json")
        verify(original.LOCK, rec["protocol_sha256"])
        source = Path(rec["raw"])
        verify(source, rec["raw_sha256"])
        teachers[name] = {x["id"]: x for x in original.READ(source)["rows"]}
    operators = archive.composition.load_operators(model, plan, "code31")
    original_plan = original.freeze()
    cases = original.READ(original.CASES)[MODE]
    w = (max(len(r["input_ids"]) for r in cases) + 63) // 64 * 64
    cap = original_plan["limits"][MODE]
    context = (w + cap + 127) // 128 * 128
    bench = {"batch": plan["batch"], "limits": {MODE: cap}, "stops": plan["stops"]}
    b = bench["batch"]
    summary = {}
    with decoder_layer_rope():
        dec = SpliceDecoder(model, batch=b, physical_batch=b, context=context, max_prompt=w)
        for q in cases:
            key = q["id"]
            if key not in plan["zero_fork_ids"]:
                continue
            a, c = (teachers[n][key] for n in ("math31", "code"))
            if old.REPLAY.first_difference(a["tokens"], c["tokens"]) != 0:
                raise ValueError("Not an exact last-prompt-position fork")
            row = {"case": q, "common": [], "native_first": a["tokens"][0], "donor_suffix": c["tokens"],
                   "foil_suffix": []}
            baseline = old.REPLAY.release(dec, tok, [row], MODE, bench)[key]
            if any(baseline[f] != a[f] for f in ("tokens", "correct", "finish")):
                raise ValueError("Original prompt did not replay")
            direct = {}
            for n in (1, 4, 8, 16, 32):
                seed = tok.decode(c["tokens"][:n], skip_special_tokens=False)
                if n <= len(c["tokens"]) // 2 and not old.OLD.judge(MODE, q, seed)["correct"]:
                    direct[str(n)] = old.REPLAY.release(dec, tok, [row], MODE, bench, n)[key]["correct"]
            interventions = {}
            for n in (1, 4):
                for rev in (False, True):
                    r = apply_window(model, operators, dec, q, bench, tok, n, rev)
                    arm = "opposite" if rev else "coupled"
                    interventions[f"{arm}_{n}"] = {"correct": r["correct"], "finish": r["finish"],
                                                  "donor_first": bool(r["tokens"] and r["tokens"][0] == c["tokens"][0])}
            summary[key] = {"exact_baseline": True, "token_control": direct, "interventions": interventions}
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "cases": summary})
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=1)
    a = cli.parse_args()
    p = freeze()
    with (old.OLD.linear.WORK.parent / f"cuda{a.gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{a.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(p, device)
