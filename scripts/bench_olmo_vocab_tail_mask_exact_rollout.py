"""Run the original four-arm rollout with OLMo's eager-equivalent decode mask."""

import argparse
from pathlib import Path

import torch
import bench_olmo_vocab_tail_dynamic_rollout as harness
from eval_olmo_vocab_tail_sides import read, seal, verify

from drydistill.eval_data import sha256
from drydistill.olmo3_dynamic_rollout import CapturedOlmo3DynamicDecode

FIRST_LOCK = harness.ROOT / "first_step_protocol.json"
FIRST_OUT = harness.ROOT / "first_step_result.json"
ORIGINAL_LOCK, ORIGINAL_OUT = harness.LOCK, harness.OUT
ROOT = harness.ROOT.with_name("olmo3_vocab_tail_mask_exact_rollout")
LOCK, OUT = ROOT / "protocol.json", ROOT / "result.json"


def freeze():
    old = read(ORIGINAL_LOCK)
    observed = read(ORIGINAL_OUT)
    trace = read(FIRST_OUT)
    if observed["protocol_sha256"] != sha256(ORIGINAL_LOCK) or trace["protocol_sha256"] != sha256(FIRST_LOCK):
        raise ValueError("Earlier rollout and first-step evidence must match locked protocols")
    for path, expected in old["sources_sha256"].items():
        verify(Path(path), expected)
    if any(c["qualified"] for c in observed["cases"]) or not all(
        x["direct_sdpa"]["same_pointers_eager_vs_graph"]["bitwise"]
        and x["sdpa_kwargs"]["native"]["attn_mask"] is None
        and x["sdpa_kwargs"]["captured"]["attn_mask"]["dtype"] == "torch.bool"
        for x in trace["cases"].values()
    ):
        raise ValueError("Expected the measured OLMo3 capture-only mask policy difference")
    files = [Path(__file__),ORIGINAL_LOCK,ORIGINAL_OUT,FIRST_LOCK,FIRST_OUT,
             Path("src/drydistill/olmo3_dynamic_rollout.py")]
    ROOT.mkdir(parents=True,exist_ok=True)
    return seal(LOCK,{
        **old,
        "sources_sha256":{**old["sources_sha256"],**{str(p):sha256(p) for p in files}},
        "mask_control":"During one-token graph capture only, explicit no-mask values for both full and "
                       "sliding attention. Unpadded B1, DynamicCache, current position only, no custom positions "
                       "or supplied mask, occupied KV below the local strict window. Same eager Flash SDPA "
                       "operation shown by the locked first-step counterfactual. Same unchanged native arms.",
    })


def run(device, out=OUT):
    harness.LOCK, harness.OUT = LOCK, out
    harness.freeze = freeze
    harness.CapturedDynamicDecode = CapturedOlmo3DynamicDecode
    harness.run(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","run"))
    parser.add_argument("--device",default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(torch.device(args.device))
