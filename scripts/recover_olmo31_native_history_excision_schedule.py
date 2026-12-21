"""Replay the frozen history intervention with no cross-cohort admission effects."""

import argparse
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_native_history_excision as trial
from scripts.ifeval_run import sha, verify

ROOT = trial.ROOT / "fixed_schedule"
LOCK = ROOT / "protocol.json"


def freeze():
    p = trial.freeze()
    original = trial.ROOT / "discovery_math_sham.json"
    raw = trial.READ(original)
    verify(trial.LOCK, raw["protocol_sha256"])
    ids = {k: [q["row"]["id"] for q in v] for k, v in p["splits"].items()}
    members = {k: [xs[j:j + p["batch"][k]] for j in range(0, len(xs), p["batch"][k])] for k, xs in ids.items()}
    files = (Path(__file__), Path(trial.__file__), trial.LOCK, original)
    recovered = {"sources": {str(f): sha(f) for f in files}, "source_intervention_sha256": sha(trial.LOCK),
                 "original_complete_sham_sha256": sha(original), "fixed_discovery_cohort_members": members,
                 "cause": "Initial 48-case sham exactly reproduced the archive. The old-history run aborted on a later "
                          "case 5189 whose prefix changed before activation. No old-arm or recent-arm outcomes were sealed. "
                          "The dynamic native scheduler could change later admissions/prefill shape after an earlier case differs.",
                 "recovery": "Use the same frozen case order, native B12 graph, all cache masks, layers, timing threshold, "
                             "context budgets, EOS and scoring. Start one fixed group of at most 12 inputs and wait for it "
                             "to finish completely before starting another. Verify every masked arm repeats its new "
                             "same-schedule sham up to activation. Original sham is preserved and compared descriptively; "
                             "primary outcome pairs compare the three groups under this one admission policy. Preserve the "
                             "original >=3 rescues gate and independent reserved prompts."}
    if LOCK.exists() and recovered != trial.READ(LOCK):
        raise ValueError("Fixed-admission recovery was already frozen")
    ROOT.mkdir(parents=True, exist_ok=True)
    trial.seal(LOCK, recovered)
    return p


def groups(decoder, jobs, stops, witness, handler):
    ordered = list(jobs)
    for start in range(0, len(ordered), decoder.batch):
        yield from Decoder.generate(decoder, ordered[start:start + decoder.batch], stops, witness, handler)


@torch.inference_mode()
def run(device_id):
    p = freeze()
    gpu = f"cuda:{device_id}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{device_id}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(device_id)
        if torch.cuda.mem_get_info(device_id)[0] < 26 * 1024**3:
            raise ValueError("GPU capacity under 26 GiB for BF16 cache intervention")
        test = trial.preflight_gather(gpu)
        source = trial.archive.freeze()
        model, tok, _ = trial.archive.model_for(source, "fusion", "fit", gpu)
        with patch.multiple(trial, ROOT=ROOT, LOCK=LOCK), patch.object(trial.MaskedHistoryDecoder, "generate", groups):
            # Passing a distinct group name avoids the dynamic-schedule sham gate
            # while retaining the same native execution and strict pre-cut checks.
            data = {d: trial.run_group(p, model, tok, d, examples, p["batch"][d], p["context"][d], "fixed")
                    for d, examples in p["splits"].items()}
            summary = trial.summarize(p, "fixed", data) | {"cache_index_preflight": test}
            baseline = trial.READ(trial.ROOT.parent / "discovery_math_sham.json")["rows"]
            current = data["math"]["sham"]
            summary["previous_archived_sham_comparison"] = {
                "full_match": sum(all(q[k] == baseline[i][k] for k in ("tokens", "finish")) for i, q in current.items()),
                "changed_strict": [i for i, q in current.items() if q["strict"] != baseline[i]["strict"]]}
            trial.seal(ROOT / "summary.json", summary)
            print("fixed scheduling result", summary, sha(ROOT / "summary.json"), flush=True)
            if not summary["passed"]:
                return
            reserve = {"math": [], "code": []}
            for r in p["reserved_probe"]:
                d = "math" if r["row"]["task"] == "gsm_diag" else "code"
                reserve[d].append({"row": r["row"], "ids": r["ids"], "cap": min(512 if d == "math" else 384, r["limit"])})
            gen = {d: trial.run_group(p, model, tok, d, cases, p["batch"][d], p["context"][d], "heldout")
                   for d, cases in reserve.items()}
            held = trial.summarize(p, "heldout", gen)
            trial.seal(ROOT / "heldout_summary.json", held)
            print("fixed scheduling independent result", held, flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=3)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.gpu)
