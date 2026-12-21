"""Check rank-528 deployment parity and fixed-prompt latency against rank 1,024."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer
import torch

import bench_olmo32b_rank1024_ffn_reinvestment as paired
import olmo32b_rank_role_exchange as trial


OUT = trial.REPORT / "pg19_runtime"
MODELS = {"rank1024": trial.PARENT, "rank528": trial.OUT/trial.ROLES[0]}
ARMS = {"rank1024_a": "rank1024", "rank1024_b": "rank1024", "rank528": "rank528"}
ORDERS = (("rank1024_a", "rank528", "rank1024_b"), ("rank528", "rank1024_b", "rank1024_a"),
          ("rank1024_b", "rank1024_a", "rank528"))
KEYS = {"rank1280_median_ms": "rank1024_median_ms", "rank1024_ffn_median_ms": "rank528_median_ms",
        "rank1280_a_vs_b": "rank1024_a_vs_b"}


def prepare(output, devices):
    verdicts = (trial.prior.REPORT/"outcome.json", trial.REPORT/"outcome.json")
    for source, role in zip(verdicts, (trial.prior.ROLES[1], trial.ROLES[0]), strict=True):
        proof = trial.base.read(source)
        if (proof["selected"], proof["independent_pass"], proof["original_utility"]) != (role, True, "pass"):
            raise ValueError("Only the two accepted physical models may enter this comparison")
    manifests = {role: folder/trial.MANIFEST for role, folder in MODELS.items()}
    counts = {role: trial.base.read(path)["physical_parameters"] for role, path in manifests.items()}
    if list(counts.values()) != [trial.prior.TARGET, trial.PARAMETERS[trial.ROLES[0]]]:
        raise ValueError("Candidate count differs from its acceptance receipt")
    a, b = MODELS.values()
    if (a/"tokenizer.json").read_bytes() != (b/"tokenizer.json").read_bytes():
        raise ValueError("The paired models must share exact tokenizer bytes")
    left, right = (trial.base.read(p/"overlay.json") for p in (a,b))
    if any(left[k] != right[k] for k in ("projections", "ffn_widths")):
        raise ValueError("The rank-only benchmark requires identical FFN and attention dimensions")
    source = paired.previous
    pg = json.loads(json.dumps(source.b1.prefix_record(source.BOOK)))
    fixed = source.REPORT/"protocol.json"
    if trial.base.read(fixed)["b1"] != pg:
        raise ValueError("The original 3,584-token PG-19 prefix changed")
    paths = (Path(__file__), Path(paired.__file__), Path(source.b1.__file__), Path(paired.resident.__file__),
             Path("scripts/olmo32b_single_split_decoder.py"), Path("scripts/olmo32b_split_decoder_graph.py"),
             fixed, source.BOOK, *verdicts, *manifests.values(),
             *(p/name for p in MODELS.values() for name in ("overlay.json","tokenizer.json",trial.first.INDEX)))
    plan = {"devices": list(map(str, devices)), "split_after_layer": 32, "precision": "BF16 native SDPA",
            "paths": {role: str(path) for role,path in MODELS.items()}, "parameters": counts,
            "prompts": {"pg19_b1_3584": pg}, "outputs": paired.resident.STEPS, "orders": ORDERS,
            "warmup_requests_per_arm": 1, "draws": paired.BOOTSTRAP, "seed": paired.SEED,
            "scope": "One frozen real PG-19 B1 input, 24 actual greedy host deliveries, three counterbalanced "
                     "rounds and duplicate old arm. Full same-weight native/cache/graph parity before timing. "
                     "No model loading, capture or tokenization in request time.",
            "source_sha256": {str(path): trial.shared.sha256(path) for path in paths}}
    if (output/"protocol.json").exists():
        raise ValueError("Choose a fresh timing directory")
    paired.audit.dump(output/"protocol.json", plan)
    return plan, Tokenizer.from_file(str(a/"tokenizer.json"))


def main(output):
    previous_summary = paired.summary

    def summarize(rows):
        return {metric: {KEYS.get(k,k): v for k,v in values.items()}
                for metric,values in previous_summary(rows).items()}

    with ExitStack() as locks:
        for gpu in (5,6):
            handle = locks.enter_context((trial.base.ROOT.parent/f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.enter_context(patch.multiple(paired, PACKAGES=MODELS, ARMS=ARMS, ORDERS=ORDERS,
                                           freeze=prepare, summary=summarize))
        paired.run(output, [torch.device("cuda:5"), torch.device("cuda:6")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True,exist_ok=True)
    main(args.output)
