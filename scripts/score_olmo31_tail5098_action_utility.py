"""Run the original full-choice public gate on the fixed 5.098% action exchange."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from safetensors import safe_open

from scripts import report_olmo31_math31_tail5098_utility as baseline
from scripts.ifeval_run import sha, verify, write_json

ROLE = "tail_qk_action_exchange"
PHYSICAL = baseline.physical
REUSE = baseline.REUSE
PAIR = baseline.archive.PAIR
SCORE_ROOT = baseline.evaluation.WORK
EXCHANGE = PHYSICAL.REPORT / "plane_exchange"
REPORT = EXCHANGE / "original_utility_action"
WORK = PHYSICAL.WORK / "plane_exchange" / REPORT.name
LOCK = REPORT / "protocol.json"
RECEIPT = EXCHANGE / "checkpoints.json"
RECEIPT_SHA = "e3c0f18b3a86ddbac29965d912343f61916e33ac684b51c816fb0a4197d20452"
SHARD_SHA = "bf3c69be1ec13f03156a1145ab3f78fc23a09682c9f2a682a40c7b7c08e6af6f"
READ, HEAD_SHA, COUNT = baseline.READ, baseline.HEAD, baseline.COUNT
COHORTS = {"short": (0, ("piqa", "arc_easy")), "long": (1, ("hellaswag",))}
CONTRACT = ("datasets", "scorer", "settings", "gate", "reference_outputs")


def freeze():
    verify(RECEIPT, RECEIPT_SHA)
    receipt = READ(RECEIPT)
    verify(EXCHANGE / "protocol.json", receipt["protocol_sha256"])
    verify(EXCHANGE / "selection_protocol.json", receipt["selection_protocol_sha256"])
    verify(EXCHANGE / "exchanges.json", receipt["exchanges_sha256"])
    prior_result = baseline.REPORT / "scores.json"
    archived = READ(prior_result)
    verify(baseline.LOCK, archived["protocol_sha256"])
    old = READ(baseline.LOCK)
    verify(PHYSICAL.RECEIPT, baseline.PHYSICAL_RECEIPT)
    parent = READ(PHYSICAL.RECEIPT)["models"][PHYSICAL.MARGIN]
    original = REUSE.freeze()
    model = receipt["models"][ROLE]
    root = Path(model["path"])
    volume = root / PHYSICAL.MODEL
    config = READ(root / "config.json")
    original_config = READ(Path(parent["path"]) / "config.json")
    paths = ("config.json", "tokenizer.json", "mapping.json", PHYSICAL.MODEL)
    files = {name: {"path": str(root / name), "sha256": sha(root / name)} for name in paths[:-1]}
    files[PHYSICAL.MODEL] = {"path": str(volume), "sha256": SHARD_SHA}
    if (
        not receipt["same_parameter_count"]
        or not receipt["complete_output_head_unchanged"]
        or not receipt["same_layer_head_quota"]
        or model["shards"] != {PHYSICAL.MODEL: SHARD_SHA}
        or model["parameters"] != COUNT
        or parent["parameters"] != COUNT
        or model["metadata"]["config.json"] != files["config.json"]["sha256"]
        or model["metadata"]["tokenizer.json"] != files["tokenizer.json"]["sha256"]
        or parent["metadata"]["tokenizer.json"] != files["tokenizer.json"]["sha256"]
        or old["model_paths"][baseline.ROLE] != parent["path"]
        or old["physical_model_sha256"] != parent["shards"][PHYSICAL.MODEL]
        or old["full_head_sha256"] != HEAD_SHA
        or parent["full_head_sha256"] != HEAD_SHA
        or config["intermediate_sizes"] != original_config["intermediate_sizes"]
        or any(old[key] != original[key] for key in CONTRACT)
        or archived["questions"] != 14_256
    ):
        raise ValueError("Wrong primary action mask, original scorer, or matched same-head archive")
    for key in ("compact_query", "compact_key"):
        if len(config[key]) != 32 or any(
            (len(new["keep"]), new["rank"], new["diagonal"])
            != (len(old_entry["keep"]), old_entry["rank"], old_entry["diagonal"])
            for new, old_entry in zip(config[key], original_config[key], strict=True)
        ):
            raise ValueError("The registered mask changed a frozen layer/projection shape")
    refs = {}
    for task in REUSE.TASKS:
        folder = SCORE_ROOT / task / baseline.ROLE
        raw = folder / f"{task}.jsonl"
        expected = archived["results"][task]["raw_sha256"]
        verify(raw, expected)
        meta, rows = REUSE.gate.checked_runs(old, SCORE_ROOT, baseline.ROLE, task)
        if meta["parameters"] != COUNT or len(rows) != baseline.TASK_COUNTS[task]:
            raise ValueError("The published 5.098% same-head control has an incomplete archive")
        refs[str(raw)] = expected
        refs[str(folder / "collected.json")] = sha(folder / "collected.json")
    pins = (
        Path(__file__),
        Path(REUSE.__file__),
        Path(PAIR.__file__),
        REUSE.LOCK,
        baseline.LOCK,
        prior_result,
        RECEIPT,
        EXCHANGE / "exchanges.json",
        EXCHANGE / "selection_protocol.json",
        PHYSICAL.RECEIPT,
    )
    identity = REUSE.identity(volume)
    result = {key: original[key] for key in CONTRACT} | {
        "role": ROLE,
        "count": COUNT,
        "model_paths": {ROLE: str(root)},
        "frozen_files": {ROLE: files},
        "physical_model_sha256": SHARD_SHA,
        "head_sha256_equal_to_prior": HEAD_SHA,
        "shard_file_identity_at_sha_verification": identity,
        "same_head_prior_predictions": refs,
        "sources": {str(path): sha(path) for path in pins},
        "device_cohorts": {f"cuda:{i}": list(tasks) for i, tasks in COHORTS.values()},
        "scope": "Only the designated 5.098% action exchange is scored. Original public dense common base is "
        "the primary gate. Original 5.098% margin is a separately paired equal-width control. "
        "Both archives reuse their locked underlying predictions. No other new arms.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "protocol.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != result:
                raise ValueError("The frozen public utility comparison changed")
        else:
            verify(volume, SHARD_SHA)
            with safe_open(volume, framework="pt", device="cpu") as reader:
                if PHYSICAL.head_sha(reader.get_tensor(PHYSICAL.HEAD)) != HEAD_SHA:
                    raise ValueError("The same full BF16 output head could not be verified")
            if REUSE.identity(volume) != identity:
                raise ValueError("The published action shard changed during verification")
            write_json(LOCK, result)
    return result, old


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--cohort", choices=tuple(COHORTS))
    args = cli.parse_args()
    plan, before = freeze()
    with patch.multiple(REUSE, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: WORK):
        if args.stage == "run":
            if args.cohort is None:
                cli.error("Run requires one assigned cohort")
            device, tasks = COHORTS[args.cohort]
            REUSE.run(plan, tasks, f"cuda:{device}")
        elif args.stage == "report":
            REUSE.report(plan)
        else:
            print(LOCK, sha(LOCK), SHARD_SHA, flush=True)
    if args.stage == "report":
        prior = SimpleNamespace(
            RESULT=SCORE_ROOT, LOCK=baseline.LOCK, trial=SimpleNamespace(ROLE=baseline.ROLE)
        )
        with patch.multiple(
            PAIR,
            transfer=SimpleNamespace(ROLE=ROLE),
            same_topology=prior,
            REPORT=REPORT,
            RESULT=WORK,
            LOCK=LOCK,
        ):
            PAIR.compare_same_topology(plan, before)


if __name__ == "__main__":
    main()
