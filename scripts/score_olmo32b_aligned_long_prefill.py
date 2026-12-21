"""Check alignment limited to batch-one long prefill on the 8K book holdout."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import bench_olmo32b_aligned_prefill as timing
import olmo32b_group_value_metric as quality
import torch
from tokenizers import Tokenizer

from drydistill.compact_projection_prefill import CompactPrefillRows
from drydistill.olmo_rope import olmo_layer_rope

release = quality.release
REPORT = timing.REPORT / "long_single_holdout"
LOW, HIGH = 4096, 8192


class AlignedLongSingle(timing.AlignedPrefill):
    def __init__(self, native):
        super().__init__(native)
        self.counts = {}

    def aligned(self, projection, hidden, square=None):
        batch, length = hidden.shape[:2]
        if batch != 1 or not LOW <= length <= HIGH:
            return type(projection).forward(projection, hidden, square)
        self.counts[length] = self.counts.get(length, 0) + 1
        return super().aligned(projection, hidden, square)


def freeze(devices):
    latency_file = timing.REPORT / "result.json"
    prior_run = release.read(latency_file)
    if not prior_run["cases"]["pg19_b1_4608"]["opens_broad_eval"]:
        raise ValueError("The long-single route failed its original output and timing preflight")
    source = quality.REPORT / "protocol.json"
    protocol = release.read(source)
    key, = [k for k, item in protocol["holdout_settings"].items() if item["long"]]
    reference = release.LANGUAGE / f"holdout_{key}.jsonl"
    anchors = (Path(__file__), Path(timing.__file__), source, latency_file, reference,
               release.DEFAULT_PACKAGE / "standalone.json")
    plan = {"scope": key, "devices": list(map(str, devices)), "split": 32, "sequence_limits": [LOW, HIGH],
            "checkpoint": {str(p): quality.sha256(p) for p in anchors}, "baseline_rows": str(reference),
            "decision": "Prospective check specific to batch-one 4096–8192 prefill on the original 48 frozen books. "
                        "Require the original +2% teacher PPL upper and +0.10% upper against the same weights using "
                        "native GEMMs. The batch-two decision remains independent."}
    REPORT.mkdir(parents=True, exist_ok=True)
    file = REPORT / "protocol.json"
    if file.exists() and release.read(file) != plan:
        raise ValueError("The long-single quality check changed")
    if not file.exists():
        quality.save(file, plan)
    protocol["holdout_settings"] = {key: protocol["holdout_settings"][key]}
    return plan, protocol


@torch.inference_mode()
def run(devices):
    plan, original = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    student = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    native = CompactPrefillRows(student)
    aligned = AlignedLongSingle(native)
    role = "aligned_long_single"
    with olmo_layer_rope(student), native.active(), aligned.active(), patch.object(quality, "REPORT", REPORT):
        rows = quality.evaluate(student, tokenizer, original, role, "holdout")
    if not aligned.counts:
        raise ValueError("No holdout position used the long-single route")
    name = plan["scope"]
    comparison = quality.compare(Path(plan["baseline_rows"]), REPORT / role / "holdout" / f"{name}.jsonl")
    quality.save(REPORT / "result.json", {"protocol_sha256": quality.sha256(REPORT / "protocol.json"),
        "teacher_paired": rows[name], "same_weight_paired": comparison, "aligned_matmuls_by_tokens": aligned.counts,
        "passes_long_language_gate": rows[name]["passes_2pct"] and comparison["paired_ratio_95ci"][1] <= 1.001})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(0, 2))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Choose two distinct GPUs")
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lock = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
