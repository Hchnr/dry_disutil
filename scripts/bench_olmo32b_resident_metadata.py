"""Measure exact long-prefill resident metadata reuse against the full 32B teacher."""

import argparse
import fcntl
import os
from contextlib import ExitStack, nullcontext
from pathlib import Path

import bench_olmo32b_combined_teacher as matched
import bench_olmo32b_quartet_resident as resident
import export_olmo32b_quartet_standalone as release
import torch
from bench_olmo_bpe_native import gpu_snapshot

from drydistill.compact_pair_prefill import CompactPairPrefill
from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.olmo_resident_metadata import ResidentAttentionCopies
from drydistill.olmo_rope import olmo_layer_rope

REPORT = resident.REPORT / "resident_metadata"
CASE = "pg19_b1_4608"
MIN_DUPLICATE_BYTES = 32 * 2**20


def freeze(devices):
    source = matched.REPORT / "protocol.json"
    evidence = matched.REPORT / "result.json"
    previous = resident.info(source)
    if (previous["placement"] != list(map(str, devices))
            or previous["checkpoint_sha256"] != sha256(release.DEFAULT_PACKAGE / "standalone.json")
            or resident.info(evidence)["protocol_sha256"] != sha256(source)):
        raise ValueError("The direct teacher benchmark must be the matched physical reference")
    plan = {"parent_protocol_sha256": sha256(source), "parent_results_sha256": sha256(evidence),
            "requests": previous["requests"][CASE], "placement": previous["placement"],
            "split_after_layer": previous["split_after_layer"], "draws": previous["draws"], "seed": previous["seed"],
            "orders": previous["orders"], "steps": resident.STEPS,
            "roles": {"teacher_a": "teacher A", "teacher_b": "teacher B", "student_native": "combined student",
                      "student_combined": "combined student with per-forward metadata reuse"},
            "minimum_duplicate_preliminary_bytes": MIN_DUPLICATE_BYTES,
            "scope": "Reuse native attention mask, position and rotary copies per prefill by source tensor identity "
                     "and actual device. Both student controls use the earlier native combined Q/K route. Decode "
                     "uses the original one-token path. Full BF16 logits, active KV and actual host IDs must match "
                     "in all three pinned long prompts. Trace estimated route copy bytes in separate audit runs. "
                     "Proceed to 12 matched four-role timings only when repeatable duplicate bytes are present.",
            "hashes": {str(path): sha256(path) for path in (Path(__file__), Path(matched.__file__),
                       Path(resident.__file__), Path("src/drydistill/olmo_resident_metadata.py"),
                       Path("src/drydistill/compact_pair_prefill.py"))}}
    REPORT.mkdir(exist_ok=True)
    if (REPORT / "protocol.json").exists():
        raise FileExistsError(REPORT / "protocol.json")
    save(REPORT / "protocol.json", plan)
    return plan


@torch.inference_mode()
def run(devices):
    plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    student = resident.allocate(release.DEFAULT_PACKAGE, devices, compact=True)
    runtime = CompactPairPrefill(student, 1)
    copies = ResidentAttentionCopies(student)
    prompts = [torch.tensor(p["ids"], device=devices[0]) for p in plan["requests"]["prompts"]]
    golden, proofs = [], []
    with olmo_layer_rope(student):
        for prompt in prompts:
            with runtime.active(), copies.active(reuse=False, trace=True) as trace:
                reference = resident.stream(student, prompt, devices, audit=True)
            with runtime.active(), copies.active():
                optimized = resident.stream(student, prompt, devices, audit=True)
            proof = resident.check_exact(reference, optimized)
            proof["metadata_reuse"] = proof.pop("cached")
            avoided = sum(trace[f"requested_{key}_bytes"] - trace[f"unique_{key}_bytes"]
                          for key in ("attention_mask", "position_ids", "rotary"))
            proofs.append({"exactness": proof, "estimated_copies": dict(trace), "duplicate_bytes": avoided})
            golden.append(reference[0]["delivered"])
            del reference, optimized
            print("Long prefill duplicate metadata B", avoided, flush=True)
        save(REPORT / "exactness.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "prompts": proofs})
        if any(p["duplicate_bytes"] < MIN_DUPLICATE_BYTES for p in proofs):
            save(REPORT / "result.json", {"timed": False, "reason": "Duplicate copy admission not met"})
            return

        start = resident.resident(devices)
        teacher = resident.allocate(release.SOURCE, devices)
        save(REPORT / "memory.json", {"student_and_graph_bytes": start, "with_full_teacher_bytes": resident.resident(devices),
                                     "devices": [gpu_snapshot(device) for device in devices]})
        with olmo_layer_rope(teacher):
            teacher_ids = [resident.stream(teacher, p, devices)[0]["delivered"] for p in prompts]
            rows = []
            for round_no, order in enumerate(plan["orders"]):
                for shift in range(matched.PROMPT_GROUPS):
                    i = (shift + round_no) % matched.PROMPT_GROUPS
                    record = {}
                    for arm in order:
                        model = teacher if arm.startswith("teacher_") else student
                        with (runtime.active() if model is student else nullcontext(),
                              copies.active() if arm == "student_combined" else nullcontext()):
                            record[arm], _ = resident.stream(model, prompts[i], devices)
                        expected = teacher_ids[i] if model is teacher else golden[i]
                        if record[arm]["delivered"] != expected:
                            raise ValueError(f"Measured token sequence drift in {arm} for prompt {i}")
                    rows.append({"round": round_no, "prompt": i, "order": order, "results": record})
                    save(REPORT / "rounds.json", rows)
                    print("Resident metadata round", len(rows), flush=True)
    scores = matched.score_rows(rows, plan)
    for metric in scores.values():
        metric["reuse_vs_combined"] = metric.pop("combined_vs_native")
        metric["parent_combined_vs_teacher"] = metric.pop("native_vs_teacher")
        metric["reuse_vs_teacher"] = metric.pop("combined_vs_teacher")
    save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "timed": True, "metrics": scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=3, type=int, default=(0, 2, 6))
    args = parser.parse_args()
    if len(set(args.devices)) != 3 or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("Select three distinct devices and set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lease = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{index}") for index in args.devices])
