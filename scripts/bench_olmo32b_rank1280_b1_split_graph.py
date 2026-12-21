"""Time the accepted rank-1280 checkpoint on the frozen deterministic B1 request."""

import argparse
from contextlib import ExitStack, nullcontext
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import audit_olmo32b_rank1280_runtime as compatibility
import torch


b1, audit = compatibility.b1, compatibility.audit
pg, resident = b1.pg, audit.resident
REPORT = compatibility.REPORT.with_name("runtime_paired_b1")
BOOK = audit.experiment.base.ROOT.parent / "pg19_split_decoder_replication/10762.txt"
ORDERS = pg.ORDERS * 2


def freeze(output, book, devices):
    output_path = output / "protocol.json"
    if output_path.exists():
        raise ValueError("Use a fresh independent timing report directory")
    old_path = compatibility.ORIGINAL / "protocol.json"
    diagnostic_path = compatibility.REPORT / "protocol.json"
    old = compatibility.accepted.base.read(old_path)
    plan = compatibility.accepted.base.read(diagnostic_path)
    actual_prompt = json.loads(json.dumps(b1.prefix_record(book)))
    if (plan["b1"] != old["requests"][0] or plan["b1"] != actual_prompt
            or plan["greedy_steps"] != old["delivered_steps"] or len(plan["b1"]["ids"]) != b1.CONTEXT):
        raise ValueError("PG-19 prompt or output budget differs from the previously qualified B1 request")
    checks = (compatibility.accepted.REPORT / "outcome.json", compatibility.CHECKPOINT / "vocab_branch.json",
              compatibility.CHECKPOINT / "overlay.json", compatibility.CHECKPOINT / "tokenizer.json")
    if any(audit.experiment.shared.sha256(p) != plan["source_sha256"][str(p)] for p in checks):
        raise ValueError("The accepted rank-1280 artifact differs from the compatible physical configuration")
    if (compatibility.CHECKPOINT / "tokenizer.json").read_bytes() != (pg.SOURCE / "tokenizer.json").read_bytes():
        raise ValueError("Teacher and student token-ID mappings differ")
    if set(old["request_orders"][0]) != set(pg.REPORT_ROLE) or tuple(map(tuple, old["request_orders"])) != pg.ORDERS:
        raise ValueError("Unexpected original request ordering")
    sources = (Path(__file__), old_path, diagnostic_path, compatibility.REPORT / "b1_parity.json",
               Path(compatibility.__file__), Path(pg.__file__), Path(resident.__file__), Path(pg.anchors.__file__),
               pg.SOURCE / "source.json", pg.SOURCE / "model.safetensors.index.json",
               compatibility.CHECKPOINT / "model.safetensors.index.json", book)
    plan.update({"scope": "One fixed real, cached B1 PG-19 request with complete simultaneous-resident teacher",
                 "devices": list(map(str, devices)),
                 "teacher_parameters": old["teacher_parameters"], "attention": old["attention"],
                 "request_orders": ORDERS, "warmups_per_arm_after_parity": 1,
                 "bootstrap_seed": old["bootstrap_seed"], "draws": old["draws"],
                 "aa_bound_pct": old["aa_bound_pct"], "mixed": None})
    plan["source_sha256"].update({str(p): audit.experiment.shared.sha256(p) for p in sources})
    audit.dump(output_path, plan)
    return plan


@torch.inference_mode()
def run(output, book, devices):
    torch.cuda.set_device(devices[0])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    plan = freeze(output, book, devices)
    started = perf_counter()
    student = pg.anchors.load(compatibility.CHECKPOINT, devices)
    print("Accepted rank 1280 student resident", flush=True)
    with patch.object(resident, "SPLIT", (32,)):
        teacher = resident.allocate(pg.SOURCE, devices)
    models = {"student": student, "teacher": teacher}
    physical = audit.spectral.previous.control.physical_receipt(models, devices)
    physical["strict_load_seconds"] = perf_counter() - started
    if (physical["models"]["student"]["parameters"] != plan["parameters"] or
            physical["models"]["teacher"]["parameters"] != plan["teacher_parameters"]):
        raise ValueError("Physical parameters differ from the frozen accepted artifacts")
    audit.dump(output / "residency.json", physical)
    print("Both models resident", flush=True)

    prefix = torch.tensor([plan["b1"]["ids"]], device=devices[0])
    with audit.experiment.shared.olmo_layer_rope(student), audit.experiment.shared.olmo_layer_rope(teacher):
        started = perf_counter()
        before = resident.resident(devices)
        runtime = b1.ActiveBatch(student)
        resident.synchronize(devices)
        buffers = [list(t.shape) for t in runtime.split[1].blocks[0].before.inputs]
        if buffers[0] != [1, 1, 5120]:
            raise ValueError("The graph does not have the real one-row batch shape")
        audit.dump(output / "setup.json", {
            "seconds": perf_counter() - started, "buffers_b1": buffers,
            "resident_delta_bytes": dict(zip(map(str, devices), (b - a for a, b in zip(
                before, resident.resident(devices), strict=True)), strict=True)),
        })

        def request(role, exact=False):
            current = models[role.split("_", 1)[0]]
            split = role == "student_split"
            before = runtime.counts
            with runtime.active(1, use_split=split) if current is student else nullcontext():
                row, state = resident.stream(current, prefix, devices, audit=exact)
            calls = tuple(b - a for a, b in zip(before, runtime.counts, strict=True))
            expected = ((64, 0, 0, 1472, 1472, 0, 0) if split else
                        (64, 1472, 0, 0, 0, 0, 0) if current is student else (0,) * 7)
            if calls != expected or row["first_eos_step_by_row"] != [None]:
                raise ValueError(f"Unexpected actual B1 path or early EOS for {role}: {calls}")
            row["calls"] = calls
            return row, state

        native = resident.stream(student, prefix, devices, audit=True)
        student_a = request("student_a", exact=True)
        parity = {"student_a_vs_native": compatibility.exact_only(native, student_a)}
        expected_ids = {"student": student_a[0]["delivered"]}
        del native
        for arm in ("student_b", "student_split"):
            parity[arm] = compatibility.exact_only(student_a, request(arm, exact=True))
        del student_a
        teacher_a = request("teacher_a", exact=True)
        parity["teacher_b"] = compatibility.exact_only(teacher_a, request("teacher_b", exact=True))
        expected_ids["teacher"] = teacher_a[0]["delivered"]
        del teacher_a
        audit.dump(output / "parity.json", parity)
        print("Full logits, effective KV and actual greedy IDs agree in all controls", flush=True)

        def timed_request(arm):
            row, _ = request(arm)
            if row["delivered"] != expected_ids[arm.split("_", 1)[0]]:
                raise ValueError("A timed request changed its actual output sequence")
            return row

        audit.dump(output / "warmups.json", {arm: timed_request(arm) for arm in pg.REPORT_ROLE})
        rounds = []
        for order in plan["request_orders"]:
            result = {arm: timed_request(arm) for arm in order}
            rounds.append({"order": order, "arms": result})
            audit.dump(output / "rounds.json", rounds)
            print(len(rounds), {arm: round(row["request_ms"], 1) for arm, row in result.items()}, flush=True)
        audit.dump(output / "result.json", pg.summary(rounds, plan))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=REPORT)
    cli.add_argument("--book", type=Path, default=BOOK)
    args = cli.parse_args()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        cli.error("Set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in (5, 6):
            lease = locks.enter_context((audit.experiment.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, args.book, [torch.device("cuda:5"), torch.device("cuda:6")])
