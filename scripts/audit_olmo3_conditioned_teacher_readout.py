"""Independently compare the published joint writeback to its physical parent."""

import argparse
import fcntl
from math import prod
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch

from scripts.eval_olmo3_execution_panel_sparse_readout import header
from scripts.fit_olmo3_reciprocal_teacher_readout import old_guards
from scripts import olmo3_conditioned_teacher_body_transfer as transfer
from scripts import olmo3_reciprocal_teacher_panel as panel
from scripts.ifeval_run import sha, verify, write_json


def audit():
    plan = panel.freeze()
    original = plan["baseline"]
    output_receipt = transfer.REPORT / f"{panel.JOINT}.json"
    result = panel.prior.READ(output_receipt)
    base, edit = Path(original["path"]), Path(result["path"])
    for spec, directory in ((original, base), (result, edit)):
        for name, digest in spec["files"].items():
            verify(directory / name, digest)
    weights = "model.safetensors"
    mapping = "mapping.json"
    metadata = set(original["files"]) - {weights, mapping}
    if set(result["files"]) != set(original["files"]) or any(
        original["files"][name] != result["files"][name] for name in metadata
    ):
        raise ValueError("The fitted checkpoint changed configuration, tokenizer or aux files")
    if {k: v for k, v in panel.prior.READ(base / mapping).items() if k != "plan_sha256"} != {
        k: v for k, v in panel.prior.READ(edit / mapping).items() if k != "plan_sha256"
    }:
        raise ValueError("The fitted checkpoint changed the existing compressed mapping")

    key = panel.prior.READOUT
    start, layout = header(base / weights)
    if header(edit / weights) != (start, layout) or (base / weights).stat().st_size != (edit / weights).stat().st_size:
        raise ValueError("Physical tensor layout changed")
    shape = layout[key]["shape"]
    if layout[key]["dtype"] != "BF16":
        raise ValueError("The native output head is not BF16")
    ids = result["changed_readout_rows"]
    offset = start + layout[key]["data_offsets"][0]
    row_bytes = shape[1] * 2
    delta = {}
    with (safe_open(base / weights, framework="pt") as original_head,
          safe_open(edit / weights, framework="pt") as edited_head,
          (base / weights).open("rb") as b, (edit / weights).open("rb") as e):
        a = original_head.get_slice(key)
        z = edited_head.get_slice(key)
        for row in ids:
            delta[row] = int((a[row:row+1, :].view(torch.int16) != z[row:row+1, :].view(torch.int16)).sum())
        final = (base / weights).stat().st_size
        for point in [offset + i * row_bytes for i in ids] + [final]:
            while b.tell() < point:
                n = min(8 * 1024 * 1024, point-b.tell())
                if b.read(n) != e.read(n):
                    raise ValueError("A physical byte changed outside the certified output rows")
            if point != final:
                b.seek(point+row_bytes)
                e.seek(point+row_bytes)
    total = sum(prod(tensor["shape"]) for tensor in layout.values())
    for name in panel.prior.CORE.AUX:
        with safe_open(edit / name, framework="pt") as handle:
            total += prod(handle.get_slice("gain").get_shape())
    if total != result["parameters"] or total != original["parameters"] or not all(delta.values()) or (
        sum(delta.values()) != result["changed_coordinates"]
    ):
        raise ValueError("Physical BF16 count or output change count differs")
    receipt = {"model_path": str(edit), "model_receipt_sha256": sha(output_receipt), "parameters": total,
               "changed_coordinates_by_row": delta, "identical_other_tensors": len(layout)-1,
               "identical_metadata_files": sorted(metadata), "base_sha256": original["files"][weights],
               "candidate_sha256": result["files"][weights]}
    write_json(transfer.REPORT / "physical_audit.json", receipt)
    print(receipt, flush=True)


@torch.inference_mode()
def regressions(gpu):
    plan = panel.freeze()
    device = torch.device(f"cuda:{gpu}")
    with (panel.prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        cases = old_guards()
        runs = {}
        for role in (panel.BASE, panel.JOINT):
            with patch.object(panel, "REPORT", transfer.REPORT):
                model, tokenizer = panel.open_role(plan, role, device)
            runs[role] = panel.generate(model, tokenizer, cases, plan)
            del model
    raw = transfer.WORK / "old_four_regression.json"
    write_json(raw, runs)
    paired = {}
    for before, after in zip(runs[panel.BASE], runs[panel.JOINT], strict=True):
        if before["id"] != after["id"]:
            raise ValueError("Old program case identities differ")
        paired[before["id"]] = {"strict": [before["strict"], after["strict"]],
                                "finish": [before["finish"], after["finish"]],
                                "same_trajectory": (before["tokens"], before["terminal"]) ==
                                                   (after["tokens"], after["terminal"])}
    receipt = {"candidate_sha256": sha(transfer.REPORT / f"{panel.JOINT}.json"),
               "panel_sha256": sha(panel.LOCK), "raw_sha256": sha(raw), "gpu": gpu, "paired": paired}
    write_json(transfer.REPORT / raw.name, receipt)
    print(receipt, flush=True)


def check_replica(gpu):
    plan = panel.freeze()
    candidate = transfer.REPORT / f"{panel.JOINT}.json"
    verify(transfer.REPORT / "fit_protocol.json", panel.prior.READ(candidate)["protocol_sha256"])
    with (panel.prior.CORE.panel.WORK.parent / f"cuda{gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(gpu)
        torch.set_float32_matmul_precision("highest")
        with patch.multiple(panel, REPORT=transfer.REPORT, WORK=transfer.WORK):
            for role in (panel.BASE, panel.JOINT):
                panel.evaluate(plan, role, "check", gpu, "_replica")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    operation = cli.add_mutually_exclusive_group()
    operation.add_argument("--old-guards-gpu", type=int)
    operation.add_argument("--check-replica-gpu", type=int)
    args = cli.parse_args()
    if args.old_guards_gpu is not None:
        regressions(args.old_guards_gpu)
    elif args.check_replica_gpu is not None:
        check_replica(args.check_replica_gpu)
    else:
        audit()
