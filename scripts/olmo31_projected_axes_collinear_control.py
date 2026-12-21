"""Match the projected compact BF16 head dose along the old program direction."""

import argparse
import fcntl
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from safetensors import safe_open
import torch
from unittest.mock import patch

from scripts import eval_olmo31_projected_axes_matched as evaluation
from scripts import fit_olmo31_projected_math_axes as projection
from scripts import olmo31_program_margin_compact as program
from scripts import olmo31_role_readout_fit_compact as baseline
from scripts import olmo31_static_body_compact_overlay as compact
from scripts.ifeval_run import sha, verify, write_json
from scripts.score_olmo31_teacher_direct_delta import matched_layer


ROLE = "program_body_matched_dose_compact"
BASE = "role_readout_fit_compact"
PROJECTED = evaluation.ROLE
REPORT = projection.REPORT / "collinear_control"
WORK = projection.WORK / "collinear_control"
LOCK = REPORT / "protocol.json"
RECEIPT = REPORT / "checkpoints.json"
DEST = WORK / ROLE
MODEL, KEY = compact.MODEL, compact.KEY
READ = projection.READ


def source_specs():
    projected_folder = projection.REPORT / projection.ROLE
    inventory = {
        BASE: (baseline.LOCK, baseline.REGISTER, baseline.REPORT / "physical_audit.json"),
        program.ROLE: (program.LOCK, program.RECEIPT, program.REPORT / "physical_audit.json"),
        PROJECTED: (projection.LOCK, projected_folder / "checkpoints.json", projected_folder / "physical_audit.json"),
    }
    specs, audits, pins = {}, {}, {}
    for role, (lock, registry, audit_path) in inventory.items():
        declared, audit = READ(registry), READ(audit_path)
        verify(lock, declared["protocol_sha256"])
        verify(lock, audit["protocol_sha256"])
        model = evaluation.native.model_record(declared["models"][role])
        if (model["shards"] != {MODEL: audit["model_sha256"]} or
                model["path"] != audit["checkpoint"] or model["parameters"] != audit["physical_parameters"]):
            raise ValueError("Physical compact audit and model registry identify different artifacts")
        specs[role], audits[role] = model, audit
        pins.update({str(path): sha(path) for path in (lock, registry, audit_path)})
    return specs, audits, pins


def freeze():
    specs, audits, pins = source_specs()
    original, target, reference = (audits[x] for x in (BASE, PROJECTED, program.ROLE))
    rows = [r["row"] for r in reference["exact_changed_rows"]]
    if (
        len(rows) != 39 or rows != sorted(set(rows))
        or rows != [r["row"] for r in target["exact_changed_rows"]]
        or target["matched_full_pre_overlay_head_sha256"] != reference["matched_full_pre_overlay_head_sha256"]
        or original["matched_full_dense_fit_head_sha256"] != target["matched_full_pre_overlay_head_sha256"]
        or any(x["changed_tensor"] != KEY for x in audits.values())
    ):
        raise ValueError("The frozen direction and dose target do not share identical parent and row support")
    files = original["model_and_tokenizer_files"]
    for audit in (reference, target):
        compared = audit["model_and_tokenizer_files"]
        if compared.keys() != files.keys() or any(compared[k] != files[k] for k in files if k not in (MODEL, "mapping.json")):
            raise ValueError("The two compact source checkpoints changed architecture or tokenizer sidecars")
    helpers = (Path(__file__), Path(compact.__file__), Path(compact.sparse.__file__),
               Path("scripts/score_olmo31_teacher_direct_delta.py"), Path(evaluation.__file__))
    plan = {
        "role": ROLE, "pins": pins | {str(path): sha(path) for path in helpers},
        "models": specs, "row_ids": rows, "head": KEY, "allowed_relative_squared_dose_error": .002,
        "parent_file_inventory": files, "parent_full_head_sha256": target["matched_full_pre_overlay_head_sha256"],
        "policy": "Use the complete physical program_body_compact minus original two-line compact head "
                  "direction. Use one positive scale and native BF16 rounding to match the full physical squared "
                  "Frobenius dose of projected compact minus that exact parent. Audit every byte outside those "
                  "same frozen rows. No held-out outputs, labels, hidden states or evaluation scores are inputs.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != plan:
            raise ValueError("The frozen dose and direction cannot change")
        if not LOCK.exists():
            write_json(LOCK, plan)
    print(LOCK, sha(LOCK), flush=True)
    return plan


def tensor_rows(path, rows):
    with safe_open(path, framework="pt", device="cpu") as handle:
        head = handle.get_slice(KEY)
        return torch.stack([head[i].contiguous() for i in rows])


def row_windows(offset, width, ids, values):
    return [(offset + 2*width*i, i, v.contiguous().view(torch.int16).numpy().tobytes())
            for i,v in zip(ids, values, strict=True)]


def publish(plan):
    torch.set_num_threads(3)
    models, ids = plan["models"], plan["row_ids"]
    paths = {k: Path(v["path"]) / MODEL for k,v in models.items()}
    origin = paths[BASE]
    at, end, head_shape, entries = compact.head_extent(origin)
    if compact.verify_heads(origin, at, origin, at, end-at) != plan["parent_full_head_sha256"]:
        raise ValueError("The complete compact parent head differs from both previous overlays")
    weights = {k:tensor_rows(path, ids) for k,path in paths.items()}
    width = head_shape[1]
    base_hash = models[BASE]["shards"][MODEL]
    for role in (program.ROLE, PROJECTED):
        digest, unchanged, changes = compact.sparse._audit_shard(
            origin, paths[role], row_windows(at,width,ids,weights[role]), base_hash)
        if digest != models[role]["shards"][MODEL] or unchanged + 2*width*len(changes) != origin.stat().st_size:
            raise ValueError("A control source differs outside its frozen head support")
    old, direction, reference = (weights[k] for k in (BASE,program.ROLE,PROJECTED))
    edited, match = matched_layer(old, direction, reference)
    computed = edited.double() - old.double()
    wanted = reference.double() - old.double()
    original = direction.double() - old.double()
    physical_dose = float(computed.square().sum())
    target_dose = float(wanted.square().sum())
    error = abs(physical_dose / target_dose - 1)
    if error > plan["allowed_relative_squared_dose_error"]:
        raise ValueError("The saved BF16 rows cannot match the frozen physical squared dose")
    windows = row_windows(at,width,ids,edited)
    plan_files = plan["parent_file_inventory"]
    with (WORK / "publish.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        with TemporaryDirectory(dir=WORK, prefix=".compact-control-") as tmp:
            folder = DEST if DEST.exists() else Path(tmp) / "checkpoint"
            if not folder.exists():
                folder.mkdir()
                for name in plan_files:
                    subprocess.run(["cp","--dereference","--reflink=auto",str(origin.parent / name),str(folder / name)],check=True)
                with (folder / MODEL).open("r+b") as out:
                    for offset, _, value in windows:
                        out.seek(offset)
                        if out.write(value) != len(value):
                            raise OSError("Short BF16 output-row patch")
            digest, same, changes = compact.sparse._audit_shard(origin,folder / MODEL,windows,base_hash)
            layout = compact.head_extent(folder / MODEL)
            if layout != (at,end,head_shape,entries) or not tensor_rows(folder / MODEL,ids).equal(edited):
                raise ValueError("The native BF16 readback or full compact layout differs")
            mapping = READ(origin.parent / "mapping.json") | {
                "checkpoint": ".", "model_sha256": digest,
                "collinear_control_protocol_sha256": sha(LOCK),
                "collinear_control_parent_sha256": base_hash,
            }
            index = folder / "mapping.json"
            if folder == DEST and READ(index) != mapping:
                raise ValueError("An existing standalone mapping changed")
            if folder != DEST:
                write_json(index,mapping)
            if folder.is_symlink() or {k.name for k in folder.iterdir()} != set(plan_files):
                raise ValueError("The compact file inventory changed")
            artifacts = {}
            for name in plan_files:
                item = folder / name
                if not item.is_file() or item.is_symlink() or item.stat().st_nlink != 1:
                    raise ValueError("The artifact has an external file dependency")
                file_hash = digest if name == MODEL else sha(item)
                if name not in (MODEL,"mapping.json") and file_hash != plan_files[name]["sha256"]:
                    raise ValueError("An original config or tokenizer sidecar changed")
                artifacts[name] = {"sha256":file_hash,"bytes":item.stat().st_size}
            if folder != DEST:
                folder.rename(DEST)
            record = {
                "protocol_sha256":sha(LOCK),
                "models":{ROLE:evaluation.native.model_record({"path":str(DEST),"shards":{MODEL:digest},
                                                                "parameters":models[BASE]["parameters"]})},
                "dose": {"collinear_scale_before_bf16":match["teacher_delta_scale"],
                         "control_squared_global_head_dose":physical_dose,
                         "projected_squared_global_head_dose":target_dose,
                         "original_program_squared_global_head_dose":float(original.square().sum()),
                         "relative_squared_error":error,
                         "cosine_with_original_program_delta":float((computed*original).sum()/(computed.norm()*original.norm()))},
                "same_bytes_outside_registered_rows":same,
                "exact_changed_rows":changes,"files":artifacts,
            }
            if RECEIPT.exists() and READ(RECEIPT) != record:
                raise ValueError("An immutable compact export changed")
            if not RECEIPT.exists():
                write_json(RECEIPT,record)
    print(RECEIPT,sha(RECEIPT),record["dose"],flush=True)
    return record


def register(kind):
    module = evaluation.BENCHMARKS[kind]
    original = READ(module.LOCK)
    verify(module.ROWS, original["rows_sha256"])
    reference = READ(projection.REPORT / f"matched_{kind}" / "protocol.json")
    verify(module.LOCK, reference["pinned_parent_protocol_sha256"])
    receipt = READ(RECEIPT)
    verify(LOCK, receipt["protocol_sha256"])
    report, work = REPORT / f"matched_{kind}", WORK / f"matched_{kind}"
    report.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True,mode=0o700)
    locked = reference | {
        "models": reference["models"] | {ROLE:receipt["models"][ROLE]},
        "scope":"Post-hoc matched-dose control on unchanged archived tasks, fixed before observing control scores.",
        "control_protocol_sha256":sha(LOCK), "control_receipt_sha256":sha(RECEIPT),
    }
    lock, model_dir = report / "protocol.json", report / ROLE
    with (work / "register.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if lock.exists() and READ(lock) != locked:
            raise ValueError("The matched evaluation lock changed")
        if not lock.exists():
            write_json(lock,locked)
    print(lock,sha(lock),flush=True)
    return locked, report, work, lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","publish","register"))
    args = parser.parse_args()
    plan = freeze()
    if args.stage == "publish":
        publish(plan)
    elif args.stage == "register":
        for kind in evaluation.BENCHMARKS:
            register(kind)


if __name__ == "__main__":
    main()
