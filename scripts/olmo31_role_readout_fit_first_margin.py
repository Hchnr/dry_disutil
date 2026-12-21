"""Export the frozen dense role-fit head on the unchanged 13-layer first-margin body."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import eval_olmo31_native_math_holdout as author
from scripts import olmo31_role_readout_fit_compact as fitted
from scripts import olmo31_static_body_first_margin_guard as parent
from scripts.ifeval_run import sha, verify, write_json


OVERLAY, READ = parent.overlay, parent.READ
ROLE, OLD_ROLE = "role_readout_fit_first_margin", "unfitted_first_margin"
REPORT, WORK = parent.REPORT / "role_readout_fit_transfer", parent.WORK / "role_readout_fit_transfer"
LOCK, DEST, REGISTER = REPORT / "protocol.json", WORK / ROLE, REPORT / "native_registration.json"
PHYSICAL = REPORT / "physical_audit.json"
STAGES = ("code", "signature", *parent.GROUPS)


def freeze():
    if LOCK.exists():
        info = READ(LOCK)
        for path, digest in info["pins"].items():
            verify(path, digest)
        return info
    old_file = parent.REPORT / "physical_audit.json"
    old, old_plan = READ(old_file), parent.freeze()
    verify(parent.LOCK, old["protocol_sha256"])
    topo = READ(parent.REPORT / "selection.json")
    verify(parent.LOCK, topo["protocol_sha256"])
    if (not topo["selected"]["fresh_passes"] or topo["selected"]["layers"] != old["layers"]
            or old["physical_parameters"] != 7_180_337_152 or old["parameters_removed"] != 117_673_984):
        raise ValueError("Parent is not the only frozen native 1.61241168% first-margin body")
    fmt, fit = fitted.freeze(), READ(fitted.SOURCE)
    small = READ(fitted.REPORT / "physical_audit.json")
    verify(fitted.LOCK, small["protocol_sha256"])
    if (fit["source_shards_and_sidecars"][fit["rewritten_shard"]] !=
            old_plan["dense_static"]["shards"][fit["rewritten_shard"]] or
            fmt["tokenizer_sha256"] != old["tokenizer_sha256"]):
        raise ValueError("Original large and fitted dense checkpoints have different 25-row ancestry or tokenizer")
    root = Path(old["checkpoint"])
    metadata = {p.name: {"sha256": old["model_sha256"] if p.name == OVERLAY.MODEL else sha(p),
                         "bytes": p.stat().st_size} for p in root.iterdir()}
    if (set(metadata) != set(small["model_and_tokenizer_files"])
            or sum(v["bytes"] for v in metadata.values()) != old["package_bytes"]):
        raise ValueError("Old large checkpoint inventory changed")
    base, legacy = parent.held.freeze()
    if base["batch"] != 8 or legacy["cases"] != 48:
        raise ValueError("Expected the archived two-wording native B8 checks")
    pins = (Path(__file__), Path(OVERLAY.__file__), Path(parent.source.__file__), parent.LOCK, old_file,
            parent.REPORT / "selection.json", parent.REPORT / "independent_gates.json", parent.held.LOCK,
            parent.held.ROWS, OVERLAY.PUBLIC_LOCK, fitted.LOCK, fitted.SOURCE, fitted.REGISTER,
            fitted.REPORT / "physical_audit.json",
            *(parent.REPORT / f"{part}.json" for part in ("code", *parent.GROUPS)))
    plan = {"pins": {str(p): sha(p) for p in pins}, "row_ids": fitted.ROWS,
            "dense_static": fit | {"source_path": fit["dense_parent"]},
            "old_compact": old | {"files": metadata}, "tokenizer_sha256": old["tokenizer_sha256"],
            "same_head_small_sha256": small["matched_full_dense_fit_head_sha256"],
            "native_math_threshold_pp": legacy["noninferiority_lower_pp"],
            "scope": "Sparse writeback of exactly the two preregistered BF16 rows yields the entire original "
                     "dense fitted readout bit for bit. Keep every other checkpoint weight byte and all "
                     "13 preselected first-margin Q/K layers. Reuse public and already released 48-task "
                     "checks for a causal same-shape transfer; make no changes based on any check."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def publish(plan):
    with (WORK / "registration.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        with patch.multiple(OVERLAY, REPORT=REPORT, WORK=WORK, DEST=DEST, LOCK=LOCK):
            OVERLAY.materialize(plan)
        result = READ(PHYSICAL)
        before, limit, shape, _ = OVERLAY.head_extent(DEST / OVERLAY.MODEL)
        fit = plan["dense_static"]
        dense = Path(fit["path"]) / fit["rewritten_shard"]
        offset, stop, dense_shape, _ = OVERLAY.head_extent(dense)
        if (shape, limit - before) != (dense_shape, stop - offset):
            raise ValueError("The new first-margin readout changed the native shape")
        whole = OVERLAY.verify_heads(DEST / OVERLAY.MODEL, before, dense, offset, stop - offset)
        if whole != plan["same_head_small_sha256"]:
            raise ValueError("The new large variant does not have the same head as dense and 0.466061% fitted variants")
        old = plan["old_compact"]
        previous = Path(old["checkpoint"])
        old_map = READ(previous / "mapping.json")
        mapping = old_map | {"checkpoint": ".", "model_sha256": result["model_sha256"],
                             "whole_static_lm_head_bit_exact": True, "role_readout_native_fit_rows": fitted.ROWS,
                             "role_readout_fit_transfer_protocol_sha256": sha(LOCK),
                             "whole_output_head_sha256_after_two_row_fit": whole}
        write_json(DEST / "mapping.json", mapping)
        result["model_and_tokenizer_files"]["mapping.json"] = {"sha256": sha(DEST / "mapping.json"),
                                                               "bytes": (DEST / "mapping.json").stat().st_size}
        result["directory_bytes"] = sum(r["bytes"] for r in result["model_and_tokenizer_files"].values())
        result["same_bytes_outside_two_rows"] = result.pop("same_bytes_outside_25_rows")
        result |= {"matched_full_dense_fit_head_sha256": whole, "matched_full_dense_fit_head_bytes": stop - offset,
                   "tokenizer_sha256": plan["tokenizer_sha256"], "layers": old["layers"],
                   "parent_model_sha256": old["model_sha256"]}
        if result["same_bytes_outside_two_rows"] + result["patched_weight_bytes"] != (DEST / OVERLAY.MODEL).stat().st_size:
            raise ValueError("The audited byte partitions do not cover the whole safetensors")
        write_json(PHYSICAL, result)
        receipt = {"protocol_sha256": sha(LOCK), "models": {
            ROLE: {"path": str(DEST), "parameters": result["physical_parameters"],
                   "shards": {OVERLAY.MODEL: result["model_sha256"]}, "physical_audit_sha256": sha(PHYSICAL)},
            OLD_ROLE: {"path": str(previous), "parameters": old["physical_parameters"],
                       "shards": {OVERLAY.MODEL: old["model_sha256"]},
                       "physical_audit_sha256": sha(parent.REPORT / "physical_audit.json")},
        }}
        if REGISTER.exists() and READ(REGISTER) != receipt:
            raise ValueError("The published physical pair may not change")
        if not REGISTER.exists():
            write_json(REGISTER, receipt)
        plan_author = author.freeze()
        for name in receipt["models"]:
            author.register(plan_author, name, REGISTER, sha(REGISTER), name, receipt["models"][name]["parameters"])
    print(ROLE, result["physical_parameters"], result["model_sha256"], "whole_head", whole, "registry", sha(REGISTER),
          flush=True)


def native(plan, device_idx, stages):
    result = READ(PHYSICAL)
    verify(LOCK, result["protocol_sha256"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", device_idx)
    torch.cuda.set_device(device)
    lease = OVERLAY.author.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{device_idx}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with patch.multiple(parent.source, REPORT=REPORT, LOCK=LOCK, WORK=WORK, OUT=DEST, ROLE=ROLE):
            for stage in stages:
                entry = REPORT / f"{stage}.json"
                if entry.exists():
                    previous = READ(entry)
                    verify(LOCK, previous["protocol_sha256"])
                    verify(previous["raw"], previous["raw_sha256"])
                    if previous["model_sha256"] != result["model_sha256"]:
                        raise ValueError("Existing cold score belongs to another checkpoint")
                else:
                    parent.source.evaluate(plan, device, stage)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stages", nargs="+", choices=("build", "freeze", *STAGES))
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    frozen = freeze()
    if args.stages == ["build"]:
        publish(frozen)
    elif args.stages == ["freeze"]:
        print(sha(LOCK), flush=True)
    elif set(args.stages) <= set(STAGES):
        native(frozen, args.device, args.stages)
    else:
        cli.error("Select one build/freeze operation or one or more native evaluation stages")
