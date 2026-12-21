"""Confirm the originally accepted single late V/O packet on unused TRAIN texts."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

import olmo7b_value_head_response as study
import olmo7b_value_head_response_joint as joint
from drydistill.eval_run import save


REPORT = study.REPORT.with_name("value_head_response_single31")
WORK = study.WORK.with_name(REPORT.name)
ROLE = "rank384_value_head_single31"
OUT = WORK / ROLE
DEPTH = 31


def freeze():
    first = study.read(study.REPORT / "fit_selection.json")
    packed = study.read(joint.REPORT / "fit_selection.json")
    result = study.read(joint.REPORT / "outcome.json")
    if (not result["fit_selected"] or result["train_archive_pass"] or packed["winner"] != "30-31/direct" or
            not first["native_single_layer"][str(DEPTH)]["direct"]["passed"] or packed["choices"].get(str(DEPTH)) != "direct"):
        raise ValueError("The single-layer arm requires the previous native FIT and rejected two-layer width artifacts")
    previous = study.read(joint.REPORT / "construction.json")
    if previous["parameters_removed"] != 2 * study.PACKET * 2 * study.HIDDEN:
        raise ValueError("The preceding two-layer native projections were not physically shortened")
    cold = study.archive.REPORT.with_name("k_denominator_variance_exact") / "protocol.json"
    windows = study.read(cold)["archive_windows"]
    seen = [r for values in study.read(joint.REPORT / "protocol.json")["windows"].values() for r in values]
    for field in ("id", "source_sha256", "host"):
        if {r[field] for r in seen if field in r} & {r[field] for r in windows if field in r}:
            raise ValueError(f"The independent single-layer TRAIN archive reuses {field}")
    refs = (Path(__file__), Path(study.__file__), study.REPORT / "protocol.json", study.REPORT / "fit_selection.json",
            joint.REPORT / "fit_selection.json", joint.REPORT / "archive_check.json", joint.REPORT / "construction.json",
            joint.REPORT / "physical_audit.json", joint.REPORT / "outcome.json", cold)
    record = {"source_sha256": {str(p): study.digest(p) for p in refs}, "layer_zero_based": DEPTH,
              "keep": packed["keep"][str(DEPTH)], "previous_width": str(joint.OUT), "training_windows": windows,
              "rows_removed": study.PACKET, "physical_parameters_removed": study.PACKET * 2 * study.HIDDEN,
              "train_archive_bounds": list(study.CHECK_GATES),
              "rule": "Restore the entire earlier layer30 intervention, leaving the direct layer31 packet cut alone. "
                      "Copy the exact already-written two-layer candidate's remaining layer31 BF16 tensors and verify "
                      "they equal independent slices of the qualified parent. No refit or layer choice. Run once on the "
                      "separately frozen untouched TRAIN book/host set, then all original quality gates only if admitted."}
    path = REPORT / "protocol.json"
    if path.exists() and study.read(path) != record:
        raise ValueError("The isolated V/O response comparison changed")
    if not path.exists():
        save(path, record)
    return record, previous


def preserved_weights(plan, previous):
    for file, h in previous["sha256"].items():
        study.original.source.verify(joint.OUT / file, h)
    names = [f"model.layers.{DEPTH}.self_attn.{side}.weight" for side in ("v_proj", "o_proj")]
    with safe_open(study.PARENT / "model.safetensors", framework="pt", device="cpu") as old, safe_open(
            joint.OUT / "model.safetensors", framework="pt", device="cpu") as paired:
        v, o = (paired.get_tensor(key) for key in names)
        keep = plan["keep"]
        if not torch.equal(v.view(torch.int16), old.get_tensor(names[0])[keep].view(torch.int16)) or not torch.equal(
                o.view(torch.int16), old.get_tensor(names[1])[:, keep].view(torch.int16)):
            raise ValueError("The single-layer V/O packet differs from its frozen exact source slices")
    return dict(zip(names, (v, o), strict=True))


@torch.inference_mode()
def verify_train(plan, values, device):
    model = study.load_paired_parent_vocab(study.PARENT, device)
    with study.olmo_layer_rope(model):
        references, _ = study.baseline(model, plan["training_windows"], False)
        tensors = {DEPTH: {"direct": tuple(w.to(device) for w in values.values())}}
        tested = study.measure(model, plan["training_windows"], references, tensors, {DEPTH: plan["keep"]}, {DEPTH: "direct"})
    scores = study.summaries({"candidate": tested}, study.CHECK_GATES)["candidate"]
    save(REPORT / "archive_check.json", scores | {"protocol_sha256": study.digest(REPORT / "protocol.json")})
    print("Single late V/O on independently frozen TRAIN", scores["passed"], scores["domains"], flush=True)
    del model, references, tensors
    gc.collect()
    torch.cuda.empty_cache()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=4)
    args = cli.parse_args()
    device = torch.device("cuda", args.device)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(device)
    with ExitStack() as scope:
        for p in (WORK / "run.lock", study.archive.base.ROOT.parent / f"cuda{args.device}.lease"):
            lock = scope.enter_context(p.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REPORT / "physical_audit.json").exists():
            return
        plan, previous = freeze()
        values = preserved_weights(plan, previous)
        verify_train(plan, values, device)
        with patch.multiple(study, REPORT=REPORT, WORK=WORK, OUT=OUT, ROLE=ROLE):
            study.export({"choices": {str(DEPTH): "direct"}, "keep": {str(DEPTH): plan["keep"]}}, values)
        if not study.read(REPORT / "archive_check.json")["passed"]:
            save(REPORT / "outcome.json", {"fit_selected": True, "train_archive_pass": False, "finished": True})


if __name__ == "__main__":
    main()
