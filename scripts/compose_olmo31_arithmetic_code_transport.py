"""Compose disjoint native arithmetic and code weights without refitting."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from scripts import eval_olmo31_layer_arithmetic_attention_blind as math_eval
from scripts import eval_olmo31_sorting_ffn_margins as code_eval
from scripts.ifeval_run import sha, verify, write_json


fit, study = code_eval.fit, code_eval.study
REPORT = fit.REPORT / "joint_arithmetic_code"
WORK = fit.WORK / "joint_arithmetic_code"
LOCK, MODEL = REPORT / "protocol.json", REPORT / "checkpoint.json"
CHECKPOINT = WORK / "compose_native"


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    code = study.leases.pinned(fit.PROOF)
    cold_code = study.leases.pinned(code_eval.COLD)
    math_path = math_eval.EXP.REPORT
    math_cold_path = math_eval.qualification.OUT
    math = study.READ(math_path)
    math_cold = study.READ(math_cold_path)
    verify(math_path, math_cold["manifest_sha256"])
    if not cold_code["cold_passed"] or not math_cold["passed"]:
        raise ValueError("Both existing physical components must be cold-qualified")
    base = study.freeze()["models"]["fixed_masked"]
    pieces = [(code["physical_delta"]["matrix"], code["model"]), (math["changed_tensor"], math)]
    if math["parent_weights_sha256"] != base["weights_sha256"] or pieces[0][0] == pieces[1][0]:
        raise ValueError("The changes need a common parent and disjoint tensor support")
    for _, spec in pieces:
        if any(spec[key] != base[key] for key in ("parameters", "config_sha256", "tokenizer_sha256")):
            raise ValueError("Native format or parameter budget differs")
    refs = (Path(__file__), study.LOCK, fit.PROOF, code_eval.COLD, code_eval.HELD,
            math_path, math_cold_path, math_eval.LOCK)
    rule = {"pins": {str(p): sha(p) for p in refs}, "base": base, "pieces": dict(pieces),
            "scope": "Copy the already frozen layer-30 arithmetic attention O weights and last-layer sorting "
                     "FFN down weights from the shared fixed-fusion parent. No composition fitting or new "
                     "author texts. Replay both original source witnesses before joint evaluation."}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    write_json(LOCK, rule)
    return rule


def export():
    if MODEL.exists():
        return study.leases.pinned(MODEL)
    plan = freeze()
    base = plan["base"]
    root = Path(base["path"])
    baseline = root / "model.safetensors"
    verify(baseline, base["weights_sha256"])
    pieces = {}
    for key, spec in plan["pieces"].items():
        path = Path(spec["path"]) / "model.safetensors"
        verify(path, spec["weights_sha256"])
        with safe_open(path, framework="pt", device="cpu") as weights:
            pieces[key] = weights.get_tensor(key)
    if not CHECKPOINT.exists():
        with TemporaryDirectory(dir=WORK, prefix="staging-") as staging:
            stage = Path(staging) / "model"
            stage.mkdir()
            with safe_open(baseline, framework="pt", device="cpu") as source:
                tensors = {key: source.get_tensor(key) for key in source.keys()}
                for key, value in pieces.items():
                    if tensors[key].shape != value.shape or tensors[key].dtype != value.dtype:
                        raise ValueError(f"Native parameter format differs for {key}")
                    tensors[key] = value
                save_file(tensors, stage / baseline.name, metadata=source.metadata())
            del tensors
            for path in root.iterdir():
                if path.is_file() and path.suffix not in (".safetensors", ".bin"):
                    shutil.copy2(path, stage / path.name)
            stage.rename(CHECKPOINT)
    output = CHECKPOINT / baseline.name
    count, changed = 0, {}
    with safe_open(baseline, framework="pt", device="cpu") as src, safe_open(output, framework="pt", device="cpu") as dst:
        if src.keys() != dst.keys() or src.metadata() != dst.metadata():
            raise ValueError("Composition altered the tensor inventory")
        for key in src.keys():
            a, b = src.get_tensor(key), dst.get_tensor(key)
            expected = pieces.get(key, a)
            if b.dtype != expected.dtype or not torch.equal(b.view(torch.uint8), expected.view(torch.uint8)):
                raise ValueError(f"Serialized physical bits differ for {key}")
            if key in pieces:
                changed[key] = int((a != b).sum())
            count += b.numel()
    if count != study.PARAMS or not all(changed.values()):
        raise ValueError("Composition changed budget or lost a materialized tensor")
    receipt = {"pins": {str(LOCK): sha(LOCK)}, "path": str(CHECKPOINT), "parameters": count,
               "weights_sha256": sha(output), "tokenizer_sha256": sha(CHECKPOINT / "tokenizer.json"),
               "config_sha256": sha(CHECKPOINT / "config.json"), "changed_values": changed}
    write_json(MODEL, receipt)
    print("physical joint model", receipt, flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "export"), default="export", nargs="?")
    args = parser.parse_args()
    export() if args.stage == "export" else freeze()
