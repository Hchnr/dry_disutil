"""Run the original exact utility suite on the language-admitted global rank-1732 bundle."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import olmo32b_rare_output_global_control as trial
import score_olmo32b_vocab_branch_general as utility
import torch

OWNER = trial.REPORT / trial.ROLE
REPORT = OWNER / "original_utility"
BUNDLE = trial.OUT / trial.ROLE
QUALITY_ROLE = "rare_output_global_rank1732"
TASKS = {"pg19_2048", "c4_2048", "pg19_8192"}
base, shared = trial.base, trial.shared


def checked_load(folder, devices):
    manifest = base.read(folder / trial.first.accepted.MANIFEST)
    paid = base.read(trial.REPORT / "construction.json")
    if (Path(folder) != BUNDLE or manifest["role"] != trial.ROLE
            or shared.sha256(folder / trial.first.accepted.MANIFEST) != paid["files"]["manifest_sha256"]
            or manifest["physical_parameters"] != paid["physical_parameters"]):
        raise ValueError("Unexpected physical global basis for original project utility")
    model = trial.anchors.load(folder, devices)
    head = model.get_output_embeddings()
    if head.basis.shape != (trial.RANK, trial.WIDTH) or head.coefficients.shape != (trial.TAIL, trial.RANK):
        raise ValueError("Global basis geometry changed on standalone full-native reload")
    return model


def freeze_language(devices):
    candidate = base.read(OWNER / "admission.json")
    holds = base.read(OWNER / "holdout.json")
    if (not candidate["admitted"] or not candidate["native_parity"] or set(holds) != TASKS
            or not all(x["passes_2pct"] and x["paired_ratio_95ci"][1] <= 1.02 for x in holds.values())):
        raise ValueError("The global basis must first pass all preexisting teacher-paired language gates")
    references = [Path(__file__), Path(trial.__file__), Path(utility.__file__), Path(trial.anchors.__file__),
                  trial.REPORT / "construction.json", trial.REPORT / "protocol.json",
                  OWNER / "admission.json", OWNER / "holdout.json", BUNDLE / trial.first.accepted.MANIFEST]
    for stage, metrics in (("development",candidate["development"]),("holdout",holds)):
        for name, compare in metrics.items():
            raw = OWNER / stage / f"{name}.jsonl"
            if shared.sha256(raw) != compare["scores_sha256"]:
                raise ValueError("The completed language admission raw items changed")
            references.append(raw)
    packet = {"source_sha256": {str(p): shared.sha256(p) for p in references},
              "strict_passed_3_original_holdouts": sorted(TASKS),
              "devices": [str(d) for d in devices], "scope": "Original retained full 5934-choice and WikiText-2 test."}
    trigger = REPORT / "language_admission.json"
    if trigger.exists() and base.read(trigger) != packet:
        raise ValueError("Frozen global utility admission changed")
    if not trigger.exists():
        shared.save(trigger, packet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(5,6))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Use two different devices")
    devices = [torch.device(f"cuda:{i}") for i in args.devices]
    REPORT.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        freeze_language(devices)
        for i in sorted(args.devices):
            lease = locks.enter_context((base.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        with patch.multiple(utility, REPORT=REPORT, RAW=BUNDLE / "utility_raw", FOLDER=BUNDLE,
                            ROLE=QUALITY_ROLE, load_bundle=checked_load):
            utility.run(devices)


if __name__=="__main__":
    main()
