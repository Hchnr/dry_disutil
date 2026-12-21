"""Run the complete teacher and fixed composed parent on the frozen authored panel."""

import argparse
import fcntl
import gc
from importlib.metadata import version
from inspect import getfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import eval_olmo3_think_panel_students as dense_loader
from scripts import olmo3_execution_panel as panel
from scripts.ifeval_run import sha, verify, write_json


REPORT = panel.REPORT / "gpu3_teacher_parent"
WORK = panel.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
TEACHER = "interp75"
ROLES = (TEACHER, panel.BASE)
SPLITS = ("adapt", "check")
GPU = 3
SEED = 140549
DRAWS = 20_000
DENSE_REPORT = panel.CORE.panel.REPORT / "weight_only_row_transport" / "anchor_alias_rows"
DENSE_RECEIPT = DENSE_REPORT / "interpolate_75.json"
BASE_RECEIPT = panel.previous.REPORT / f"{panel.BASE}.json"


def freeze():
    if LOCK.exists():
        result = panel.READ(LOCK)
        for path, digest in result["pins"].items():
            verify(Path(path), digest)
        return result

    original = panel.freeze()
    expected = (original["batch"], original["cap"], original["stops"],
                tuple(len(original["cases"][split]) for split in SPLITS))
    if expected != (4, 768, [100257, 100265], (12, 12)):
        raise ValueError("Unexpected frozen authored panel settings")
    if any("reference" in case for case in original["cases"]["check"]):
        raise ValueError("The sequestered panel should contain no reference text")

    base = panel.READ(BASE_RECEIPT)
    verify(panel.previous.LOCK, base["protocol_sha256"])
    dense_receipt = panel.READ(DENSE_RECEIPT)
    verify(DENSE_REPORT / "protocol.json", dense_receipt["protocol_sha256"])
    dense = dense_receipt["model"]
    source_report = panel.CORE.REPORT / "protocol.json"
    if dense != panel.READ(source_report)["fused"] or base != original["baseline"]:
        raise ValueError("The dense teacher or compressed parent differs from its frozen source")
    if (dense_receipt["parameters"], base["parameters"]) != (7_298_011_136, 6_933_386_752):
        raise ValueError("Unexpected complete or compressed parameter volume")
    if any(path.stat().st_mtime_ns > panel.LOCK.stat().st_mtime_ns for path in (DENSE_RECEIPT, BASE_RECEIPT)):
        raise ValueError("Both fixed checkpoint receipts must predate the new panel lock")

    directory = Path(dense["path"])
    dense_files = dense["shards"] | {
        name: sha(directory / name)
        for name in ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json")
    }
    if dense_files["tokenizer.json"] != base["files"]["tokenizer.json"]:
        raise ValueError("Input and output tokenizer bytes must match")
    if dense_files["generation_config.json"] != base["files"]["generation_config.json"]:
        raise ValueError("Generation metadata must match")
    names = {
        TEACHER: dense | {"files": dense_files, "parameters": dense_receipt["parameters"],
                         "receipt": str(DENSE_RECEIPT)},
        panel.BASE: base | {"receipt": str(BASE_RECEIPT)},
    }
    sources = (Path(__file__), panel.LOCK, Path(panel.__file__), Path(panel.canonical.__file__),
               Path(getfile(dense_loader.native.load_model)), DENSE_RECEIPT, DENSE_REPORT / "protocol.json",
               source_report, BASE_RECEIPT, panel.previous.LOCK, Path(panel.CORE.panel.__file__),
               Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/code_test.py"),
               Path("src/drydistill/_isolated_python.py"))

    result = {
        "kind": "independent same-device comparator of two fixed physical checkpoints",
        "source_panel_protocol": str(panel.LOCK),
        "source_panel_sha256": sha(panel.LOCK),
        "models": names,
        "settings": {k: original[k] for k in ("batch", "cap", "stops")},
        "splits": {split: [case["id"] for case in original["cases"][split]] for split in SPLITS},
        "gpu": GPU,
        "inference": {"draws": DRAWS, "seed": SEED, "interval": "paired percentile 95% by question within split"},
        "independence": "Both physical checkpoints predate the new authored panel. ADAPT and CHECK are used "
                        "for frozen-comparator inference only. These comparator runs perform zero fitting, "
                        "model selection, or weight updates. No comparator outcome enters the separate candidate fit.",
        "disclosure": "Comparison outcomes remain in the private work directory until fitting is frozen "
                      "or the task owner explicitly requests them.",
        "runtime": {name: version(name) for name in ("torch", "transformers", "tokenizers", "numpy")},
        "pins": {str(path): sha(path) for path in sources},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, result)
    return result


def write_private(path, value):
    panel.canonical.cohort.held.reserved.write_private(path, value)


def generate_roles(plan):
    original = panel.freeze()
    verify(panel.LOCK, plan["source_panel_sha256"])
    cases_by_split = original["cases"]
    cases = [case for split in SPLITS for case in cases_by_split[split]]
    lease_path = panel.CORE.panel.WORK.parent / f"cuda{GPU}.lease"
    with lease_path.open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(f"cuda:{GPU}")
        torch.cuda.set_device(GPU)
        torch.set_float32_matmul_precision("highest")
        properties = torch.cuda.get_device_properties(GPU)
        device_info = {"gpu": GPU, "name": properties.name, "uuid": str(properties.uuid)}
        for role in ROLES:
            path = WORK / f"{role}.json"
            if path.exists():
                raw = panel.READ(path)
                if raw["protocol_sha256"] != sha(LOCK) or raw["role"] != role or raw["device"] != device_info:
                    raise ValueError(f"Stale comparator trajectory for {role}")
                for split in SPLITS:
                    panel.canonical.verify_rows({"rows": raw["rows"][split]}, cases_by_split[split], plan["settings"])
                continue
            spec = plan["models"][role]
            print(f"GPU{GPU} launching fixed comparator {role}", flush=True)
            if role == TEACHER:
                with patch.object(panel.canonical, "cases_for", return_value=cases), patch.object(
                        panel.canonical, "load_paired_parent_vocab",
                        side_effect=lambda _path, dev: dense_loader.native.load_model(spec, dev)[0]):
                    rows = panel.canonical.generate(plan, role, device)
            else:
                with patch.object(panel.canonical, "cases_for", return_value=cases):
                    rows = panel.canonical.generate(plan, role, device)
            panel.canonical.verify_rows({"rows": rows}, cases, plan["settings"])
            first_size = len(cases_by_split[SPLITS[0]])
            write_private(path, {"protocol_sha256": sha(LOCK), "role": role, "device": device_info,
                                 "rows": {SPLITS[0]: rows[:first_size], SPLITS[1]: rows[first_size:]}})
            gc.collect()
            torch.cuda.empty_cache()
            print(f"GPU{GPU} completed fixed comparator {role}", flush=True)


def compare(plan):
    outputs = {}
    receipts = {}
    original = panel.freeze()
    for role in ROLES:
        path = WORK / f"{role}.json"
        raw = panel.READ(path)
        if raw["protocol_sha256"] != sha(LOCK) or raw["role"] != role or raw["device"]["gpu"] != GPU:
            raise ValueError(f"Wrong comparator provenance for {role}")
        outputs[role] = raw
        model = plan["models"][role]
        receipts[role] = {"raw_path": str(path), "raw_sha256": sha(path), "device": raw["device"],
                          "model_path": model["path"], "model_receipt": model["receipt"],
                          "model_receipt_sha256": plan["pins"][model["receipt"]],
                          "model_files": model["files"], "parameters": model["parameters"]}
    if outputs[TEACHER]["device"] != outputs[panel.BASE]["device"]:
        raise ValueError("Comparator changed devices")

    inference = plan["inference"]
    rng = np.random.default_rng(inference["seed"])
    results = {}
    for split in SPLITS:
        cases = original["cases"][split]
        runs = {role: panel.canonical.verify_rows({"rows": outputs[role]["rows"][split]}, cases, plan["settings"])
                for role in ROLES}
        comparisons = list(zip(runs[TEACHER], runs[panel.BASE], strict=True))
        same = [(a["tokens"], a["finish"]) == (b["tokens"], b["finish"]) for a, b in comparisons]
        if any(equal and a["correct"] != b["correct"] for equal, (a, b) in zip(same, comparisons, strict=True)):
            raise ValueError("Same trajectory received different scores")
        delta = np.array([int(a["strict"]) - int(b["strict"]) for a, b in comparisons])
        draws = rng.integers(len(cases), size=(inference["draws"], len(cases)))
        results[split] = {
            "counts": {role: {"n": len(rows), "strict": sum(r["strict"] for r in rows),
                              "correct": sum(r["correct"] for r in rows), "eos": sum(r["finish"] == "eos" for r in rows)}
                       for role, rows in runs.items()},
            "exact_tokens_and_finish": sum(same),
            "dense_minus_joint_strict_pp": float(100 * delta.mean()),
            "paired_95ci_pp": (100 * np.quantile(delta[draws].mean(axis=1), [.025, .975])).tolist(),
            "dense_wins": [case["id"] for case, d in zip(cases, delta, strict=True) if d > 0],
            "joint_wins": [case["id"] for case, d in zip(cases, delta, strict=True) if d < 0],
        }
    paired = WORK / "paired.json"
    if not paired.exists():
        write_private(paired, {"protocol_sha256": sha(LOCK), "kind": plan["kind"], "independence": plan["independence"],
                               "results": results, "receipts": receipts})
    else:
        expected = panel.READ(paired)
        if expected["protocol_sha256"] != sha(LOCK) or expected["results"] != results or expected["receipts"] != receipts:
            raise ValueError("Saved private pairing changed")
    write_json(REPORT / "completion.json", {
        "protocol_sha256": sha(LOCK), "kind": plan["kind"], "independence": plan["independence"],
        "gpu": GPU, "splits": {split: len(cases) for split, cases in plan["splits"].items()},
        "private_paired_path": str(paired), "private_paired_sha256": sha(paired), "receipts": receipts,
    })
    print("GPU3 comparator and private pairing complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "run"))
    options = parser.parse_args()
    frozen = freeze()
    if options.operation == "run":
        generate_roles(frozen)
        compare(frozen)
    else:
        print("Frozen GPU3 comparator", sha(LOCK), flush=True)
