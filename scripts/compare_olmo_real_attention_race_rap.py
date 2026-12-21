"""Compare archived RACE and RAP adaptations on the latest three C4 cohorts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from compression_nll import load_checkpoint
from eval_olmo_vocab_paired_parent import WINDOW
from eval_olmo_vocab_tail_radius import digest, read, result_row, seal, table, verify
from tokenizers import Tokenizer

from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences, wiki_windows
from drydistill.olmo_rope import olmo_layer_rope

PARENT = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap")
REFERENCE = Path("reports/query_compact/race_rap_reference6/manifest.json")
ROOT = PARENT / "race_rap_reference"
ART = Path("/tmp/dry_disutil_20261218/qk_projection_reference6")
LOCK = ROOT / "protocol.json"
ROLES = ("race", "rap")
COHORTS = ("fresh_c4", "previous_c4", "difficult_c4")
STUDENT = "rank384_real_attention"


def freeze():
    if LOCK.is_file():
        return locked()
    source, baseline = read(PARENT / "protocol.json"), read(REFERENCE)
    proof = read(PARENT / "quality.json")
    verify(PARENT / "protocol.json", proof["protocol_sha256"])
    teacher_tokenizer = baseline["calibration"]["tokenizer_sha256"]
    files = (Path(__file__), REFERENCE, PARENT / "protocol.json", PARENT / "quality.json", PARENT / "per_document.csv",
             PARENT / "construction.json", Path("src/drydistill/eval_score.py"), Path("src/drydistill/olmo_rope.py"),
             Path("scripts/compression_nll.py"), Path("scripts/eval_olmo_vocab_paired_parent.py"))
    models = {}
    for role in ROLES:
        canned = baseline["models"][f"{role}6"]
        payload = {"config.json": canned["config_sha256"], "mapping.json": canned["mapping_sha256"],
                   "model.safetensors": canned["model_sha256"], "tokenizer.json": teacher_tokenizer}
        for name, mark in payload.items():
            verify(ART / role / name, mark)
        models[role] = {"path": str(ART / role), "files": payload, "parameters": canned["parameters"]}
    ROOT.mkdir(parents=True, exist_ok=True)
    return seal(LOCK, {"pins": {str(p): digest(p) for p in files}, "models": models,
                       "settings": source["settings"] | {"seed": 2026122006},
                       "cohorts": {name: source[name] for name in COHORTS},
                       "student": read(PARENT / "construction.json")["model"]["parameters"],
                       "scope": "Identical C4 and a common BF16 scorer. Archived RACE/RAP are 6.000% Q/K-only adaptations; "
                                "the attention-swap model is 6.146% and changes the input vocabulary and FFN too."})


def locked():
    plan = read(LOCK)
    for name, mark in plan["pins"].items():
        verify(Path(name), mark)
    return plan


@torch.inference_mode()
def run(role, device):
    plan = locked()
    case = plan["models"][role]
    path = Path(case["path"])
    for name, mark in case["files"].items():
        verify(path / name, mark)
    model = load_checkpoint(path, device)
    if sum(t.numel() for t in model.parameters()) != case["parameters"]:
        raise ValueError("The physical baseline differs from the archived model")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    config, sets = plan["settings"], plan["cohorts"]
    difficult = sets["difficult_c4"]
    inputs = {"difficult_c4": list(sequences(Path(difficult["dir"]), difficult["task"], tokenizer, difficult["context"]))}
    for name in ("fresh_c4", "previous_c4"):
        inputs[name] = [t for row in sets[name]["records"] for t in wiki_windows(row["id"], row["ids"], WINDOW)]
    results = {}
    with olmo_layer_rope(model):
        for name in COHORTS:
            results[name] = score_task(model, list(batches(inputs[name], config["batch"])), config["chunk"], True)
            print(role, name, len(results[name]), flush=True)
    save(ROOT / f"{role}.json", {"protocol_sha256": digest(LOCK), "records": results})


def report():
    plan = locked()
    archived = defaultdict(list)
    with (PARENT / "per_document.csv").open() as stream:
        for row in csv.DictReader(stream):
            archived[row["cohort"], row["role"]].append({"id": row["id"], "tokens": int(row["tokens"]), "nll": float(row["nll"])})
    results = []
    for role in ROLES:
        data = read(ROOT / f"{role}.json")
        verify(LOCK, data["protocol_sha256"])
        for name in COHORTS:
            for reference in ("teacher", STUDENT):
                row, _ = result_row(name, role, reference, data["records"][name], archived[name, reference],
                                    np.random.default_rng(plan["settings"]["seed"]), plan)
                results.append(row)
    table(ROOT / "summary.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run":
        run(args.role, args.device)
    else:
        report()
