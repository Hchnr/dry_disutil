"""Prospectively verify the already-fit 64-channel subset after the 128-channel C4 miss."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch
import olmo32b_last_ffn_author_robust as robust


data, peak, trial = robust.data, robust.peak, robust.trial
base, shared = trial.base, trial.shared
REPORT = robust.REPORT.with_name("last_ffn_nested64")
OUT = robust.OUT.with_name(REPORT.name)
ROLE = "rank128_last_ffn_nested64"
SAVE = 64 * 3 * 5120
TARGET = trial.rows.TARGET - SAVE
SALT = "olmo32b-nested-pg64-prospective-train-check-v1"


def fresh_check():
    previous = base.read(robust.REPORT / "training_windows.json")["windows"]
    used = [r for split in previous.values() for r in split]
    ids = {r["id"] for r in used}
    hashes = {r["source_sha256"] for r in used}
    hosts = {r["host"] for r in used if "host" in r}
    tokenizer = data.Tokenizer.from_file(str(trial.PARENT / "tokenizer.json"))
    with patch.multiple(data, SALT=SALT, PG_FIT=0, PG_CHECK=20, C4_FIT=24, C4_CHECK=32):
        pg, list_hash, count = data.pg_documents(tokenizer)
        c4 = data.c4_documents()
    pg = [r for r in pg["check"] if r["id"] not in ids and r["source_sha256"] not in hashes][:16]
    c4 = [r for split in c4.values() for r in split if r["id"] not in ids and r["host"] not in hosts and
          r["source_sha256"] not in hashes][:24]
    if len(pg) != 16 or len(c4) != 24:
        raise ValueError("Insufficient fresh TRAIN books or hosts")
    return pg + c4, list_hash, count


def freeze(devices):
    check = base.read(robust.REPORT / "archive_check.json")
    previous = base.read(robust.REPORT / "outcome.json")
    if (check["selected_mask"] != "pg19_directional/128" or check["predevelopment_archive_pass"] or
            not previous["finished"] or previous["selected"] is not None or previous["independent_pass"]):
        raise ValueError("Expected the prospectively rejected larger physical mask")
    fit = base.read(robust.REPORT / "fit_selection.json")
    drop = fit["ranked_masks"]["pg19_directional/64"]
    if len(drop) != 64 or not set(drop) < set(check["drop"]) or not fit["fit"]["pg19_directional/64"]["passed"]:
        raise ValueError("Expected the previously frozen passing nested 64-channel subgroup")
    paths = (Path(__file__), Path(data.__file__), Path(robust.__file__), Path(trial.__file__),
             robust.REPORT / "fit_selection.json", robust.REPORT / "archive_check.json", robust.REPORT / "outcome.json",
             robust.REPORT / "training_windows.json", trial.PARENT / trial.MANIFEST,
             trial.rows.REPORT / "outcome.json", shared.REPORT / "protocol.json")
    lock = {"source_sha256": {str(p): shared.sha256(p) for p in paths}, "devices": list(map(str, devices)),
            "physical_parameters": TARGET, "removed_parameters": SAVE, "drop": drop,
            "rule": "Restore 64 removed channels to the rejected 128-channel group using the "
                    "existing FIT-frozen nested 64 mask. Do not change or refit the mask or add an output correction. "
                    "Apply the same native BF16 CHECK thresholds on a new hash-selected training partition, excluding "
                    "every book and host in the previous robust experiment as well as the prior archived routes. "
                    "Only after passing, run the original three development panels with the cold physical checkpoint.",
            "limits": {"worst_document_nll": robust.CHECK_WORST, "mean_domain_nll": robust.CHECK_MEAN,
                       "mean_full_vocab_kl": robust.CHECK_KL}, "new_teacher_forwards": 0, "new_optimization_steps": 0}
    path = REPORT / "protocol.json"
    if path.exists():
        old = base.read(path)
        if any(old[k] != v for k, v in lock.items()):
            raise ValueError("The prospective nested mask protocol changed")
        return old
    windows, list_hash, list_count = fresh_check()
    lock |= {"windows": windows, "official_pg19_train_list_sha256": list_hash,
             "official_pg19_train_list_count": list_count,
             "new_model_input_positions": sum(len(r["ids"]) - 1 for r in windows)}
    shared.save(path, lock)
    return lock


@torch.inference_mode()
def build(devices, lock):
    print("Cold parent native nested-mask verification", flush=True)
    model = trial.rows.load_candidate(trial.PARENT, devices)
    device = model.model.layers[trial.DEPTH].mlp.down_proj.weight.device
    weights = robust.shorten(model, torch.tensor(lock["drop"], device=device))
    with shared.olmo_layer_rope(model):
        records = peak.capture(model, lock["windows"])
        scores = robust.native_scores(model, records, {ROLE: weights})
    checked = robust.summarize(scores, robust.CHECK_MEAN, robust.CHECK_WORST, robust.CHECK_KL)[ROLE]
    check = {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "predevelopment_archive_pass": checked["passed"],
             "drop": lock["drop"], "donors": [], "per_domain": checked["domains"], "per_document": checked["documents"],
             "exact_parent_terminal_boundary_replay": True}
    shared.save(REPORT / "archive_check.json", check)
    print("Separate nested64 native TRAIN check", check["predevelopment_archive_pass"], check["per_domain"], flush=True)
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    widths[trial.DEPTH] -= len(lock["drop"])
    changed = {f"model.layers.{trial.DEPTH}.mlp.{side}.weight": w.cpu().contiguous() for side, w in weights.items()}
    del model, weights, records
    gc.collect()
    torch.cuda.empty_cache()
    exporter = trial.prior.previous.exporter
    with patch.multiple(exporter, PARENT=trial.PARENT, OUT=OUT, ROLE=ROLE):
        receipt = exporter.export({"parameters": TARGET}, changed, widths)
    shared.save(REPORT / "construction.json", receipt | {"archive_check_sha256": shared.sha256(REPORT / "archive_check.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", d) for d in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    with ExitStack() as scope:
        for path in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
            lease = scope.enter_context(path.open("a"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(devices)
        if not (REPORT / "construction.json").exists():
            build(devices, plan)
        if not (REPORT / "outcome.json").exists():
            with patch.multiple(trial, REPORT=REPORT, OUT=OUT, ROLE=ROLE, SAVE=SAVE, TARGET=TARGET):
                trial.evaluate(devices)


if __name__ == "__main__":
    main()
