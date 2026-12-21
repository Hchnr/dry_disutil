"""Test an upper-tail protected, direct final SwiGLU deletion against untouched train windows."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch

import olmo32b_last_ffn_logit_fold as trial


REPORT = trial.REPORT.with_name("last_ffn_peak_protected256")
OUT = trial.OUT.with_name(REPORT.name)
ROLE = "rank128_last_ffn_peak_protected256"
base, shared, archived = trial.base, trial.shared, trial.archived
SALT = "olmo32b-final-ffn-peak-protected256-train-v1"


def select_windows(old):
    original = trial.select_windows()
    if original != old["windows"]:
        raise ValueError("The previous archive boundary selection changed")
    used = (base.read(trial.c4.REPORT / "natural_fit_windows.json") +
            [r for split in original.values() for r in split if r["domain"] == "c4_train"] +
            [r for split in base.read(archived.REPORT / "protocol.json")["windows"].values()
             for r in split if r["domain"] == "c4_train"])
    considered = {r.get("document", r.get("id")) for r in used}
    hosts = {r["host"] for r in used}
    choices = sorted(base.read(trial.c4.SOURCE), key=lambda r: hashlib.sha256(
        f"{SALT}/{r['document']}/{r['position']}".encode()).digest())
    windows = {}
    for split, count in (("fit", 24), ("check", 16)):
        additions = []
        for row in choices:
            doc, host = row["document"], row["host"]
            if doc in considered or host in hosts or len(row["ids"]) != 64:
                continue
            if not doc.startswith("official-c4-en-train-00000/"):
                raise ValueError("Encountered an unexpected C4 split")
            considered.add(doc)
            hosts.add(host)
            additions.append({"id": doc, "host": host, "domain": "c4_train",
                              "offset": row["position"] - 64, "source_sha256": row["normalized_document_sha256"],
                              "ids": [*row["ids"], row["target"]]})
            if len(additions) == count:
                break
        if len(additions) != count:
            raise ValueError("Insufficient distinct archived C4 hosts")
        windows[split] = additions
    books = base.read(archived.archive.PG_ARCHIVE)["training"]["books"]
    for book in books:
        for offset in (1537, 1666):
            ids = book["ids"][offset:offset + 121]
            if len(ids) != 121:
                raise ValueError("Incomplete independent PG training interval")
            windows["check"].append({"id": f"{book['id']}@{offset}", "domain": "pg19_train", "offset": offset,
                                     "source_sha256": book["source_sha256"], "ids": ids})
    return windows


def freeze(devices, old):
    if base.read(trial.REPORT / "outcome.json")["archive_check_pass"]:
        raise ValueError("This preconditioned follow-up requires the original rejection")
    windows = select_windows(old)
    sources = (Path(__file__), Path(trial.__file__), Path(archived.__file__), trial.PARENT / trial.MANIFEST,
               trial.REPORT / "outcome.json", trial.REPORT / "archive_check.json", trial.REPORT / "protocol.json",
               trial.OUT / "boundaries.pt", trial.c4.SOURCE, archived.archive.PG_ARCHIVE)
    lock = {"source_sha256": {str(p): shared.sha256(p) for p in sources}, "windows": windows,
            "devices": list(map(str, devices)), "physical_parameters": trial.TARGET,
            "physical_removed": trial.SAVE, "new_corpus_scans": 0, "learned_parameters": 0,
            "replayed_old_training_positions": sum(len(r["ids"]) - 1 for w in windows.values() for r in w),
            "rule": "Use both folds of the previous rejected experiment as training evidence and add 24 C4 TRAIN hosts. "
                    "For each token and channel, take the squared gated contribution magnitude relative to the full "
                    "BF16 down output norm. Compute each document's mean contribution and peak contribution per "
                    "channel. Delete 256 channels ranked lowest by the worst document's peak plus mean. Preserve all "
                    "remaining down columns and gate/up rows bitwise. Run the same original archive bounds on "
                    "untouched C4 TRAIN hosts and non-overlapping offsets from the same two PG19 TRAIN books."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != lock:
        raise ValueError("Peak-protected protocol changed")
    if not path.exists():
        shared.save(path, lock)
    return windows


def capture(model, windows):
    records = {}
    for length in sorted({len(r["ids"]) - 1 for r in windows}):
        group = [r for r in windows if len(r["ids"]) == length + 1]
        with patch.object(archived, "PREFIX", length):
            found = archived.capture(model, group)
        records.update({key: {k: v[:, length // 2:].cpu().contiguous() if isinstance(v, torch.Tensor) else v
                              for k, v in row.items()} for key, row in found.items()})
    return records


@torch.inference_mode()
def build(devices, old, windows):
    print("Loading qualified parent for peak-protected direct pruning", flush=True)
    model = trial.rows.load_candidate(trial.PARENT, devices)
    layer = model.model.layers[trial.DEPTH]
    down = layer.mlp.down_proj.weight.detach()
    norm = down.float().square().sum(0)
    with shared.olmo_layer_rope(model):
        replay = capture(model, windows["fit"])
        fit = old["records"]["fit"] | old["records"]["check"] | replay
        maxima = []
        for row in fit.values():
            gated, boundary = (row[k].squeeze(0).to(down.device) for k in ("gated", "down"))
            relative = gated.float().square() * archived.inverse_energy(boundary)[:, None]
            maxima.append((relative.amax(0) + relative.mean(0)) * norm)
        score = torch.stack(maxima).amax(0)
        drop = score.argsort(stable=True)[:trial.DROP].sort().values
        prior_drop = torch.tensor(base.read(trial.REPORT / "archive_check.json")["drop"], device=drop.device)
        overlap = int(torch.isin(drop, prior_drop).sum())
        keep = torch.arange(down.shape[1], device=down.device)
        keep = keep[~torch.isin(keep, drop)]
        changes = {"gate_proj": layer.mlp.gate_proj.weight.detach()[keep].contiguous(),
                   "up_proj": layer.mlp.up_proj.weight.detach()[keep].contiguous(),
                   "down_proj": down[:, keep].contiguous()}
        check = trial.assess(model, capture(model, windows["check"]), changes, changes["down_proj"])
    for summary in (*check["per_domain"].values(), *check["per_document"].values()):
        if summary.pop("logit_fold") != summary["direct"]:
            raise ValueError("A duplicate direct replay returned different results")
    check |= {"protocol_sha256": shared.sha256(REPORT / "protocol.json"), "drop": drop.tolist(), "donors": [],
              "old_mask_overlap": overlap, "selected_peak_score_minimum": float(score[drop].min()),
              "selected_peak_score_maximum": float(score[drop].max())}
    shared.save(REPORT / "archive_check.json", check)
    print("Peak-protected result", check["predevelopment_archive_pass"], check["per_domain"], flush=True)
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    widths[trial.DEPTH] -= trial.DROP
    changed = {f"model.layers.{trial.DEPTH}.mlp.{name}.weight": w.cpu().contiguous() for name, w in changes.items()}
    del layer, model, changes, down
    gc.collect()
    torch.cuda.empty_cache()
    exporter = trial.prior.previous.exporter
    with patch.multiple(exporter, PARENT=trial.PARENT, OUT=OUT, ROLE=ROLE):
        receipt = exporter.export({"parameters": trial.TARGET}, changed, widths)
    shared.save(REPORT / "construction.json", receipt | {"archive_check_sha256": shared.sha256(REPORT / "archive_check.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", d) for d in args.devices]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        for path in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
            lock = scope.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = torch.load(trial.OUT / "boundaries.pt", weights_only=True)
        windows = freeze(devices, old)
        if not (REPORT / "construction.json").exists():
            build(devices, old, windows)
        if not (REPORT / "outcome.json").exists():
            with patch.multiple(trial, REPORT=REPORT, OUT=OUT, ROLE=ROLE):
                trial.evaluate(devices)


if __name__ == "__main__":
    main()
