"""Fit the same value widths on the same book tokens with/without cache resets."""

import argparse
import fcntl
import re
from contextlib import ExitStack
from hashlib import sha256 as digest
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_adjoint_budget as shared
import requests
import torch
from tokenizers import Tokenizer

base, ranks, release = shared.base, shared.ranks, shared.release
REPORT = base.REPORT / "pg19_training_context_fit_120"
OUT = base.OUT / "pg19_training_context_fit_120"
LIST = "https://huggingface.co/datasets/deepmind/pg19/raw/4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b/data/train_files.txt"
BUCKET = "https://storage.googleapis.com/deepmind-gutenberg/"
LENGTH = 2048
ROLES = ("four_resets_per_book", "continuous_book_context")


def fit_tokens(tokenizer):
    download = requests.get(LIST, timeout=(8, 30))
    download.raise_for_status()
    paths = list(dict.fromkeys(download.text.splitlines()))
    if len(paths) != 28602 or any(not re.fullmatch(r"train/\d+\.txt", p) for p in paths):
        raise ValueError("Expected the original 28,602 PG-19 training book entries")
    forbidden = {str(p).rsplit("-", 1)[-1] for scope in ("pg19", "pg19_long")
                 for manifest in release.read(Path("data") / scope / "manifest.json").values()
                 for p in manifest["books"]}
    order = sorted(paths, key=lambda p: digest(f"drydistill-pg19-context-32b-v1/{p}".encode()).digest())
    chosen = []
    for item in order:
        if Path(item).stem in forbidden:
            continue
        result = requests.get(BUCKET + item, timeout=(8, 30))
        result.raise_for_status()
        source = result.content.decode("utf-8")
        prefix = source[:48000]
        if not prefix or sum(ch.isascii() for ch in prefix) / len(prefix) < 0.95:
            continue
        tokens = tokenizer.encode(prefix, add_special_tokens=False).ids
        if len(tokens) >= 2 * LENGTH:
            chosen.append({"id": Path(item).stem, "source": BUCKET + item, "token_offset": LENGTH,
                           "source_sha256": digest(result.content).hexdigest(), "ids": tokens[LENGTH:2*LENGTH]})
        if len(chosen) == 2:
            break
    if len(chosen) != 2:
        raise ValueError("No two eligible disjoint PG-19 training books")
    return {"index": LIST, "index_sha256": digest(download.content).hexdigest(), "books": chosen}


def freeze(devices, tokenizer):
    original = base.REPORT / "protocol.json"
    control = ranks.report_path(120)
    frozen = release.read(control / "construction.json")["roles"]["postnorm_allocated"]
    reference = release.read(control / "result.json")["roles"]["postnorm_allocated"]["development"]
    control_rows = {name: str(control / "postnorm_allocated" / "development" / f"{name}.jsonl") for name in reference}
    if any(base.sha256(Path(path)) != reference[name]["scores_sha256"] for name, path in control_rows.items()):
        raise ValueError("Archived development rows changed")
    source = (Path(__file__), Path(ranks.__file__), Path(shared.__file__), original, control / "construction.json",
              control / "result.json", release.DEFAULT_PACKAGE / "standalone.json", Path("data/pg19/manifest.json"),
              Path("data/pg19_long/manifest.json"))
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    fitting = release.read(lock)["training"] if lock.exists() else fit_tokens(tokenizer)
    plan = {"sources_sha256": {str(path): base.sha256(path) for path in source}, "devices": list(map(str, devices)),
            "roles": list(ROLES), "split": 32, "training": fitting, "unique_training_tokens": 4096,
            "widths": frozen["widths"], "parameters": frozen["student_parameters"], "control_scores": control_rows,
            "data_rule": "Take the first two eligible PG-19 train books sorted by the frozen salted SHA256, "
                         "exclude all PG-19 validation/test book IDs, require >=95% ASCII in the first 48000 "
                         "characters and >=4096 source tokens there. Use source token interval [2048,4096) "
                         "of each. Replay the same ids with 512 or 2048 contiguous context. No teacher or NLL "
                         "gradients. Fit all per-layer value bases at the same frozen per-group ranks.",
            "admission": "Compare both actual packed BF16 models; only the two original teacher-paired upper "
                         "bounds <=2% can open the original 2K/8K holdouts. Earlier same-width WikiText settings "
                         "are historical comparators, not the matched context-length control."}
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("Context-length comparison changed")
    if not lock.exists():
        base.save(lock, plan)
    return release.read(original), plan


def factor(model, parent, inputs, device):
    run_parent = {**parent, "calibration": {**parent["calibration"], "frozen_input_tokens": inputs}}
    cov = ranks.collect_document_cov(model, run_parent, device)
    bases = {}
    for i, docs in cov.items():
        layer, _, o = ranks.original_vo(model, i)
        metric = o * layer.post_attention_layernorm.weight.double()[None, None, :, None]
        a, b, _ = ranks.basis_and_risk(torch.stack(docs).to(o.device), (metric.mT @ metric).sum(1))
        bases[i] = (a, b)
    return bases


@torch.inference_mode()
def run(devices):
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    ref, plan = freeze(devices, tokenizer)
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    long = [entry["ids"] for entry in plan["training"]["books"]]
    short = [doc[i:i+512] for doc in long for i in range(0, LENGTH, 512)]
    widths = {int(i): row for i, row in plan["widths"].items()}
    results, receipts = {}, {}
    with shared.olmo_layer_rope(model):
        for role, windows in zip(ROLES, (short, long), strict=True):
            started = monotonic()
            bases = factor(model, ref, windows, devices[0])
            with patch.object(shared, "OUT", OUT):
                receipt = shared.export(model, plan, bases, widths, role)
            receipts[role] = {**receipt, "fit_windows": len(windows), "seconds": monotonic() - started}
            base.save(REPORT / "construction.json", {"roles": receipts})
            with ranks.installed(model, receipt), patch.object(base, "REPORT", REPORT):
                dev = base.evaluate(model, tokenizer, ref, role, "development")
                ok = all(cohort["passes_2pct"] for cohort in dev.values())
                hold = base.evaluate(model, tokenizer, ref, role, "holdout") if ok else None
            comparisons = {k: shared.compare(Path(plan["control_scores"][k]), REPORT / role / "development" /
                                             f"{k}.jsonl") for k in dev}
            results[role] = {"development": dev, "holdout": hold, "vs_wikitext_same_budget": comparisons,
                             "passes_language_gate": hold is not None and all(x["passes_2pct"] for x in hold.values())}
            base.save(REPORT / "result.json", {"protocol_sha256": base.sha256(REPORT / "protocol.json"), "roles": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Select two distinct devices")
    torch.set_num_threads(6)
    with ExitStack() as leases:
        for index in sorted(args.devices):
            file = leases.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{index}") for index in args.devices])
