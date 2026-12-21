"""Audit which six-language OPUS tokens hit Qwen's fixed approximate vocabulary."""

import argparse
import gc
from pathlib import Path

import torch
from report_query_frontier import relative, save as csv_save
from score_qwen15b_ffn_kl_fold import verified
from score_qwen15b_vocab_subspace import CONTROL, PRIMARY, REPORT, WORK, model_for, read
from tokenizers import Tokenizer

from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save, task_inputs
from drydistill.eval_score import score_task

DATA = Path("data/opus100_context_rebalanced_fresh/manifest.json")
SETTINGS = {"context_length": 2048, "tokens_per_batch": 8192, "logits_chunk": 1024}


def run(args):
    out = args.report / "opus_exposure"
    out.mkdir(exist_ok=True)
    construction_path = args.report / "construction.json"
    construction = read(construction_path)
    for arm, files in construction["weights"].items():
        verified({"path": str(args.work / arm), "hashes": {n: v for n, v in files.items() if n != "model.safetensors"}})
    data = read(DATA)["cohorts"]
    mapping = read(args.work / PRIMARY / "mapping.json")
    tokenizer = Tokenizer.from_file(str(args.work / PRIMARY / "tokenizer.json"))
    rows = mapping["tail_to_prototype"]
    lock = {"data_manifest": str(DATA), "manifest_sha256": sha256(DATA),
            "construction_sha256": sha256(construction_path),
            "subspace_tokenizer_sha256": sha256(args.work / PRIMARY / "tokenizer.json"),
            "cohorts": data, "settings": SETTINGS, "sole_comparator": CONTROL,
            "rule": "count original token hits and separately compare native BF16 PPL with identical FFN weights; "
            "diagnostic only; no effect on the frozen candidate or original developer and general gates",
            "code_sha256": sha256(Path(__file__))}
    path = out / "protocol.json"
    if path.exists() and read(path) != lock:
        raise ValueError("Changed multilingual exposure experiment")
    if not path.exists():
        save(path, lock)
    exposure = []
    for cohort, spec in data.items():
        path = Path(spec["path"])
        if sha256(path) != spec["sha256"]:
            raise ValueError("Changed one frozen language corpus")
        documents = list(read_jsonl(path))
        if len(documents) != spec["documents"]:
            raise ValueError("Changed document coverage")
        ids = tokenizer.encode_batch([r["text"] for r in documents], add_special_tokens=False)
        tokens = [item for text in ids for item in text.ids]
        hits = sum(rows[item] >= mapping["physical_size"] for item in tokens)
        exposure.append({"language": cohort, "documents": len(documents), "tokens": len(tokens),
                         "subspace_token_ids": len({item for item in tokens if rows[item] >= mapping["physical_size"]}),
                         "subspace_positions": hits, "subspace_position_percent": 100 * hits / len(tokens)})
    csv_save(out / "exposure.csv", exposure)
    if not args.score:
        return
    # The original packing helper recognizes files named wiki_* as LM data.
    packed_root = args.work / "opus_lm_data"
    packed_root.mkdir(exist_ok=True)
    caches = {}
    for arm in (CONTROL, PRIMARY):
        net = model_for(args, arm)
        caches[arm] = {}
        for cohort, spec in data.items():
            task = f"wiki_opus_{cohort}"
            link = packed_root / f"{task}.jsonl"
            path = Path(spec["path"])
            if not link.exists():
                link.symlink_to(path.resolve())
            if link.resolve() != path.resolve():
                raise ValueError("Changed fixed multilingual source")
            windows = task_inputs(packed_root, task, tokenizer, SETTINGS, SETTINGS, None)
            scores = score_task(net, windows, SETTINGS["logits_chunk"], True)
            if len(scores) != spec["documents"]:
                raise ValueError("Incomplete measured multilingual rows")
            caches[arm][cohort] = scores
            print(arm, cohort, len(scores), flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    comparison, per_doc = [], []
    for item in exposure:
        cohort = item["language"]
        a, b = caches[PRIMARY][cohort], caches[CONTROL][cohort]
        if [(r["id"], r["tokens"]) for r in a] != [(r["id"], r["tokens"]) for r in b]:
            raise ValueError("Multilingual documents must remain token-exact paired")
        ppl, delta, low, high = relative(a, b)
        comparison.append({**item, "candidate_ppl": ppl, "relative_percent": delta, "lower": low, "upper": high})
        per_doc.extend({"task": cohort, "id": x["id"], "tokens": x["tokens"], "candidate_nll": x["nll"],
                        "control_nll": y["nll"]} for x, y in zip(a, b, strict=True))
    csv_save(out / "paired.csv", comparison)
    csv_save(out / "per_document.csv", per_doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0",))
    run(parser.parse_args())
