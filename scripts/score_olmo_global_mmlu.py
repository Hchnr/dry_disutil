"""Score a fixed, common Global-MMLU test sample across four native OLMo BPE checkpoints."""

import argparse
import csv
import gc
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.bpe_visibility import VisibleBPE
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, choice_tree, score_task
from drydistill.olmo_rope import olmo_layer_rope

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path("/tmp/dry_disutil_20261218")
DATASET = "CohereLabs/Global-MMLU"
REVISION = "0e619dbeb34206cd48705a1a0ea7fb21cae09993"
LANGUAGES = ("en", "zh", "ja", "hi", "ar", "ru")
ARMS = {
    "teacher": (PROJECT / "data/models/olmo-base", "hf", 7_298_011_136, "cuda:0"),
    "anchor": (ROOT / "query_layered_frontier/tail_transport5098", "hf", 6_925_971_456, "cuda:0"),
    "broad": (ROOT / "olmo3_bpe_visibility/broad", "visible", 6_791_753_728, "cuda:1"),
    "ascii_rebalanced": (ROOT / "olmo3_bpe_visibility/ascii_rebalanced", "visible", 6_791_753_728, "cuda:1"),
}
LETTERS = "ABCD"
CHOICES = tuple(f" {letter}" for letter in LETTERS)
SAMPLE_SIZE = 384
HASH_PREFIX = "drydistill/global-mmlu/common-test/v1/"
MAX_CONTEXT = 4096
SEED = 20261219
REPLICATES = 10_000


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(alias):
    path, backend, params, device = ARMS[alias]
    names = ["config.json", "generation_config.json"]
    if alias == "teacher":
        source = json_file(path / "source.json")
        if source["repo"] != "allenai/Olmo-3-1025-7B" or source["revision"] != "a81bae42db3975be1671e27b9c9a56da1a9f980f":
            raise ValueError("The dense official OLMo source changed")
        names += ["source.json", "model.safetensors.index.json"]
        weights = {r["path"]: r["lfs"]["oid"] for r in source["entries"] if r["path"].endswith(".safetensors")}
    else:
        rec = json_file(path / "mapping.json")
        if rec["parameters"] != params:
            raise ValueError(f"The physical checkpoint receipt has an unexpected count: {alias}")
        names.append("mapping.json")
        weights = {"model.safetensors": rec["model_sha256"]}
    if backend == "visible":
        names += ["merge_graph.json", "visibility.json"]
        if rec["tokenizer_sha256"] != sha256(path / "merge_graph.json") or rec["visibility_sha256"] != sha256(path / "visibility.json"):
            raise ValueError(f"The frozen visible tokenizer changed: {alias}")
    else:
        names.append("tokenizer.json")
    files = {name: sha256(path / name) for name in names}
    if set(weights) != {p.name for p in path.glob("*.safetensors")}:
        raise ValueError(f"Unexpected weight files for {alias}")
    return {"path": str(path), "backend": backend, "parameters": params, "device": device,
            "files": files, "weights": weights}


def cohorts(raw):
    options = [f"option_{letter.lower()}" for letter in LETTERS]
    tables, files = {}, {}
    for language in LANGUAGES:
        name = f"{language}/test-00000-of-00001.parquet"
        path = raw / name
        table = pq.read_table(path, columns=["sample_id", "answer", "question", *options]).to_pylist()
        canonical = {row["sample_id"]: row for row in table}
        if len(canonical) != len(table) or any(not isinstance(item, str) or not item for item in canonical):
            raise ValueError(f"Non-unique or missing official Global-MMLU IDs for {language}")
        tables[language] = canonical
        files[language] = {"path_in_repo": name, "sha256": sha256(path), "rows": len(table)}
    common = set.intersection(*(set(table) for table in tables.values()))
    eligible = [item for item in common if len({table[item]["answer"] for table in tables.values()}) == 1
                and tables["en"][item]["answer"] in tuple(LETTERS)]
    chosen = sorted(eligible, key=lambda item: (hashlib.sha256((HASH_PREFIX + item).encode()).hexdigest(), item))[:SAMPLE_SIZE]
    cases = []
    for language, table in tables.items():
        for item in chosen:
            row = table[item]
            lines = [row["question"], *[f"{letter}. {row[k]}" for letter, k in zip(LETTERS, options, strict=True)], "Answer:"]
            if any(not isinstance(row[key], str) for key in ("question", *options)):
                raise ValueError(f"Missing text in selected official ID {language}/{item}")
            cases.append({"id": f"{language}/{item}", "sample_id": item, "language": language,
                          "prompt": "\n".join(lines), "choices": CHOICES, "label": LETTERS.index(row["answer"])})
    return cases, {"files": files, "intersection": len(common), "common_label": len(eligible),
                   "excluded_label_conflicts": len(common) - len(eligible), "requested": SAMPLE_SIZE,
                   "selected": len(chosen), "shortfall": SAMPLE_SIZE - len(chosen)}


def prepare(cases, model):
    root = Path(model["path"])
    if model["backend"] == "visible":
        tokenizer = VisibleBPE.from_pretrained(root)
        vocabulary = tokenizer.vocab_size
    else:
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        vocabulary = tokenizer.get_vocab_size()
    configuration = json_file(root / "config.json")
    if vocabulary != configuration["vocab_size"] or configuration["sliding_window"] < MAX_CONTEXT:
        raise ValueError(f"Tokenizer vocabulary or native context differs: {root}")
    prompt_ids = tokenizer.encode_batch([r["prompt"] for r in cases], add_special_tokens=False)
    joined = iter(tokenizer.encode_batch([r["prompt"] + c for r in cases for c in CHOICES], add_special_tokens=False))
    audit, trees, digest = {}, [], hashlib.sha256()
    for row, prompt in zip(cases, prompt_ids, strict=True):
        item, text, prefix = row["id"], row["prompt"], prompt.ids
        if not prefix or tokenizer.decode(prefix, skip_special_tokens=False) != text:
            raise ValueError(f"The exact shared prompt does not roundtrip: {root}/{item}")
        alternatives = []
        for choice in CHOICES:
            full = next(joined).ids
            if full[:len(prefix)] != prefix or len(full) <= len(prefix) or len(full) > MAX_CONTEXT:
                raise ValueError(f"A continuation lacks the exact token prefix or context bound: {root}/{item}/{choice}")
            if tokenizer.decode(full, skip_special_tokens=False) != text + choice:
                raise ValueError(f"The exact common continuation does not roundtrip: {root}/{item}/{choice}")
            alternatives.append(full[len(prefix):])
        packed = choice_tree(row, prefix, alternatives)
        if len(packed.ids) > MAX_CONTEXT:
            raise ValueError(f"Packed choice tree exceeds the frozen context: {root}/{item}")
        trees.append(packed)
        audit[item] = {"prompt_tokens": len(prefix), "choice_tokens": [len(ids) for ids in alternatives]}
        digest.update(json.dumps([item, prefix, alternatives], separators=(",", ":")).encode())
    return trees, audit, digest.hexdigest()


def freeze(args):
    if (args.report / "protocol.json").exists():
        raise ValueError("The existing preregistration is immutable")
    cases, data = cohorts(args.raw)
    if not cases:
        raise ValueError(f"Fixed official common sample has no eligible IDs: {data}")
    args.report.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    models = {name: checkpoint(name) for name in ARMS}
    graph = models["teacher"]["files"]["tokenizer.json"]
    if any(model["files"]["tokenizer.json" if model["backend"] == "hf" else "merge_graph.json"] != graph
           for model in models.values()):
        raise ValueError("Expected the same official underlying BPE graph in all four checkpoints")
    for name, model in models.items():
        _, audit, digest = prepare(cases, model)
        model["tokenized_inputs_sha256"] = digest
        model["preflight"] = {
            language: {
                "questions": len(rows), "exact_prefix_choices": sum(len(row["choice_tokens"]) for row in rows),
                "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
                "max_prompt_tokens": max(row["prompt_tokens"] for row in rows),
                "choice_token_lengths": sorted({n for row in rows for n in row["choice_tokens"]}),
            }
            for language in LANGUAGES
            for rows in [[row for item, row in audit.items() if item.split("/", 1)[0] == language]]
        }
        print("Verified exact prefix and UTF-8 roundtrip", name, len(audit), digest, flush=True)
    input_path = args.output / "inputs.jsonl"
    save(input_path, cases, lines=True)
    ids_path = args.report / "sample_ids.json"
    save(ids_path, [{"sample_id": row["sample_id"], "label": LETTERS[row["label"]]} for row in cases if row["language"] == "en"])
    code = (f"scripts/{Path(__file__).name}", "scripts/compression_nll.py", "src/drydistill/eval_score.py",
            "src/drydistill/bpe_visibility.py", "src/drydistill/width_search.py", "src/drydistill/olmo_rope.py")
    spec = {
        "dataset": {"repository": DATASET, "revision": REVISION, "split": "test", "languages": LANGUAGES, **data},
        "selection": {"sha256_prefix": HASH_PREFIX, "rule": "common sample ID and equal valid label; ascending SHA-256, then ID",
                      "sample_ids_sha256": sha256(ids_path), "raw_inputs_sha256": sha256(input_path)},
        "evaluation": {"prompt": "{question}\nA. {option_a}\nB. {option_b}\nC. {option_c}\nD. {option_d}\nAnswer:",
                       "choices": CHOICES, "few_shot": 0, "calibration_tokens": 0,
                       "score": "sum of conditional token log probabilities, argmax, ties A through D",
                       "macropair": "sample the same question ID simultaneously in all six languages and both checkpoints",
                       "seed": SEED, "replicates": REPLICATES, "model_dtype": "BF16", "attention": "SDPA with native OLMo layer RoPE",
                       "context": MAX_CONTEXT, "tokens_per_batch": 4096, "logit_chunk": 512, "special_tokens": False},
        "models": models, "code_sha256": {name: sha256(PROJECT / name) for name in code},
    }
    save(args.report / "protocol.json", spec)


def check(args):
    frozen = json_file(args.report / "protocol.json")
    for name, expected in frozen["code_sha256"].items():
        if sha256(PROJECT / name) != expected:
            raise ValueError(f"Changed preregistered scorer {name}")
    raw = args.output / "inputs.jsonl"
    if sha256(raw) != frozen["selection"]["raw_inputs_sha256"]:
        raise ValueError("Frozen prompts changed")
    return frozen, list(read_jsonl(raw))


@torch.inference_mode()
def score(args):
    spec, cases = check(args)
    selected = spec["models"][args.arm]
    root = Path(selected["path"])
    for name, expected in (selected["files"] | selected["weights"]).items():
        if sha256(root / name) != expected:
            raise ValueError(f"Frozen checkpoint artifact changed: {root}/{name}")
    trees, audit, digest = prepare(cases, selected)
    if digest != selected["tokenized_inputs_sha256"]:
        raise ValueError("The scoring prompts and continuations differ from preflight")
    network = load_checkpoint(root, selected["device"])
    if sum(p.numel() for p in network.parameters()) != selected["parameters"] or any(p.dtype != torch.bfloat16 for p in network.parameters()):
        raise ValueError("Wrong BF16 physical parameter count or precision")
    results = []
    metadata = {r["id"]: r for r in cases}
    with olmo_layer_rope(network, enabled=True):
        for language in LANGUAGES:
            group = [row for row in trees if row.item.split("/", 1)[0] == language]
            scored = score_task(network, list(batches(group, 4096)), 512, False)
            if {r["id"] for r in scored} != {row.item for row in group}:
                raise ValueError(f"Incomplete common language sample: {language}")
            for row in scored:
                key = row["id"]
                if row["label"] != metadata[key]["label"] or row["pred"] != row["raw_pred"]:
                    raise ValueError("Unexpected label or one-character length-normalized prediction")
                results.append({**row, **audit[key], "language": language, "sample_id": metadata[key]["sample_id"]})
            print(args.arm, selected["device"], language, len(scored), flush=True)
    out = args.output / f"{args.arm}.jsonl"
    save(out, results, lines=True)
    save(out.with_suffix(".json"), {"protocol_sha256": sha256(args.report / "protocol.json"), "rows_sha256": sha256(out),
                                  "rows": len(results), "parameters": selected["parameters"],
                                  "device_name": torch.cuda.get_device_name(selected["device"])})
    del network
    gc.collect()
    torch.cuda.empty_cache()


def summarize(args):
    spec, cases = check(args)
    protocol = sha256(args.report / "protocol.json")
    witness, by_arm = {}, {}
    for name in ARMS:
        path = args.output / f"{name}.jsonl"
        receipt = json_file(path.with_suffix(".json"))
        records = {row["id"]: row for row in read_jsonl(path)}
        if receipt["protocol_sha256"] != protocol or receipt["rows_sha256"] != sha256(path) or len(records) != len(cases):
            raise ValueError(f"Invalid paired scorer receipt {name}")
        for case in cases:
            row = records[case["id"]]
            if row["label"] != case["label"] or row["language"] != case["language"] or row["sample_id"] != case["sample_id"]:
                raise ValueError(f"Paired language or gold label changed for {case['id']}")
        witness[name], by_arm[name] = receipt, records
    n = spec["dataset"]["selected"]
    matrix = {name: np.array([records[r["id"]]["correct"] for r in cases], dtype=np.int16).reshape(len(LANGUAGES), n)
              for name, records in by_arm.items()}
    draws = np.random.default_rng(SEED).integers(n, size=(REPLICATES, n))
    rows = []
    for reference, candidate in combinations(ARMS, 2):
        differences = matrix[candidate] - matrix[reference]
        units = [(lat, differences[i]) for i, lat in enumerate(LANGUAGES)] + [("macro", differences.mean(0))]
        for language, vector in units:
            sample = vector[draws].mean(1)
            idx = tuple(range(len(LANGUAGES))) if language == "macro" else (LANGUAGES.index(language),)
            details = differences[list(idx)]
            rows.append({"language": language, "reference": reference, "candidate": candidate,
                         "reference_accuracy_pct": float(matrix[reference][list(idx)].mean() * 100),
                         "candidate_accuracy_pct": float(matrix[candidate][list(idx)].mean() * 100),
                         "accuracy_delta_pp": float(vector.mean() * 100),
                         "paired_95ci_pp": [float(x * 100) for x in np.quantile(sample, [0.025, 0.975])],
                         "fixes": int((details == 1).sum()), "regressions": int((details == -1).sum())})
    scores = args.report / "per_item.csv"
    with scores.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["language", "sample_id", "label", "model", "prediction", "correct", "prompt_tokens",
                         *[f"{label}_{field}" for field in ("tokens", "log_probability") for label in LETTERS]])
        for case in cases:
            for name, records in by_arm.items():
                row = records[case["id"]]
                writer.writerow([row["language"], row["sample_id"], LETTERS[row["label"]], name, LETTERS[row["pred"]],
                                 row["correct"], row["prompt_tokens"], *row["choice_tokens"], *row["log_likelihoods"]])
    save(args.report / "results.json", {"protocol_sha256": protocol, "per_item_sha256": sha256(scores),
                                       "witness": witness, "paired_accuracy": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score", "summarize"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--raw", type=Path, default=ROOT / "olmo3_global_mmlu/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "olmo3_global_mmlu/run")
    parser.add_argument("--report", type=Path, default=PROJECT / "reports/query_compact/olmo3_global_mmlu")
    args = parser.parse_args()
    if args.action == "score" and not args.arm:
        parser.error("--arm is required for score")
    {"freeze": freeze, "score": score, "summarize": summarize}[args.action](args)
