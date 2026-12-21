"""Run the frozen 128-prompt IFEval diagnostic using the verified Google scorer."""

import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
import random
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path

CONFIG = Path("configs/ifeval_diag.json")
RESULTS = Path("results/ifeval_diag")
REPORTS = Path("reports/delta_geometry")
DIRECT_CONFIG = Path("configs/ifeval_direct_diag.json")
DIRECT_RESULTS = Path("results/ifeval_direct_diag")
OLMO_7B_PARAMETERS = 7_298_011_136


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"{path}: expected SHA256 {expected}, got {actual}")


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def dataset_split(cfg):
    path = Path(cfg["path"])
    verify(path, cfg["sha256"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys) or len(keys) != cfg["rows"]:
        raise ValueError("unexpected IFEval key set")
    sequence = sorted(
        rows, key=lambda row: hashlib.sha256(f"{cfg['split_key']}:{row['key']}".encode()).digest()
    )
    first = sequence[: cfg["diagnostic_size"]]
    holdout = sequence[cfg["diagnostic_size"] :]
    return first, {
        "dataset_sha256": cfg["sha256"],
        "diagnostic": [row["key"] for row in first],
        "holdout": [row["key"] for row in holdout],
        "hash_domain": cfg["split_key"],
    }


def prepare_scorer(cfg, dataset):
    """Load exactly the previously verified upstream code and offline resources."""
    home = Path(dataset["path"]).parent.resolve()
    verify(home / "source.json", cfg["source_manifest_sha256"])
    manifest = json.loads((home / "source.json").read_text())
    if manifest["scorer"]["repo"] != cfg["repo"] or manifest["scorer"]["revision"] != cfg["revision"]:
        raise ValueError("unexpected upstream evaluator revision")
    directory = home / "reference"
    for filename, record in manifest["scorer"]["files"].items():
        verify(directory / "instruction_following_eval" / filename, record["sha256"])
    data = home / "nltk_data"
    verify(data / "tokenizers/punkt_tab.zip", cfg["nltk_zip_sha256"])
    os.environ["NLTK_DATA"] = str(data)
    sys.path[:0] = [str(directory), str(home / "runtime")]
    for package, expected in manifest["dependencies"].items():
        if version(package) != expected:
            raise ValueError(f"unexpected scorer dependency version for {package}")

    from instruction_following_eval import evaluation_lib
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    return evaluation_lib


def checkpoint(name, expected):
    path = Path("data/models") / name
    file = path / "source.json"
    manifest = json.loads(file.read_text())
    manifest_sha = sha(file)
    if manifest["revision"] != expected["revision"] or (
        "manifest_sha256" in expected and expected["manifest_sha256"] != manifest_sha
    ):
        raise ValueError(f"unexpected checkpoint provenance for {name}")
    entries = manifest["entries"]
    shards = sorted(
        (item for item in entries if item["path"].endswith(".safetensors")), key=lambda item: item["path"]
    )
    required = expected.get("expected_shard_sha256")
    digests = [item["lfs"]["oid"] for item in shards]
    if len(shards) != 3 or (required and digests != required):
        raise ValueError(f"unexpected shard digests for {name}")
    for item in entries:
        if (path / item["path"]).stat().st_size != item["size"]:
            raise ValueError(f"incomplete checkpoint file {item['path']}")
    return path, {"revision": expected["revision"], "manifest_sha256": manifest_sha, "shard_sha256": digests}


def merged_checkpoint(path, tokenizer_sha):
    manifest_path = path / "fusion.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["total_parameters"] != OLMO_7B_PARAMETERS:
        raise ValueError("the IFEval fusion control must be the same size as one teacher")
    verify(path / "tokenizer.json", tokenizer_sha)
    files = manifest["shards"] | manifest["extra_files"]
    if not manifest["shards"]:
        raise ValueError("missing fused weights")
    for filename, digest in files.items():
        if Path(filename).name != filename:
            raise ValueError("fusion manifest paths must stay in the checkpoint directory")
        verify(path / filename, digest)
    return path, {
        "method": manifest["method"],
        "manifest_sha256": sha(manifest_path),
        "teachers": {k: v["revision"] for k, v in manifest["sources"].items()},
    }


def prompts(rows, cfg, generation):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    path = Path(cfg["path"])
    verify(path / "tokenizer.json", cfg["sha256"])
    verify(path / "chat_template.jinja", cfg["chat_template_sha256"])
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    chat = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    examples = []
    for row in rows:
        rendered = chat.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        if not rendered.endswith(cfg["prefill_suffix"]):
            raise ValueError("the tokenizer rendered an unexpected generation prefix")
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        if cfg.get("omit_prefilled_think"):
            marker = tokenizer.token_to_id(cfg["prefill_suffix"])
            if ids[-1] != marker:
                raise ValueError("the prefilled thinking marker was not a single final token")
            ids = ids[:-1]
        if len(ids) + generation["max_new_tokens"] > generation["context"]:
            raise ValueError(f"IFEval prompt {row['key']} exceeds total context")
        examples.append((row, ids, generation["max_new_tokens"]))
    return tokenizer, examples


def final_response(text, close_marker, direct=False, open_marker="<think>"):
    # The official chat template has already opened a thinking block.
    if close_marker not in text:
        if direct and not text.lstrip().startswith(open_marker):
            return text, False
        return "", False
    return text.rsplit(close_marker, maxsplit=1)[1].lstrip("\r\n"), True


def score(row, text, scorer, seed):
    sample = scorer.InputExample(row["key"], row["instruction_id_list"], row["prompt"], row["kwargs"])
    result = {}
    for name, callback in (
        ("strict", scorer.test_instruction_following_strict),
        ("loose", scorer.test_instruction_following_loose),
    ):
        random.seed(seed + row["key"])
        item = callback(sample, {sample.prompt: text})
        result[name] = item.follow_all_instructions
        result[f"{name}_instructions"] = item.follow_instruction_list
    return result


def run(name, device, rows, split, cfg, config_path, result_root, artifact=None, cohort="diagnostic"):
    import torch
    from transformers import AutoModelForCausalLM

    from drydistill.olmo_decode import Decoder

    output = result_root / name
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if artifact is None:
            source, identity = checkpoint(name, cfg["teachers"][name])
        else:
            source, identity = merged_checkpoint(artifact, cfg["tokenizer"]["sha256"])
        fingerprint = {
            "protocol_sha256": sha(config_path),
            "runner_sha256": sha(__file__),
            "decoder_sha256": sha("src/drydistill/olmo_decode.py"),
            cohort: split[cohort],
            "model": identity,
        }
        done = output / "done.json"
        records = output / "rows.jsonl"
        if done.exists():
            previous = json.loads(done.read_text())
            keys = set(fingerprint) - {"runner_sha256"}
            if any(previous["fingerprint"][k] != fingerprint[k] for k in keys) or previous["sha256"] != sha(
                records
            ):
                raise ValueError(f"existing output fingerprint mismatch at {output}")
            print(name, "already complete", flush=True)
            return
        scorer = prepare_scorer(cfg["scorer"], cfg["dataset"])
        settings = cfg["generation"]
        seed = settings["seed"]
        torch.set_num_threads(4)
        torch.manual_seed(seed)
        torch.cuda.set_device(device)
        started = time.perf_counter()
        tokenizer, examples = prompts(rows, cfg["tokenizer"], settings)
        model, details = AutoModelForCausalLM.from_pretrained(
            source,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": device},
            output_loading_info=True,
        )
        if any(details.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"non-strict model load: {details}")
        model.eval()
        parameters = sum(p.numel() for p in model.parameters())
        if parameters != OLMO_7B_PARAMETERS:
            raise ValueError(f"unexpected parameter total for {name}: {parameters}")
        decoded = 0
        preflight = None
        staging = output / "rows.pending"
        with torch.inference_mode(), staging.open("w", encoding="utf-8", buffering=1) as log:
            decoder = Decoder(model, batch=settings["batch_size"], context=settings["context"])
            preflight = decoder.verify(examples[0][1][:40])
            print(name, "preflight", preflight, flush=True)
            for row, text, tokens, finish in decoder.generate(
                examples, settings["stop_ids"], tokenizer, lambda *_: False
            ):
                final, closed = final_response(
                    text,
                    cfg["tokenizer"]["answer_marker"],
                    cfg["tokenizer"].get("omit_prefilled_think", False),
                    cfg["tokenizer"]["prefill_suffix"],
                )
                item = {
                    "key": row["key"],
                    "instruction_ids": row["instruction_id_list"],
                    "generated_tokens": tokens,
                    "finish": finish,
                    "closed_think": closed,
                    "response": final,
                    "raw_continuation": text,
                    **score(row, final, scorer, seed),
                    **{f"raw_{k}": v for k, v in score(row, text, scorer, seed).items()},
                }
                log.write(json.dumps(item, ensure_ascii=False) + "\n")
                decoded += 1
                if decoded % 16 == 0:
                    print(name, decoded, "/", len(rows), flush=True)
        if decoded != len(rows):
            raise RuntimeError(f"short IFEval diagnostic for {name}: {decoded}")
        staging.replace(records)
        write_json(
            done,
            {
                "fingerprint": fingerprint,
                "parameters": parameters,
                "count": decoded,
                "sha256": sha(records),
                "preflight": preflight,
                "seconds": time.perf_counter() - started,
                "torch": torch.__version__,
                "device": device,
            },
        )
        print(name, "sealed", decoded, "/", len(rows), flush=True)
        del decoder, model
        gc.collect()
        torch.cuda.empty_cache()


def write_table(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    pending = file.with_suffix(".pending")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    pending.replace(file)


def report(split, known, config_path, result_root, stem, cohort="diagnostic"):
    summary, per_item = [], []
    discovered = sorted(path.name for path in result_root.iterdir() if path.is_dir())
    for name in dict.fromkeys([*known, *discovered]):
        output = result_root / name
        if not (output / "done.json").exists():
            continue
        done = json.loads((output / "done.json").read_text())
        verify(output / "rows.jsonl", done["sha256"])
        rows = [json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines()]
        identity = done["fingerprint"]
        keys = {x["key"] for x in rows}
        if (
            len(rows) != len(keys)
            or keys != set(split[cohort])
            or done["count"] != len(rows)
            or identity["protocol_sha256"] != sha(config_path)
        ):
            raise ValueError(f"inconsistent diagnostic records for {name}")
        items = len(rows)
        total_instructions = sum(len(r["instruction_ids"]) for r in rows)
        result = {
            "model": name,
            "prompts": items,
            "instructions": total_instructions,
            "terminated_at_limit": sum(r["finish"] == "length" for r in rows),
            "closed_think": sum(r["closed_think"] for r in rows),
            "has_final_text": sum(bool(r["response"].strip()) for r in rows),
            "generated_tokens": sum(r["generated_tokens"] for r in rows),
            "checkpoint_manifest_sha256": identity["model"]["manifest_sha256"],
        }
        for mode in ("strict", "loose", "raw_strict", "raw_loose"):
            result[f"{mode}_prompts_correct"] = sum(r[mode] for r in rows)
            result[f"{mode}_instructions_correct"] = sum(sum(r[f"{mode}_instructions"]) for r in rows)
        summary.append(result)
        for row in sorted(rows, key=lambda item: item["key"]):
            per_item.append(
                {
                    "model": name,
                    **{
                        k: row[k]
                        for k in (
                            "key",
                            "generated_tokens",
                            "finish",
                            "closed_think",
                            "strict",
                            "loose",
                            "raw_strict",
                            "raw_loose",
                        )
                    },
                }
            )
        print(
            name,
            result["strict_prompts_correct"],
            result["loose_prompts_correct"],
            "/",
            items,
            "truncated",
            result["terminated_at_limit"],
            flush=True,
        )
    if not summary:
        raise ValueError("no completed diagnostics yet")
    write_table(REPORTS / f"{stem}.csv", summary)
    write_table(REPORTS / f"{stem}_per_item.csv", per_item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--split", action="store_true", help="write the frozen diagnostic and holdout IDs")
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--direct", action="store_true", help="use the same prompts without the prefilled thinking token"
    )
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--checkpoint", type=Path, help="use one independently verified fused checkpoint")
    args = parser.parse_args()
    config_path, result_root = (DIRECT_CONFIG, DIRECT_RESULTS) if args.direct else (CONFIG, RESULTS)
    cfg = json.loads(config_path.read_text())
    rows, split = dataset_split(cfg["dataset"])
    split_path = REPORTS / "ifeval_diag_split.json"
    if args.split:
        REPORTS.mkdir(parents=True, exist_ok=True)
        write_json(split_path, split)
    if (args.models or args.report) and (
        not split_path.exists() or json.loads(split_path.read_text()) != split
    ):
        raise ValueError("run --split to freeze the diagnostic split first")
    if args.checkpoint:
        if (
            len(args.models) != 1
            or args.models[0] in cfg["teachers"]
            or not re.fullmatch(r"[A-Za-z0-9_-]+", args.models[0])
        ):
            parser.error("--checkpoint requires one new model alias")
        run(args.models[0], args.device, rows, split, cfg, config_path, result_root, args.checkpoint)
    else:
        for name in args.models:
            if name not in cfg["teachers"]:
                raise ValueError(f"unknown model {name}")
            run(name, args.device, rows, split, cfg, config_path, result_root)
    if args.report:
        result_root.mkdir(parents=True, exist_ok=True)
        with (result_root / ".report.lock").open("a") as report_lock:
            fcntl.flock(report_lock, fcntl.LOCK_EX)
            report(split, cfg["teachers"], config_path, result_root, result_root.name)


if __name__ == "__main__":
    main()
