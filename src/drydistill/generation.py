"""Math and code evaluation for OLMo teachers and all merged students."""

import argparse
import concurrent.futures as cf
import gc
import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import time

from .code_test import check

NUM = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)")
MARK = re.compile(r"(?:^|\n)\s*(?:\*\*)?(?:answer|final answer|####)\s*:?\s*\**[ \t]*\$?\s*([-+.,\d]+)", re.I)
CODE_END = re.compile(r"\n(?:class |def |#|if __name__|print\(|@|\x60\x60\x60)")
DIAG = ("gsm_diag", "mbpp_diag")
FORMAL = ("gsm8k", "humaneval")


def number(text):
    """Use an explicit final answer preferentially, then the last number."""
    marked = MARK.findall(text)
    raw = marked[-1] if marked else text
    nums = NUM.findall(raw)
    if not nums:
        return None
    try:
        return str(Decimal(nums[-1].replace(",", "")))
    except InvalidOperation:
        return None


def load_rows(name):
    return [
        dict(json.loads(line), task=name)
        for line in Path(f"data/diagnostics/{name}.jsonl").read_text().splitlines()
    ]


def prompt(row, cfg):
    if row["task"] in ("gsm_diag", "gsm8k"):
        return cfg["math"]["prefix"] + row["question"] + cfg["math"]["suffix"], cfg["math"]["max_new"]
    if row["task"] == "humaneval":
        return row["question"], cfg["human"]["max_new"]
    # Show one public assertion from the MBPP validation task to specify its signature.
    return "# " + row["question"] + "\n# Example: " + row["tests"][0] + "\n", cfg["mbpp"]["max_new"]


def early_stop(row, text):
    if row["task"] in ("gsm_diag", "gsm8k"):
        return MARK.search(text) is not None and MARK.search(text).end() < len(text) - 1
    if row["task"] == "humaneval":
        return CODE_END.search(text) is not None
    return re.search(r"\n(?:assert |# Example|if __name__|print\(|\x60\x60\x60)", text) is not None


def score(row, text):
    if row["task"] in ("gsm_diag", "gsm8k"):
        marked = MARK.search(text)
        pred = number(text[: marked.end()] if marked else text)
        return {
            "correct": int(pred is not None and Decimal(pred) == Decimal(row["answer"].replace(",", ""))),
            "answer": pred,
            "has_marker": marked is not None,
        }
    if row["task"] == "humaneval":
        source = row["question"] + CODE_END.split(text, maxsplit=1)[0]
    else:
        source = re.split(r"\n(?:assert |# Example|if __name__|print\(|\x60\x60\x60)", text, maxsplit=1)[0]
    verdict = check(source, row["tests"])
    return {"correct": int(verdict == "pass"), "verdict": verdict}


def source_path(name):
    if name.startswith("olmo-"):
        return Path("data/models") / name
    return Path("artifacts/f") / name


def run(name, mode, device, batch, limit=None, output="results/generation"):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    from .olmo_decode import Decoder

    cfg = json.loads(Path("configs/generation.json").read_text())
    torch.set_num_threads(6)
    torch.manual_seed(cfg["seed"])
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    tok = Tokenizer.from_file(cfg["tokenizer"])
    root = Path(output) / name
    root.mkdir(exist_ok=True, parents=True)
    path = source_path(name)
    manifest = path / ("source.json" if name.startswith("olmo-") else "fusion.json")
    assert manifest.is_file()
    start = time.monotonic()
    files = json.loads(Path("data/diagnostics/manifest.json").read_text())
    for task in DIAG if mode == "diag" else FORMAL:
        filename = f"{task}.jsonl"
        if hashlib.sha256((Path("data/diagnostics") / filename).read_bytes()).hexdigest() != files[filename]:
            raise ValueError(f"Modified evaluation inputs: {filename}")
    settings = dict(
        config=cfg,
        model_hash=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        input_hash=hashlib.sha256(Path("data/diagnostics/manifest.json").read_bytes()).hexdigest(),
        tokenizer_hash=hashlib.sha256(Path(cfg["tokenizer"]).read_bytes()).hexdigest(),
        scorer_hashes={
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("olmo_decode.py", "generation.py", "code_test.py", "_isolated_python.py")
        },
        batch=batch,
        mode=mode,
        name=name,
        limit=limit,
    )
    setting_file = root / (mode + ".config.json")
    if setting_file.exists() and settings != json.loads(setting_file.read_text()):
        raise ValueError("Mixed evaluation protocol")
    setting_file.write_text(json.dumps(settings, indent=2))
    log = root / (mode + ".jsonl")
    old = set()
    if log.exists():
        for line in log.read_text().splitlines():
            data = json.loads(line)
            assert data["id"] not in old
            old.add(data["id"])
    items = []
    for task in DIAG if mode == "diag" else FORMAL:
        temp = []
        for row in load_rows(task)[:limit]:
            if row["id"] in old:
                continue
            text, new = prompt(row, cfg)
            ids = tok.encode(text, add_special_tokens=False).ids
            temp.append((row, ids, new))
        items.extend(sorted(temp, key=lambda x: len(x[1])))
    stats = dict(resumed=len(old), pending=len(items), device=device)
    if not items:
        done = root / (mode + ".done.json")
        if done.is_file():
            previous = json.loads(done.read_text())
            if previous["sha256"] != hashlib.sha256(log.read_bytes()).hexdigest():
                raise ValueError("Completed generation records have changed")
            return previous
        raise ValueError("No pending questions and no valid completion marker")
    if items:
        print("loading", name, mode, len(items), flush=True)
        model, state = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
            trust_remote_code=False,
        )
        if any(state.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Non-strict model load: {name}")
        model = model.eval().to(device)
        torch.cuda.empty_cache()
        with torch.inference_mode():
            dec = Decoder(model, batch=batch, context=cfg["cache_length"])
            stats["verification"] = dec.verify(items[0][1][:40])
            stats["parameters"] = sum(p.numel() for p in model.parameters())
            stats["load_seconds"] = time.monotonic() - start
            print("ready", name, stats, flush=True)
            pending = []
            t = time.monotonic()
            count = 0
            n = 0
            with log.open("a", buffering=1) as out, cf.ThreadPoolExecutor(4) as judges:

                def flush():
                    while pending and pending[0][1].done():
                        record, future = pending.pop(0)
                        out.write(json.dumps(record | future.result(), ensure_ascii=False) + "\n")

                for row, text, toks, reason in dec.generate(items, cfg["stops"], tok, early_stop):
                    count += 1
                    n += toks
                    rec = dict(id=row["id"], task=row["task"], text=text, tokens=toks, finish=reason)
                    pending.append((rec, judges.submit(score, row, text)))
                    flush()
                    if count % 64 == 0:
                        print(
                            name,
                            mode,
                            count,
                            "/",
                            len(items),
                            round(n / (time.monotonic() - t)),
                            "tokens/s",
                            flush=True,
                        )
                cf.wait([f for _, f in pending])
                flush()
            stats.update(
                tokens=n, decode_seconds=time.monotonic() - t, peak_bytes=torch.cuda.max_memory_allocated()
            )
            del model, dec
        gc.collect()
        torch.cuda.empty_cache()
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == len(items) + len(old)
    stats["wall_seconds"] = time.monotonic() - start
    stats["count"] = len(rows)
    stats["sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
    if mode == "diag":
        stats["diagnostic_accuracy"] = {
            k: sum(r["correct"] for r in rows if r["task"] == k) / sum(r["task"] == k for r in rows)
            for k in DIAG
        }
    target = root / (mode + ".done.json")
    if not target.exists() or items:
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(stats, indent=2))
        tmp.replace(target)
    print(name, mode, stats, flush=True)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--mode", choices=("diag", "formal"), default="diag")
    p.add_argument("--device", default="cuda:7")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--limit", type=int)
    p.add_argument("--output", default="results/generation")
    a = p.parse_args()
    if a.limit is not None and a.output == "results/generation":
        raise ValueError("smoke tests require a separate output root")
    for name in a.names:
        run(name, a.mode, a.device, a.batch, a.limit, a.output)
