"""Prepare disjoint diagnostics, calibration-independent probes and generation tests."""

import concurrent.futures as cf
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

ROOT = Path("data/diagnostics")
SEED = 20261217


def read_data(item):
    name, (repo, rev, filename, count, expected) = item
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}"
    path = ROOT / (name + ".parquet")
    if not path.exists():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch on download of {filename}")
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch in cache: {path}")
    rows = pq.read_table(path).to_pylist()
    print(name, len(rows), list(rows[0]), flush=True)
    if len(rows) != count:
        raise ValueError((name, len(rows), count))
    return rows


def write_rows(name, rows):
    path = ROOT / (name + ".jsonl")
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(Path("configs/generation_data.json").read_text())
    with cf.ThreadPoolExecutor(5) as ex:
        data = dict(zip(cfg, ex.map(read_data, cfg.items())))
    # Use full documents. Each probe is at least 128 positions under both tokenizers.
    tokenizers = [Tokenizer.from_file(f"data/models/{name}/tokenizer.json") for name in ("qwen", "olmo-math")]
    docs = {
        "general": [
            (x["id"], x["text"])
            for x in map(json.loads, Path("data/eval/wiki_validation.jsonl").read_text().splitlines())
        ],
        "math": [(f"gsm-train-{i}", x["question"] + "\n" + x["answer"]) for i, x in enumerate(data["math"])],
        "code": [
            (
                f"mbpp-train-{x['task_id']}",
                "# " + x["text"] + "\n" + x["code"] + "\n" + "\n".join(x["test_list"]),
            )
            for x in data["code"]
        ],
    }
    probes = []
    for domain, seq in docs.items():
        random.Random(SEED).shuffle(seq)
        selected = 0
        for key, text in seq:
            if min(len(t.encode(text, add_special_tokens=False).ids) for t in tokenizers) < 128:
                continue
            probes.append(
                dict(id=key, domain=domain, split="discovery" if selected < 8 else "replication", text=text)
            )
            selected += 1
            if selected == 16:
                break
        if selected != 16:
            raise ValueError((domain, selected))
    write_rows("probes", probes)
    ids = {x["id"] for x in probes}
    choices = [int(k.rsplit("-", 1)[1]) for k, _ in docs["math"] if k not in ids][:32]
    for name, rows in [
        ("gsm_diag", [(i, data["math"][i]) for i in choices]),
        ("gsm8k", list(enumerate(data["gsm8k"]))),
    ]:
        write_rows(
            name,
            [
                dict(
                    id=f"{name}-{i}", question=x["question"], answer=x["answer"].rsplit("####", 1)[1].strip()
                )
                for i, x in rows
            ],
        )
    rows = list(data["mbpp"])
    random.Random(SEED).shuffle(rows)
    write_rows(
        "mbpp_diag",
        [
            dict(id=f"mbpp-val-{x['task_id']}", question=x["text"], tests=x["test_list"], reference=x["code"])
            for x in rows[:32]
        ],
    )
    write_rows(
        "humaneval",
        [
            dict(
                id=x["task_id"],
                question=x["prompt"],
                tests=[x["test"], f"check({x['entry_point']})"],
                entry=x["entry_point"],
                reference=x["canonical_solution"],
            )
            for x in data["humaneval"]
        ],
    )
    manifest = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.iterdir())
        if p.suffix in [".parquet", ".jsonl"]
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    prepare()
