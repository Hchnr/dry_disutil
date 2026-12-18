"""可复现地准备 WikiText-2 文章、通用多选题和互相隔离的校准分片。"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

DEFAULT_ROOT = "data/eval"
COMMON = ("piqa", "arc_easy", "hellaswag")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def wiki_documents(rows, split):
    """空行包围且只有一对等号的标题才是文章起点，避免小标题或表格的等号。"""
    starts = [i for i, line in enumerate(rows)
              if line.startswith(" = ") and not line.startswith(" = =")
              and line.endswith(" = \n") and not (i and rows[i - 1])
              and i + 1 < len(rows) and not rows[i + 1]]
    if not starts or any(rows[:starts[0]]):
        raise ValueError("unrecognized WikiText headers")
    for index, (start, stop) in enumerate(zip(starts, starts[1:] + [len(rows)])):
        yield {"id": f"{split}-{index:04d}", "text": "\n".join(rows[start:stop])}


def _encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return getattr(ids, "ids", ids)


def wiki_segments(tokenizer, split="train", count=32, length=512,
                  seed=20261217, root=DEFAULT_ROOT):
    """每段来自单篇文章，固定抽取顺序，前四段嵌套于 32 段。拒绝读取测试集。"""
    if split not in ("train", "validation") or length <= 0 or count <= 0:
        raise ValueError("requires train/validation and positive lengths")
    docs = list(read_jsonl(Path(root) / f"wiki_{split}.jsonl"))
    rng = random.Random(seed)
    rng.shuffle(docs)
    result = []
    for doc in docs:
        ids = _encode(tokenizer, doc["text"])
        if len(ids) < length:
            continue
        offset = rng.randrange(len(ids) - length + 1)
        result.append(ids[offset:offset + length])
        if len(result) == count:
            return result
    raise ValueError(f"{split}: only {len(result)} eligible documents")


def clean_hella(text):
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def example(task, row, index):
    """所有候选的正文统一带一个前导空格。答案从 0 开始编号。"""
    if task == "piqa":
        question = f"Question: {row['goal']}\nAnswer:"
        answers = [row["sol1"], row["sol2"]]
        label = int(row["label"])
    elif task == "arc_easy":
        question = f"Question: {row['question']}\nAnswer:"
        answers = row["choices"]["text"]
        label = row["choices"]["label"].index(row["answerKey"])
    elif task == "hellaswag":
        context = row["ctx_a"] + " " + row["ctx_b"].capitalize()
        question = clean_hella(row["activity_label"] + ": " + context)
        answers = [clean_hella(x) for x in row["endings"]]
        label = int(row["label"])
    else:
        raise ValueError(task)
    if not (0 <= label < len(answers) and all(a.strip() for a in answers)):
        raise ValueError(f"Invalid label or empty choice, {task} #{index}")
    return {"id": f"{task}-{index:05d}", "prompt": question.rstrip(),
            "choices": [" " + a.lstrip() for a in answers], "label": label}


def prepare(task, spec, root):
    import pyarrow.parquet as pq
    import requests
    repo, revision, filename, expected = spec[:4]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"
    raw = root / "cache" / f"{task}.parquet"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        res = requests.get(url, timeout=90)
        res.raise_for_status()
        temp = raw.with_suffix(".tmp")
        temp.write_bytes(res.content)
        temp.replace(raw)
    digest = sha256(raw)
    if len(spec) > 4 and spec[4] != digest:
        raise ValueError(f"checksum mismatch for {raw}")
    table = pq.read_table(raw)
    if len(table) != expected:
        raise ValueError(f"bad row count for {task}: {len(table)} != {expected}")
    if task.startswith("wiki_"):
        docs = list(wiki_documents(table["text"].to_pylist(), task[5:]))
        if len(docs) != (600 if task == "wiki_train" else 60):
            raise ValueError("WikiText-2 article segmentation failed")
    else:
        docs = [example(task, row, i) for i, row in enumerate(table.to_pylist())]
    path = root / f"{task}.jsonl"
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in docs),
                    encoding="utf8")
    return {"source": url, "source_sha256": digest, "items": len(docs),
            "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval_data.json")
    parser.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    args = parser.parse_args()
    manifest = {}
    for task, spec in json.loads(Path(args.config).read_text()).items():
        manifest[task] = prepare(task, spec, args.root)
        print(task, manifest[task]["items"], manifest[task]["sha256"])
    files = [args.root / f"wiki_{s}.jsonl" for s in ("train", "validation", "test")]
    texts = [row["text"] for p in files for row in read_jsonl(p)]
    if len(set(texts)) != len(texts):
        raise ValueError("repeated WikiText article")
    (args.root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
