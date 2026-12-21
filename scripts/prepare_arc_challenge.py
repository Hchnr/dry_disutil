"""Pin ARC-Challenge validation and test for follow-up compression experiments."""

import argparse
from pathlib import Path

from drydistill.eval_data import prepare, read_jsonl, sha256
from drydistill.eval_run import save

SPLITS = {
    "validation": (299, "395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05"),
    "test": (1172, "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/compression_arc"))
    args = parser.parse_args()
    manifest = {}
    for split, (count, digest) in SPLITS.items():
        stem = f"arc_challenge_{split}"
        spec = (
            "allenai/ai2_arc",
            "210d026faf9955653af8916fad021475a3f00453",
            f"ARC-Challenge/{split}-00000-of-00001.parquet",
            count,
            digest,
        )
        temp = args.out / split
        metadata = prepare("arc_easy", spec, temp)
        destination = args.out / f"{stem}.jsonl"
        rows = [{**row, "id": f"{stem}-{i:05d}"} for i, row in enumerate(read_jsonl(temp / "arc_easy.jsonl"))]
        save(destination, rows, lines=True)
        manifest[stem] = {**metadata, "sha256": sha256(destination)}
        print(stem, count, manifest[stem]["sha256"], flush=True)
    save(args.out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
