"""Check that isolated execution accepts the supplied reference functions."""

import concurrent.futures as cf
from pathlib import Path
import json
from drydistill.code_test import check


def run_one(row):
    out = check((row["question"] if "entry" in row else "") + row["reference"], row["tests"])
    return row["id"], out


if __name__ == "__main__":
    for ds in ["mbpp_diag", "humaneval"]:
        with cf.ThreadPoolExecutor(6) as pool:
            scores = list(
                pool.map(
                    run_one, map(json.loads, Path(f"data/diagnostics/{ds}.jsonl").read_text().splitlines())
                )
            )
        print(ds, len(scores), [p for p in scores if p[1] != "pass"])
        Path("results/logs").mkdir(exist_ok=True, parents=True)
        Path("results/logs/" + ds + "_canonical.json").write_text(json.dumps(scores))

        if not all(v == "pass" for _, v in scores):
            raise RuntimeError(f"Reference check failed for {ds}")
