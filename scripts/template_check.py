"""Compare the frozen math prompt with the exact teacher template on diagnostics only."""

import argparse
from contextlib import chdir
import json
from pathlib import Path
import subprocess
import sys

from transformers import AutoTokenizer

from drydistill.generation import prompt, load_rows
from drydistill.generation_report import read_scores, write_csv

NAMES = ["olmo-math", "olmo-code", "mean", "allocate"]


def main(device):
    source = Path.cwd()
    root = Path("results/template_check").resolve()
    (root / "configs").mkdir(parents=True, exist_ok=True)
    for name in ("data", "artifacts"):
        if not (root / name).exists():
            (root / name).symlink_to(source / name, target_is_directory=True)
    cfg = json.loads(Path("configs/generation.json").read_text())
    tok = AutoTokenizer.from_pretrained("data/models/olmo-math", local_files_only=True)
    for row in load_rows("gsm_diag"):
        text, _ = prompt(row, cfg)
        official = tok.apply_chat_template(
            [{"role": "user", "content": row["question"]}], tokenize=False, add_generation_prompt=True
        )
        if text != official + "\n" or tok.encode(text, add_special_tokens=False) != (
            tok.encode(official, add_special_tokens=False) + [198]
        ):
            raise ValueError("Not a single-token change")
    cfg["math"]["suffix"] = cfg["math"]["suffix"].removesuffix("\n")
    cfg["version"] += "-native-math"
    (root / "configs/generation.json").write_text(json.dumps(cfg, indent=2) + "\n")
    short, meta = read_scores(source / "results/generation", NAMES, "diag")
    for name in NAMES:
        if not (root / "results/generation" / name / "diag.done.json").is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "drydistill.generation",
                    name,
                    "--mode",
                    "diag",
                    "--device",
                    device,
                ],
                cwd=root,
                check=True,
            )
    with chdir(root):
        native, details = read_scores(Path("results/generation"), NAMES, "diag")
    rows = []
    for i, name in enumerate(NAMES):
        rows.append(
            dict(
                name=name,
                total=len(native["gsm_diag"][i]),
                main_correct=int(short["gsm_diag"][i].sum()),
                native_correct=int(native["gsm_diag"][i].sum()),
                main_cutoff=meta[name]["gsm_diag_length_limit"],
                native_cutoff=details[name]["gsm_diag_length_limit"],
                main_marker=meta[name]["marked"],
                native_marker=details[name]["marked"],
            )
        )
    write_csv(source / "reports/template_diag.csv", rows)
    print(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:4")
    main(p.parse_args().device)
