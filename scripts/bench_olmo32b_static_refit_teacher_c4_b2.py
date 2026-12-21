"""Preregister and time two independent C4 prefixes with the 32B teacher and student."""

from pathlib import Path

import bench_olmo32b_static_refit_teacher_runtime as control
from tokenizers import Tokenizer


def freeze(output, devices, source, student):
    old_path = control.resident.REPORT / "protocol.json"
    old, = [r for r in control.experiment.base.read(old_path)["requests"] if r["name"] == "c4_b2_1280"]
    corpus = Path(old["source"])
    if control.experiment.shared.sha256(corpus) != old["sha256"]:
        raise ValueError("Changed C4 corpus relative to the fixed host holdout")
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    selected = []
    for row in control.resident.read_jsonl(corpus):
        if row["id"] in old["documents"]:
            continue
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if len(tokens) >= 1280:
            selected.append((row["id"], tokens[:1280]))
        if len(selected) == 2:
            break
    if len(selected) != 2 or selected[0][0] == selected[1][0]:
        raise ValueError("Not enough distinct unused C4 prompts at length 1,280")
    case = {"name": "c4_b2_1280_independent", "source": str(corpus), "sha256": old["sha256"],
            "batch": 2, "length": 1280, "documents": [key for key, _ in selected],
            "ids": [ids for _, ids in selected], "excluded": old["documents"],
            "selection": "First two documents in order with at least 1280 tokens, excluding earlier C4 B2 prompts."}
    return control.freeze(output, devices, source, student, case=case, extra_files=(old_path, Path(__file__)))


if __name__ == "__main__":
    control.main(__doc__, default_devices=(5, 6), freeze_protocol=freeze)
