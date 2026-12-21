"""Compare the actual BF16 updates when reusing a mask across Code revisions."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights
from scripts import eval_math_delta_code_revision as revision
from scripts import math_delta_path_fold as fold
from scripts.ifeval_run import REPORTS, sha, verify, write_json

OUTPUT = REPORTS / "math_delta_code_revision_geometry.json"


def summarize(v):
    old, new, dot, old_n, new_n, overlap = map(float, v)
    return {"old_squared_displacement": old, "new_squared_displacement": new,
            "direction_cosine": dot / np.sqrt(old * new), "old_changed_values": int(old_n),
            "new_changed_values": int(new_n), "intersection_changed_values": int(overlap),
            "changed_value_jaccard": overlap / (old_n + new_n - overlap)}


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    freeze = revision.register()
    source = [Weights(Path("data/models") / name) for name in ("olmo-code", revision.CODE, revision.MATH)]
    totals = {i: np.zeros(6, dtype=float) for i, selected in enumerate(freeze["selected_groups"]) if selected}
    matrices = 0
    with ExitStack() as files:
        handles = []
        for weights in source:
            opened = {}
            for name, digest in weights.source["weights"].items():
                path = weights.path / name
                verify(path, digest)
                opened[name] = files.enter_context(safe_open(path, framework="pt", device="cpu"))
            handles.append(opened)
        for key, group in fold.task_groups().items():
            if group not in totals:
                continue
            old, new, math = [f[s.mapping[key]].get_tensor(key) for f, s in zip(handles, source, strict=True)]
            a = fold.rounded_source(old, math).float() - old.float()
            b = fold.rounded_source(new, math).float() - new.float()
            mask_a = a.ne(0)
            mask_b = b.ne(0)
            vals = ((a * a).sum(dtype=torch.float64), (b * b).sum(dtype=torch.float64),
                    (a * b).sum(dtype=torch.float64), mask_a.sum(), mask_b.sum(), (mask_a & mask_b).sum())
            totals[group] += [float(v) for v in vals]
            matrices += 1
    if matrices != 112:
        raise ValueError("the transferred projection inventory changed")
    result = {"revision_registration_sha256": sha(revision.INITIAL_REGISTRATION),
              "sources": {s.path.name: sha(s.path / "source.json") for s in source},
              "projections": matrices, "overall": summarize(sum(totals.values())),
              "by_group": {str(i): summarize(v) for i, v in totals.items()}}
    write_json(OUTPUT, result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
