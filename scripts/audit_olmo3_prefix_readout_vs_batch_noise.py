"""Separate actual readout movement from batch-shape noise at four-way common prefixes."""

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from scripts import eval_olmo3_prefix_cross_batch as study
from scripts.ifeval_run import sha, verify, write_json


def physically_edited_rows(p):
    key = "lm_head.weight"
    with ExitStack() as stack:
        slices = []
        for role in study.ROLES:
            receipt = p["models"][role]
            root = Path(receipt["path"])
            mapping = root / "model.safetensors.index.json"
            if mapping.is_file():
                name = study.panel.fit.read(mapping)["weight_map"][key]
            else:
                name, = receipt["shards"]
            verify(root / name, receipt["shards"][name])
            stored = stack.enter_context(safe_open(root / name, framework="pt", device="cpu"))
            slices.append(stored.get_slice(key))
        left, right = slices
        if left.get_shape() != right.get_shape() or left.get_dtype() != right.get_dtype() or left.get_dtype() != "BF16":
            raise ValueError("The teacher-shaped head inventory is malformed")
        bits = []
        for start in range(0, left.get_shape()[0], 512):
            sl = slice(start, start + 512)
            bits.append((left[sl].view(torch.int16) != right[sl].view(torch.int16)).any(dim=1))
    return torch.cat(bits)


def summaries(xs):
    return {k: (np.quantile([x[k] for x in xs], [.1, .5, .9, 1]).tolist() if xs else [])
            for k in ("full_rms", "edited_row_rms", "headroom_rows_rms", "max_abs", "changed_outside_edit")}


def difference(a, b, edited, ranks):
    d = a.float() - b.float()
    return {"full_rms": d.square().mean().sqrt().item(), "edited_row_rms": d[edited].square().mean().sqrt().item(),
            "headroom_rows_rms": d[ranks].square().mean().sqrt().item(), "max_abs": d.abs().max().item(),
            "changed_outside_edit": int((a.view(torch.int16)[~edited] != b.view(torch.int16)[~edited]).sum())}


def audit(domains):
    p = study.freeze()
    changed = physically_edited_rows(p)
    raw = {}
    data = {}
    for domain in domains:
        paths, logits = {}, {}
        for role in study.ROLES:
            for batch in (1, 4):
                key = (role, batch)
                receipt = study.locations(role, domain, batch)[2]
                arm = study.read_arm(role, domain, batch)
                paths[key] = {q["id"]: q["tokens"] for q in arm["rows"]}
                logits[key] = load_file(study.locations(role, domain, batch)[1], device="cpu")
                raw[str(receipt)] = sha(receipt)
        a, b = study.ROLES
        order = ((a, 1), (b, 1), (a, 4), (b, 4))
        observations = {name: [] for name in ("readout_at_b1", "mixed_b1_vs_b4", "posterior_b1_vs_b4")}
        for q in paths[a, 1]:
            for offset in study.OFFSETS:
                key = f"{q}@{offset}"
                if any(key not in logits[arm] for arm in order):
                    continue
                if any(paths[arm][q][:offset] != paths[a, 1][q][:offset] for arm in order[1:]):
                    continue
                left, right, left_b4, right_b4 = (logits[arm][key] for arm in order)
                ranks = torch.cat([z.topk(8).indices for z in (left, right, left_b4, right_b4)]).unique()
                observations["readout_at_b1"].append(difference(left, right, changed, ranks))
                observations["mixed_b1_vs_b4"].append(difference(left, left_b4, changed, ranks))
                observations["posterior_b1_vs_b4"].append(difference(right, right_b4, changed, ranks))
        data[domain] = {"n_four_way_positions": len(observations["readout_at_b1"]),
                        "summary": {k: summaries(rows) for k, rows in observations.items()},
                        "readout_calls_with_difference_in_unedited_rows": sum(
                            bool(q["changed_outside_edit"]) for q in observations["readout_at_b1"])}
    indices = changed.nonzero().flatten().tolist()
    report = {"protocol_sha256": sha(study.LOCK), "pins": {str(Path(__file__)): sha(Path(__file__))} | raw,
              "edited_rows": len(indices), "edited_indices_sha256": hashlib.sha256(str(indices).encode()).hexdigest(),
              "methods": "At predefined offsets, retain only positions where both models at both shapes have the "
                         "same prompt and preceding emitted IDs. Compare two different readouts at B1 versus shape "
                         "noise in one fixed model. Headroom rows are the union of all four top-8 sets. Quantiles "
                         "are p10, median, p90 and max; edited support is reread from the physical checkpoints.",
              "domains": data}
    name = "readout_and_batch_noise.json" if len(domains) == 2 else f"readout_and_batch_noise_{domains[0]}.json"
    write_json(study.REPORT / name, report)
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=study.DOMAINS)
    args = parser.parse_args()
    audit((args.domain,) if args.domain else tuple(study.DOMAINS))
