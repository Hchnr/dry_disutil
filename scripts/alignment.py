"""Check the same-channel assumption before comparing OLMo FFN assignments."""

import argparse
import csv
import json
from pathlib import Path

import torch

from drydistill.independent import permutation_reference
from drydistill.stats import correlation, input_manifest, load_model, overlap


@torch.inference_mode()
def run(family, device):
    cfg = json.loads(Path("configs/stats.json").read_text())
    names = cfg["pairs"][family]
    ids, groups, _ = input_manifest(names, cfg)
    captures = []
    for name in names[:2]:
        model = load_model(name).to(device)
        layers = model.model.layers
        selected = (1, len(layers) // 2, len(layers))
        hidden = {}
        hooks = []
        for layer in selected:

            def record(module, inputs, index=layer):
                hidden[index] = inputs[0].detach().cpu()

            hooks.append(layers[layer - 1].mlp.down_proj.register_forward_pre_hook(record))
        model.model(input_ids=ids.to(device), use_cache=False)
        for hook in hooks:
            hook.remove()
        captures.append(hidden)
        del layers, model
        torch.cuda.empty_cache()
    rows = []
    for layer in selected:
        for gi, (group, index) in enumerate(groups.items()):
            a, b = [h[layer][index].to(device) for h in captures]
            null = permutation_reference(a, b, cfg["seed"] + layer * len(groups) + gi)
            obs = float(correlation(a, b).median())
            ea, eb = [x.float().square().mean((0, 1)) for x in (a, b)]
            rows.append(
                dict(
                    layer=layer,
                    group=group,
                    matched=obs,
                    above_shuffle=obs > null["shuffle_q975"],
                    top_overlap=overlap(ea, eb),
                    **null,
                )
            )
    dst = Path("reports") / family / "alignment.csv"
    dst.parent.mkdir(exist_ok=True, parents=True)
    with dst.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(
        family,
        "above shuffled reference",
        sum(r["above_shuffle"] for r in rows),
        "/",
        len(rows),
        "minimum",
        min(r["matched"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("olmo", "qwen"))
    p.add_argument("--device", default="cuda:6")
    args = p.parse_args()
    torch.set_num_threads(6)
    torch.cuda.set_device(args.device)
    run(args.family, args.device)
