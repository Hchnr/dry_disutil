"""Capture native, teacher-paired output-order decision margins at the return site."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import GenerationConfig

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_order_role_contrast_cases as design
from scripts.ifeval_run import sha, write_json

study, REPORT, WORK = design.study, design.REPORT, design.WORK


def probe(model, rows, stops):
    """Capture one genuine greedy decoding step in the native cache shape."""
    block = model.model.layers[-1]
    mem = {}

    def capture_mlp(_, args, out):
        mem.update(skip=args[0][:, -1].detach(), down=out[:, -1].detach())

    def capture_down(_, args):
        mem["inner"] = args[0][:, -1].detach()

    def capture_head(_, args, out):
        mem.update(head=args[0][:, -1].detach(), logits=out[:, -1].detach())

    hooks = (block.mlp.register_forward_hook(capture_mlp), block.mlp.down_proj.register_forward_pre_hook(capture_down),
             model.lm_head.register_forward_hook(capture_head))
    width = max(len(q["input_ids"]) for q in rows)
    pad = model.config.pad_token_id
    ids, masks = [], []
    for q in rows:
        n = width - len(q["input_ids"])
        ids.append([pad] * n + q["input_ids"])
        masks.append([0] * n + [1] * len(q["input_ids"]))
    try:
        generated = model.generate(
            input_ids=torch.tensor(ids, dtype=torch.long, device=model.device),
            attention_mask=torch.tensor(masks, dtype=torch.long, device=model.device),
            generation_config=GenerationConfig(max_new_tokens=1, do_sample=False, use_cache=True,
                                               pad_token_id=pad, eos_token_id=sorted(stops)),
        )[:, -1]
    finally:
        for listener in hooks:
            listener.remove()
    scores = mem.pop("logits")
    if not torch.equal(scores.argmax(dim=-1), generated):
        raise ValueError("The cached native step did not match captured logit winners")
    choices = torch.tensor([q["choice_ids"] for q in rows], device=scores.device)
    opts = scores.gather(1, choices).float()
    best_values, best_tokens = scores.topk(8, dim=-1)
    data = []
    for i, q in enumerate(rows):
        desired = int(q["mode"] == "scan")
        good, bad = float(opts[i, desired]), float(opts[i, 1 - desired])
        upper = next(float(v) for token, v in zip(best_tokens[i], best_values[i], strict=True)
                     if int(token) != q["choice_ids"][desired])
        data.append({"id": q["id"], "family": q["family"], "style": q["style"], "mode": q["mode"],
                     "choice_ids": q["choice_ids"], "choice_logits": opts[i].tolist(),
                     "top_ids": best_tokens[i].tolist(), "top_values": best_values[i].float().tolist(),
                     "native": int(generated[i]), "strict_choice": int(generated[i]) == q["choice_ids"][desired],
                     "pair_margin": good - bad, "all_margin": good - upper})
    return data, {k: v.cpu() for k, v in mem.items()}


@torch.inference_mode()
def run(role, gpu):
    protocol = design.freeze()
    target = REPORT / f"{role}_source.json"
    if target.exists():
        return study.leases.pinned(target)
    source = Path(protocol["source"])
    tasks = study.READ(source)
    plans = study.freeze()
    captured, native = {}, []
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(plans, role, device)
        with olmo_layer_rope(model):
            for start in range(0, len(tasks), protocol["probe_batch"]):
                part = tasks[start:start + protocol["probe_batch"]]
                data, states = probe(model, part, plans["stops"])
                native.extend(data)
                for name, value in states.items():
                    captured.setdefault(name, []).append(value)
    refs = [Path(__file__), design.LOCK, source, study.LOCK]
    file = WORK / f"{role}_source_states.npz"
    arrays = {name: torch.cat(rows).contiguous().view(torch.int16).numpy()
              for name, rows in captured.items()}
    np.savez(file, **arrays)
    refs.append(file)
    scored = {"pins": {str(p): sha(p) for p in refs}, "role": role, "gpu": gpu,
              "source_positions": len(native), "model_input_tokens": sum(len(q["input_ids"]) for q in tasks),
              "correct_pair_winners": sum(q["pair_margin"] > 0 for q in native),
              "native_canonical": sum(q["strict_choice"] for q in native), "states": str(file), "rows": native}
    write_json(target, scored)
    print({k: v for k, v in scored.items() if k not in ("pins", "rows")}, flush=True)
    return scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=design.MODELS)
    parser.add_argument("--gpu", type=int, default=0)
    options = parser.parse_args()
    run(options.role, options.gpu)
