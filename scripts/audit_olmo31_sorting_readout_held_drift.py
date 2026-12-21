"""Measure full-vocabulary drift on identical held MBPP histories."""

import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
from torch.nn.functional import linear

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_sorting_readout_metric as evaluation
from scripts.ifeval_run import sha, verify, write_json


study, report = evaluation.study, evaluation.REPORT
OUT = report / "held_same_history.json"


def checkpoint_matrix(spec, name, device):
    path = Path(spec["path"]) / "model.safetensors"
    verify(path, spec["weights_sha256"])
    with safe_open(path, framework="pt", device="cpu") as file:
        return file.get_tensor(name).to(device)


def batch_inputs(tokens, cases, device, pad):
    seq = [q["input_ids"] + r["tokens"][:-1] for q, r in zip(cases, tokens, strict=True)]
    start = [len(q["input_ids"]) - 1 for q in cases]
    width = max(map(len, seq))
    padded = [[pad] * (width - len(s)) + s for s in seq]
    attention = [[0] * (width - len(s)) + [1] * len(s) for s in seq]
    i, j = [], []
    for b, (s, a) in enumerate(zip(seq, start, strict=True)):
        positions = np.unique(np.linspace(a, len(s) - 1, min(10, len(s) - a), dtype=np.int64))
        i.extend([b] * len(positions))
        j.extend((positions + width - len(s)).tolist())
    attn = torch.tensor(attention, device=device)
    positions = attn.long().cumsum(1) - 1
    positions[attn == 0] = 1
    return (torch.tensor(padded, device=device), attn, positions,
            torch.tensor(i, device=device), torch.tensor(j, device=device))


def digest(prob, scores, other):
    delta = (other - scores).double()
    mean = (prob * delta).sum(1)
    kl = torch.log1p((prob * torch.expm1(delta - mean[:, None])).sum(1)).clamp_min(0)
    diff = (other.argmax(1) != scores.argmax(1))
    return kl.cpu().numpy(), diff.cpu().numpy()


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    frozen, plan = evaluation.evaluation_protocol(), evaluation.models()
    receipt_path = report / "fixed_masked_broad.json"
    history = study.leases.pinned(receipt_path)["rows"]["whole"]
    cases = study.READ(Path(frozen["broad"]))
    if [q["id"] for q in cases] != [row["id"] for row in history]:
        raise ValueError("Held-case order changed")
    spec = study.leases.pinned(evaluation.fitted.OUT)
    diffs, native_equal = [], 0
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        model, _ = study.open_role(plan, "fixed_masked", device)
        layer = model.model.layers[-1]
        norm = layer.post_feedforward_layernorm
        cache = {}
        def skip(_, args):
            cache["skip"] = args[0]
        def down(_, args, value):
            cache.update({"z": args[0], "down": value})
        hooks = [layer.mlp.register_forward_pre_hook(skip), layer.mlp.down_proj.register_forward_hook(down)]
        edits = {role: checkpoint_matrix(plan["models"][role], spec["matrix"], device)
                 for role in (evaluation.fitted.previous.ROLE, evaluation.fitted.ROLE)}
        try:
            with olmo_layer_rope(model):
                for start in range(0, len(history), 4):
                    records, cohort = history[start:start + 4], cases[start:start + 4]
                    ids, mask, positions, i, j = batch_inputs(records, cohort, device, model.config.pad_token_id)
                    native = model.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                         use_cache=False).last_hidden_state
                    reconstructed = model.model.norm(cache["skip"] + norm(cache["down"]))
                    native_equal += int((reconstructed[i, j] == native[i, j]).all(1).sum())
                    values = model.lm_head(native[i, j]).float()
                    p = values.double().softmax(1)
                    z, old = cache["z"], layer.mlp.down_proj.weight
                    ref = linear(z, old)
                    pair = {}
                    for role, matrix in edits.items():
                        delta = linear(z, matrix).float() - ref.float()
                        physical = (cache["down"].float() + delta).to(torch.bfloat16)
                        estimate = model.model.norm(cache["skip"] + norm(physical))
                        restored = (native[i, j].float() + estimate[i, j].float() - reconstructed[i, j].float()).to(torch.bfloat16)
                        pair[role] = digest(p, values, model.lm_head(restored).float())
                    for index, row in enumerate(cohort):
                        mask_case = i.cpu().numpy() == index
                        diffs.append({"id": row["id"], "positions": int(mask_case.sum()),
                                      "models": {role: {"kl": kl[mask_case].tolist(),
                                                        "token_flips": int(diff[mask_case].sum())}
                                                 for role, (kl, diff) in pair.items()}})
                    print("same native test histories", len(diffs), "/", len(cases), flush=True)
        finally:
            for hook in hooks:
                hook.remove()
    old, new = evaluation.fitted.previous.ROLE, evaluation.fitted.ROLE
    summary = {}
    for role in (old, new):
        observations = [c["models"][role] for c in diffs]
        all_kl = [v for r in observations for v in r["kl"]]
        summary[role] = {"mean_kl": float(np.mean(all_kl)), "p95_kl": float(np.quantile(all_kl, .95)),
                         "top1_flips": sum(r["token_flips"] for r in observations)}
    old_program = np.asarray([np.mean(r["models"][old]["kl"]) for r in diffs])
    new_program = np.asarray([np.mean(r["models"][new]["kl"]) for r in diffs])
    rng = np.random.default_rng(402681)
    draws = rng.integers(len(diffs), size=(20000, len(diffs)))
    interval = np.quantile((new_program - old_program)[draws].mean(1), [.025, .975]).tolist()
    refs = (Path(__file__), evaluation.LOCK, receipt_path, evaluation.fitted.OUT, evaluation.fitted.previous.PROOF)
    result = {"pins": {str(p): sha(p) for p in refs}, "cases": diffs, "joint_rows": sum(c["positions"] for c in diffs),
              "native_reconstruction_exact_rows": native_equal, "summary": summary, "difference_ci95_nats": interval,
              "scope": "Same actual fixed-fusion continuations on official MBPP test records. "
                       "The complete prefix is teacher-forced in one batched forward and both physical "
                       "final FFN down projections are compared on the same states, with BF16 numerics "
                       "and the original full vocabulary. These states did not enter either fit."}
    write_json(OUT, result)
    print(summary, interval, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=7)
    run(parser.parse_args().gpu)
