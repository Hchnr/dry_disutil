"""Measure the revealed sided-checkpoint tail against its qualified parent and native shapes."""

import argparse
import fcntl
import gc
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import olmo31_math_forward_sided_qk as trial
from scripts.ifeval_run import sha, write_json


def snapshot(net, row, width):
    device = net.device
    ids = row["ids"]
    n = len(ids) - 1
    given = ids[:-1] + [0] * max(0, width - n)
    inputs = torch.tensor([given], device=device)
    y = net(input_ids=inputs, use_cache=False).logits[0, n // 2:n].float().cpu()
    return y, torch.tensor(ids[n // 2 + 1:])


def compare(base, value):
    a, y = base
    b, q = value
    if not torch.equal(y, q):
        raise ValueError("The compared native tensors have different true targets")
    v, w = a.log_softmax(-1), b.log_softmax(-1)
    delta = (v - w).gather(-1, y[:, None]).flatten()
    same = (a.view(torch.int32) == b.view(torch.int32)).all(-1)
    return {"target_nll_delta": delta.tolist(), "sum_nats": float(delta.double().sum()),
            "mean_nats": float(delta.double().mean()), "nonzero_target_nll_positions": int((delta != 0).sum()),
            "worst_target_pos_in_scored_half": int(delta.argmax()),
            "max_target_nll_delta": float(delta.max()), "top1_changed": int((a.argmax(-1) != b.argmax(-1)).sum()),
            "changed_logit_rows": int((~same).sum())}


@torch.inference_mode()
def diagnose(device):
    plan = trial.freeze()
    dense = trial.prior.compression_nll.load_checkpoint(Path(plan["source"]["path"]), device)
    receipt = trial.READ(trial.REPORT / "independent_text.json")
    admitted = trial.READ(trial.REPORT / "admission.json")
    if admitted["independent_pass"]:
        raise ValueError("This is the diagnostic of the revealed independent miss")
    cases = plan["check"]
    failed = {name for name, v in receipt["documents"].items() if v["nll_delta_nats"] or v["kl_nats"]}
    probes = [r for r in cases if r["id"] in failed]
    with trial.old.olmo_layer_rope(dense):
        gold, _ = trial.old.baseline(dense, cases, False)
        padded_gold = {r["id"]: [snapshot(dense, r, k) for k in (0, 128)] for r in probes}
    del dense
    gc.collect()
    torch.cuda.empty_cache()
    base = trial.prior.load_variable(Path(plan["anchor"]["path"]), device)
    with trial.old.olmo_layer_rope(base):
        same = trial.old.measure(base, cases, gold, {}, {}, {})
        shape_anchor = {r["id"]: [snapshot(base, r, k) for k in (0, 128)] for r in probes}
    anchor_states = trial.anchor.activations(base, probes)
    piece = {}
    current = trial.READ(trial.OUT / "config.json")
    earlier = trial.READ(Path(plan["anchor"]["path"]) / "config.json")
    with safe_open(trial.OUT / "model.safetensors", framework="pt", device="cpu") as f:
        for i, layer in enumerate(base.model.layers):
            for s, name in trial.SIDE_NAMES.items():
                config = current[name][i]
                if config == earlier[name][i]:
                    continue
                key = f"model.layers.{i}.self_attn.{s}"
                w, g = (f.get_tensor(key + suffix).to(device) for suffix in ("_proj.weight", "_norm.weight"))
                keep = torch.tensor(config["keep"], device=device)
                pr = getattr(layer.self_attn, f"{s}_proj")
                nm = getattr(layer.self_attn, f"{s}_norm")
                eps = nm.variance_epsilon
                for r, h in zip(probes, anchor_states[i], strict=True):
                    x = h[:, :len(r["ids"]) - 1].contiguous().to(device)
                    z = pr(x)
                    reference = [(z, *trial.anchor.norm(z, nm.weight, eps))]
                    by_dtype = trial.evaluate(w, g, keep, config["rank"], [(x, None, "b1_same_hidden")], reference, eps)
                    piece.setdefault(r["id"], {})[f"{i}:{s}"] = by_dtype["b1_same_hidden"]
    del base
    gc.collect()
    torch.cuda.empty_cache()
    candidate = trial.prior.load_variable(trial.OUT, device)
    with trial.old.olmo_layer_rope(candidate):
        shaped = {r["id"]: [snapshot(candidate, r, k) for k in (0, 128)] for r in probes}
    hotspot = {}
    for r in probes:
        key = r["id"]
        hotspot[key] = {"original_input_tokens": len(r["ids"]) - 1, "sided_cold_document": receipt["documents"][key],
                        "anchor_cold_document": same[key], "native_local_same_hidden_bit_counts": piece[key],
                        "width": {width: {"anchor_minus_dense": compare(d, a), "sided_minus_dense": compare(d, c),
                                         "sided_minus_anchor": compare(a, c)} for width, d, a, c in
                                  zip(("native", "right_padded_128"), padded_gold[key], shape_anchor[key], shaped[key], strict=True)}}
    score = trial.old.summaries({"anchor": same}, plan["independent_bounds"])["anchor"]
    write_json(trial.REPORT / "independent_tail_diagnostic.json", {"source_sha256": sha(Path(__file__)),
               "protocol_sha256": sha(trial.LOCK), "cold_scores_sha256": sha(trial.REPORT / "independent_text.json"),
               "anchor_on_revealed_panel": score, "hotspots": hotspot,
               "scope": "Post-hoc shared-input replay. Native sequence length vs right padding to 128, with same causal target window. "
                        "Raw active BF16, normalized BF16 and FP32 variance counts in that order. No model selection."})
    print("Original compact parent on revealed check", score["passed"], score["domains"], flush=True)
    for key, report in hotspot.items():
        print(key, report["original_input_tokens"], [s["sided_minus_anchor"]["sum_nats"] for s in report["width"].values()], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, choices=(4, 5), default=5)
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    with (trial.old.archive.base.ROOT.parent / f"cuda{args.device}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        diagnose(device)
