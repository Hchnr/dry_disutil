"""Capture BF16 ledger attention geometry from a single native prefill."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import GenerationConfig
from transformers.models.olmo3.modeling_olmo3 import rotate_half

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_quantity_retrieval_cases as design
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = design.REPORT, design.WORK


def rotary(value, cosine, sine):
    return value * cosine + rotate_half(value) * sine


@contextmanager
def capture(net, layers):
    stash, hooks = {}, []

    def setup_attn(index):
        def note(_module, _args, kwargs):
            stash[index]["rope"] = kwargs["position_embeddings"]
        return note

    def setup_proj(index):
        def note(_module, args, output):
            stash[index]["x"] = args[0][:, -1].detach()
            stash[index]["raw"] = output[:, -1].detach()
        return note

    def setup_norm(index):
        def note(_module, _args, output):
            stash[index]["k"] = output.detach()
        return note

    try:
        for index in layers:
            module = net.model.layers[index].self_attn
            stash[index] = {}
            hooks.append(module.register_forward_pre_hook(setup_attn(index), with_kwargs=True))
            hooks.append(module.q_proj.register_forward_hook(setup_proj(index)))
            hooks.append(module.k_norm.register_forward_hook(setup_norm(index)))
        yield stash
    finally:
        for hook in hooks:
            hook.remove()


def make_batch(net, cases):
    width = max(len(q["input_ids"]) for q in cases)
    pad = net.config.pad_token_id
    lengths = [len(q["input_ids"]) for q in cases]
    offsets = [width - length for length in lengths]
    ids = [[pad] * offset + q["input_ids"] for offset, q in zip(offsets, cases, strict=True)]
    mask = [[0] * offset + [1] * length for offset, length in zip(offsets, lengths, strict=True)]
    return torch.tensor(ids, device=net.device), torch.tensor(mask, device=net.device), offsets


def native_first(net, cases, settings):
    ids, mask, offsets = make_batch(net, cases)
    config = GenerationConfig(max_new_tokens=1, use_cache=True, do_sample=False, eos_token_id=settings["stops"],
                              pad_token_id=net.config.pad_token_id, return_dict_in_generate=True,
                              output_scores=True)
    result = net.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    logit = result.scores[0].float()
    if not torch.equal(result.sequences[:, :-1], ids) or not torch.equal(result.sequences[:, -1], logit.argmax(1)):
        raise ValueError("The native prefill contract changed")
    return logit, offsets


def fact_direction(attn, slot, cases, offsets):
    """Differentiate initial-versus-final RoPE scores with respect to the raw query."""
    raw, x = slot["raw"], slot["x"]
    heads, dim = raw.size(-1) // attn.head_dim, attn.head_dim
    cosine, sine = slot["rope"]
    k = slot["k"].view(slot["k"].size(0), slot["k"].size(1), heads, dim).transpose(1, 2)
    kr = rotary(k, cosine[:, None], sine[:, None]).float()
    q = attn.q_norm(raw).view(raw.size(0), heads, dim)
    cq, sq = cosine[:, None, -1], sine[:, None, -1]
    qr = rotary(q, cq, sq).float()

    def fact(i, role):
        pos = [offsets[i] + j for j in cases[i]["positions"][role]]
        return kr[i, :, pos, :].mean(dim=1)

    delta = torch.stack([fact(i, "base") - fact(i, "net") for i in range(len(cases))])
    current = (qr * delta).sum(dim=-1) * attn.scaling
    v = raw.float().view(raw.size(0), heads, dim)
    gradient_norm = rotary(delta, cq.float(), -sq.float()) * attn.q_norm.weight.float().view(1, heads, dim)
    ivar = (v.square().mean(dim=(1, 2), keepdim=True) + attn.q_norm.variance_epsilon).rsqrt()
    # The logit includes an RMS across the entire Q vector. Preserve local head
    # support by choosing a tangent of each head; this cancels the common
    # denominator derivative to first order across all accessed heads.
    radial = (gradient_norm * v).sum(dim=-1, keepdim=True) / v.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    gradients = (gradient_norm - radial * v) * ivar * attn.scaling
    return {"x": x.float().cpu(), "q": v.cpu(), "signed_key_grad": gradients.cpu(), "gap": current.cpu()}


def probe_rows(cases, scores):
    selected = scores.argmax(dim=-1)
    result = []
    for q, scores_i, guess in zip(cases, scores, selected, strict=True):
        result.append({k: q[k] for k in ("id", "pair", "family", "role", "gold", "foil", "target_id", "foil_id")} |
                      {"winner": int(guess), "first_correct": int(guess) == q["target_id"],
                       "target_minus_foil": float(scores_i[q["target_id"]] - scores_i[q["foil_id"]]),
                       "target_minus_winner": float(scores_i[q["target_id"]] - scores_i[guess])})
    return result


def load_result(role, split):
    receipt = REPORT / f"{role}_{split}_geometry.json"
    result = design.previous.data.read(receipt)
    for fname, digest in result["pins"].items():
        verify(Path(fname), digest)
    tensors = Path(result["tensors"])
    verify(tensors, result["tensor_sha256"])
    return result["rows"], torch.load(tensors, map_location="cpu", weights_only=True), receipt


@torch.inference_mode()
def run(net, plan, cases, with_geometry=True):
    layers = plan["layers"]
    outcomes = []
    parts = {key: [] for key in layers}
    with olmo_layer_rope(net), capture(net, layers) as seen:
        for start in range(0, len(cases), plan["batch"]):
            rows = cases[start:start + plan["batch"]]
            score, offsets = native_first(net, rows, plan)
            if with_geometry:
                outcomes.extend(probe_rows(rows, score))
                for key in layers:
                    parts[key].append(fact_direction(net.model.layers[key].self_attn, seen[key], rows, offsets))
            else:
                for key in layers:
                    parts[key].append({"x": seen[key]["x"].float().cpu()})
                outcomes.extend({"id": q["id"], "winner": int(z)} for q, z in zip(rows, score.argmax(1), strict=True))
    final = {n: {k: torch.cat([part[k] for part in group]) for k in group[0]} for n, group in parts.items()}
    return outcomes, final


def run_role(role, gpu):
    plan = design.freeze()
    splits = ("source", "guard") if role == "fixed_masked" else ("source", "anchor")
    pending = []
    for split in splits:
        expected = REPORT / f"{role}_{split}_geometry.json"
        if expected.exists():
            load_result(role, split)
        else:
            pending.append(split)
    if not pending:
        return
    base = design.previous.BASE.models
    with base.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net, _ = base.open_role(plan, role, device)
        for split in pending:
            cases = design.load_cases(plan, split)
            rows, values = run(net, plan, cases, with_geometry=split != "guard")
            tensors = WORK / f"{role}_{split}.pt"
            torch.save(values, tensors)
            refs = (Path(__file__), design.LOCK, Path(plan["cases"][split]["file"]))
            result = {"pins": {str(p): sha(p) for p in refs}, "tensors": str(tensors), "tensor_sha256": sha(tensors),
                      "role": role, "split": split, "gpu": gpu, "rows": rows}
            write_json(REPORT / f"{role}_{split}_geometry.json", result)
            print(role, split, len(rows), sum(q.get("first_correct", False) for q in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=design.MODELS)
    parser.add_argument("--gpu", required=True, type=int, choices=(3, 4))
    args = parser.parse_args()
    run_role(args.role, args.gpu)
