"""Measure native attention error and RMS drift on identical exposed prefill states."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import Decoder, apply_rotary_pos_emb, decoder_layer_rope
from scripts import eval_olmo3_think_complementarity as prior
from scripts import olmo3_head_orthogonal_qk_fusion as head
from scripts import olmo3_rope_rms_preserving_fusion as plane
from scripts.ifeval_run import sha, verify, write_json

CLOSED = prior.REPORT / "closed_code_protocol.json"
LOCK = plane.REPORT / "activation_protocol.json"
OUT = plane.REPORT / "activation_results.json"
SOURCE = plane.source.reference
PROMPT_DOMAINS = ("math", "code")


def freeze():
    if LOCK.exists():
        p = prior.read(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    pins = [Path(__file__), prior.LOCK, CLOSED, Path("src/drydistill/olmo_decode.py")]
    model_specs = dict(plane.freeze()["sources"])
    for method in (plane, head):
        construction = method.REPORT / "construction.json"
        receipt = prior.read(construction)
        verify(method.LOCK, receipt["protocol_sha256"])
        pins.extend((construction, method.LOCK))
        model_specs.update(receipt["artifacts"])
    p = {"pins": {str(f): sha(f) for f in pins}, "models": model_specs,
         "scope": "On the same BF16 inputs produced by the unchanged mixed model, compare native Q/K "
                  "linear maps, gain normalization, layer-specific RoPE and attention logits, using "
                  "the quarter-anchor three-quarters-Think score mixture as target. Report both "
                  "probability-space KL and per-token normalization drift. Reuse exposed prompt input "
                  "tokens only; neither control outcomes nor exposed labels select an artifact."}
    write_json(LOCK, p)
    return p


def capture(model, prompts):
    states = {d: [[] for _ in range(32)] for d in prompts}
    scope = {}
    with ExitStack() as stack, decoder_layer_rope():
        for i, layer in enumerate(model.model.layers):
            def save_x(_module, args, index=i):
                states[scope["domain"]][index].append(args[0][0].cpu())

            stack.callback(layer.self_attn.q_proj.register_forward_pre_hook(save_x).remove)
        decoder = Decoder(model, batch=1, context=256, graph=False)
        for d, rows in prompts.items():
            scope["domain"] = d
            for row in rows:
                decoder.prefill([row["input_ids"]], [0])
        layer_properties = [(l.self_attn.attention_type, l.self_attn.scaling) for l in model.model.layers]
        return states, layer_properties, decoder.rope, decoder.local_rope


def project(x, projection, gain, eps):
    raw = F.linear(x, projection).float()
    inverse = torch.rsqrt(raw.square().mean(1, keepdim=True) + eps)
    scaled = (gain * (raw * inverse)).bfloat16().view(1, len(x), plane.HEADS, -1)
    return scaled, inverse[:, 0].reciprocal()


def scores(x, tensors, eps, phase, scale):
    (q, qnorm), (k, knorm) = (project(x, *parts, eps) for parts in tensors)
    q, k = apply_rotary_pos_emb(q, k, *phase, unsqueeze_dim=2)
    return (q[0].float().transpose(0, 1) @ k[0].float().transpose(0, 1).mT) * scale, (qnorm, knorm)


def compare(rows, weights, eps, rotary, scaling, device):
    metric = {r: [0., 0., 0, 0, [], []] for r in weights if r not in ("anchor", "think")}
    for cpu_x in rows:
        x = cpu_x.to(device)
        n = len(x)
        phase = tuple(t[:, :n] for t in rotary)
        mask = torch.ones((n, n), dtype=torch.bool, device=device).tril()
        logits = {r: scores(x, w, eps[r], phase, scaling) for r, w in weights.items()}
        target = torch.lerp(logits["anchor"][0], logits["think"][0], plane.ALPHA)
        log_target = F.log_softmax(target.masked_fill(~mask, -torch.inf), dim=-1)
        for role, items in metric.items():
            logit, norms = logits[role]
            log_approx = F.log_softmax(logit.masked_fill(~mask, -torch.inf), dim=-1)
            kld = log_target.exp() * torch.where(mask, log_target - log_approx, 0.)
            items[0] += float((logit - target)[:, mask].square().sum(dtype=torch.float64))
            items[1] += float(kld.sum(dtype=torch.float64))
            items[2] += plane.HEADS * (n * (n + 1) // 2)
            items[3] += plane.HEADS * n
            for i, (q, ref) in enumerate(zip(norms, logits["mixed"][1], strict=True), 4):
                items[i].append((q / ref - 1.).abs().cpu())
    return {role: {"attention_score_sse": a, "attention_kl_sum": b, "score_positions": c, "distribution_rows": d,
                   "denominator_abs_relative_drift": {name: {"p99": float(torch.cat(values).quantile(.99)),
                                                             "max": float(torch.cat(values).max())}
                   for name, values in zip(("q", "k"), (q, k), strict=True)}}
            for role, (a, b, c, d, q, k) in metric.items()}


@torch.inference_mode()
def run(gpu):
    p = freeze()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    prompts = {"math": prior.read(prior.LOCK)["rows"]["math"], "code": prior.read(CLOSED)["rows"]}
    with ExitStack() as stack:
        lease = stack.enter_context((plane.WORK.parent.parent / f"cuda{gpu}.lease").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX)
        all_sources = {r: SOURCE.Checkpoint(stack, cfg) for r, cfg in p["models"].items()}
        eps = {r: prior.read(Path(cfg["path"]) / "config.json")["rms_norm_eps"] for r, cfg in p["models"].items()}
        parent = prior.common.load_model(Path(p["models"]["mixed"]["path"]), device)
        states, layers, full, local = capture(parent, prompts)
        del parent
        rows = []
        for i, (layer_type, scaling) in enumerate(layers):
            keys = plane.names(i)
            weights = {r: [(m.tensor(k[0]).to(device), m.tensor(k[1]).to(device)) for k in keys]
                       for r, m in all_sources.items()}
            rope = local if local is not None and layer_type == "sliding_attention" else full
            for domain, inputs in states.items():
                result = compare(inputs[i], weights, eps, rope, scaling, device)
                rows.append({"layer_zero_based": i, "domain": domain, "tokens": sum(len(x) for x in inputs[i]),
                             "roles": result})
            print(i, [round(r["roles"]["head_aligned"]["attention_score_sse"] /
                            r["roles"]["mixed"]["attention_score_sse"] - 1, 5) for r in rows[-2:]], flush=True)

    totals = {d: {r: {metric: sum(x["roles"][r][metric] for x in rows if x["domain"] == d)
                      for metric in ("attention_score_sse", "attention_kl_sum", "score_positions",
                                     "distribution_rows")}
                  for r in rows[0]["roles"]} for d in PROMPT_DOMAINS}
    write_json(OUT, {"protocol_sha256": sha(LOCK), "totals": totals, "layer_results": rows})
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    run(parser.parse_args().gpu)
