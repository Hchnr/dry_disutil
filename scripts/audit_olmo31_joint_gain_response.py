"""Measure native-BF16 Q/K responses on identical real hidden inputs."""

import argparse
import fcntl
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill import rope_gain_merge as algebra
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_joint_gain_rounding as experiment
from scripts.ifeval_run import sha, verify, write_json

WIKI = Path("data/eval/wiki_validation.jsonl")
WIDTH = 64
CASES_PER_DOMAIN = 6
LOCK = experiment.REPORT / "activation_protocol.json"
OUT = experiment.REPORT / "activation_response.json"
READ = experiment.READ


def stable(label):
    return hashlib.sha256(f"qk-gain-response-v1/{label}".encode()).digest()


def freeze():
    plan = experiment.freeze()
    if LOCK.exists():
        record = READ(LOCK)
        for name, digest in record["pins"].items():
            verify(Path(name), digest)
        return plan, record
    build = READ(experiment.CALCULATION)
    verify(experiment.LOCK, build["protocol_sha256"])
    spec = plan["models"]["half"]
    tokenizer = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    items = {d: [{"id": row["id"], "ids": row["input_ids"][:WIDTH]}
                 for row in sorted(rows, key=lambda r: stable(r["id"])) if len(row["input_ids"]) >= WIDTH]
             [:CASES_PER_DOMAIN]
             for d, rows in READ(experiment.panel.CASES).items()}
    with WIKI.open() as handle:
        wiki = sorted((json.loads(line) for line in handle), key=lambda row: stable(row["id"]))
    items["wiki"] = []
    for row in wiki:
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if len(ids) < WIDTH:
            continue
        items["wiki"].append({"id": row["id"], "ids": ids[:WIDTH]})
        if len(items["wiki"]) == CASES_PER_DOMAIN:
            break
    if any(len(rows) != CASES_PER_DOMAIN for rows in items.values()):
        raise ValueError("Missing deterministic audit sequences")
    files = (Path(__file__), experiment.LOCK, experiment.CALCULATION, experiment.panel.CASES, WIKI)
    record = {
        "pins": {str(p): sha(p) for p in files}, "documents": items,
        "method": "Capture actual BF16 input to both attention projections in the unchanged midpoint on "
                  "held WikiText, math prompt and benign standalone code prompt prefixes. Replay both real "
                  "teacher matrices and each gain variant at identical per-layer inputs. Form scores after "
                  "BF16 projection, actual RMS epsilon, BF16 gain multiplication and real RoPE. Evaluate "
                  "causal score MSE and predictive KL to the equal teacher attention mixture. The whole-head "
                  "measurement includes the cross-plane terms omitted by the construction objective. "
                  "Separately relax all four phase coefficients to independent real values; this gives "
                  "an upper bound on how much any gain-only change could improve the plane proxy. "
                  "No observations feed the weight-only map.",
    }
    write_json(LOCK, record)
    return plan, record


def normalized(values, gain, epsilon):
    fp = values.float()
    return (gain * (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + epsilon))).to(values.dtype)


@torch.inference_mode()
def capture(model, documents, device):
    inputs = tuple(d["ids"] for d in documents)
    layers = model.model.layers
    stored = {}
    with ExitStack() as stack:
        for index, layer in enumerate(layers):
            def save(_, args, layer_id=index):
                stored[layer_id] = args[0].detach().clone()
            stack.callback(layer.self_attn.q_proj.register_forward_pre_hook(save).remove)
        with decoder_layer_rope():
            runner = Decoder(model, batch=len(inputs), context=WIDTH, graph=False)
            runner.prefill(inputs, list(range(len(inputs))))
    if len(stored) != len(layers) or any(x.device != device for x in stored.values()):
        raise ValueError("Failed to capture all real model hidden inputs")
    return stored, (runner.rope, runner.local_rope)


def attention_scores(query, key, gains, eps, trig, heads):
    b, n, hidden = query.shape
    shape = (b, n, heads, hidden // heads)
    q = normalized(query, gains[0], eps).reshape(shape)
    k = normalized(key, gains[1], eps).reshape(shape)
    q, k = apply_rotary_pos_emb(q, k, *(x[:, :n] for x in trig), unsqueeze_dim=2)
    q, k = q.transpose(1, 2).double(), k.transpose(1, 2).double()
    return (q @ k.transpose(-1, -2)) / (hidden // heads)**.5


def layer_metrics(model, index, inputs, rope, checkpoints, heads):
    parent = model.model.layers[index].self_attn
    use_local = parent.attention_type == "sliding_attention" and rope[1] is not None
    trig = rope[1 if use_local else 0]
    prefix = f"model.layers.{index}.self_attn."
    eps = parent.q_norm.variance_epsilon
    names = tuple(prefix + f"{side}_norm.weight" for side in ("q", "k"))
    projections = tuple(prefix + f"{side}_proj.weight" for side in ("q", "k"))
    actual_mid = (parent.q_proj(inputs), parent.k_proj(inputs))
    gains_mid = (parent.q_norm.weight, parent.k_norm.weight)
    if index == 0:
        for raw, weight, actual in zip(actual_mid, gains_mid, (parent.q_norm, parent.k_norm), strict=True):
            if not torch.equal(normalized(raw, weight, eps).view(torch.int16), actual(raw).view(torch.int16)):
                raise ValueError("Replay must exactly implement native BF16 gain arithmetic")
    scores = {"half": attention_scores(*actual_mid, gains_mid, eps, trig, heads)}
    for role in ("code", "math31", "joint", "shuffle"):
        source = checkpoints[role]
        gains = tuple(source.tensor(k).to(inputs.device) for k in names)
        qk = (tuple(torch.nn.functional.linear(inputs, source.tensor(k).to(inputs.device))
                    for k in projections) if role in ("code", "math31") else actual_mid)
        scores[role] = attention_scores(*qk, gains, eps, trig, heads)
    causal = torch.ones((WIDTH, WIDTH), dtype=torch.bool, device=inputs.device).tril()
    code, math_score = scores["code"], scores["math31"]
    average = .5 * (code + math_score)
    target_log = torch.logaddexp(
        code.masked_fill(~causal, -torch.inf).log_softmax(-1),
        math_score.masked_fill(~causal, -torch.inf).log_softmax(-1),
    ) - math.log(2.0)
    prob = target_log.exp()
    metrics = {}
    for role in ("half", "joint", "shuffle"):
        gap = (scores[role] - average)[..., causal]
        log_probability = scores[role].masked_fill(~causal, -torch.inf).log_softmax(-1)
        dist = (target_log - log_probability).masked_fill(~causal, 0.)
        per_query = (prob * dist).sum(-1)
        metrics[role] = {
            "squared_scores": gap.square().sum((1, 2)).tolist(),
            "score_entries_per_doc": gap.shape[1] * gap.shape[2],
            "attention_kl": per_query.sum((1, 2)).tolist(),
            "attention_rows_per_doc": per_query.shape[1] * per_query.shape[2],
        }
    return metrics


def gain_only_bound(model, checkpoints, heads, device):
    result = []
    for index, layer in enumerate(model.model.layers):
        path = f"model.layers.{index}.self_attn."
        sources = [checkpoints[r] for r in ("code", "math31")]
        live = layer.self_attn
        base_gains = algebra.paired_gains(live.q_norm.weight, live.k_norm.weight, heads)
        base_rows = tuple(algebra.paired_rows(m.weight, heads) for m in (live.q_proj, live.k_proj))
        weights = (path + "q_proj.weight", path + "k_proj.weight")
        gains = (path + "q_norm.weight", path + "k_norm.weight")
        teacher_rows = tuple(tuple(algebra.paired_rows(m.tensor(k).to(device), heads) for k in weights)
                             for m in sources)
        teacher_gains = tuple(algebra.paired_gains(*(m.tensor(k).to(device) for k in gains), heads)
                              for m in sources)
        metric, d, cost = algebra.objective(base_gains, teacher_gains, base_rows, teacher_rows)
        alternate, tied = algebra.tie_alternatives(*teacher_gains, base_gains)
        chosen = algebra.select_ties(base_gains, alternate, metric, d)
        joint_cost = (cost + algebra.loss_change(chosen, base_gains, metric, d)).clamp_min(0)
        chol, info = torch.linalg.cholesky_ex(metric)
        good = info.eq(0)
        free_improvement = cost.clone()
        descent = torch.cholesky_solve(d[good, :, None], chol[good]).squeeze(-1)
        free_improvement[good] = (d[good] * descent).sum(-1)
        free_improvement = torch.minimum(free_improvement.clamp_min(0), cost)
        report = {"layer": index, "failed_positive_definite": int((~good).sum())}
        for label, mask in (("all", torch.ones_like(good)), ("ties", tied.any(-1))):
            report[label] = {"planes": int(mask.sum()), "midpoint_loss": float(cost[mask].sum()),
                             "joint_loss": float(joint_cost[mask].sum()),
                             "free_coefficient_improvement": float(free_improvement[mask].sum())}
        result.append(report)
    return result


@torch.inference_mode()
def run(gpu):
    plan, frozen = freeze()
    if OUT.exists():
        verify(LOCK, READ(OUT)["protocol_sha256"])
        return
    completed = READ(experiment.CALCULATION)
    source = plan["models"] | completed["models"]
    with (experiment.WORK.parent / f"cuda{gpu}.lease").open("a") as lease, ExitStack() as stack:
        fcntl.flock(lease, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        mid = plan["models"]["half"]
        for leaf, digest in mid["shards"].items():
            verify(Path(mid["path"]) / leaf, digest)
        model = experiment.panel.BASE.common.load_model(Path(mid["path"]), device)
        checkpoints = {r: experiment.writer.source.reference.Checkpoint(stack, source[r])
                       for r in ("code", "math31", "joint", "shuffle")}
        result = {}
        for d, documents in frozen["documents"].items():
            inputs, rope = capture(model, documents, device)
            layers = [layer_metrics(model, i, inputs[i], rope, checkpoints, plan["heads"])
                      for i in range(plan["layers"])]
            summary = {}
            for role in ("half", "joint", "shuffle"):
                rows = [layer[role] for layer in layers]
                squared = sum(sum(r["squared_scores"]) for r in rows)
                kl = sum(sum(r["attention_kl"]) for r in rows)
                summary[role] = {
                    "score_mse": squared / (len(documents) * sum(r["score_entries_per_doc"] for r in rows)),
                    "attention_kl": kl / (len(documents) * sum(r["attention_rows_per_doc"] for r in rows)),
                }
            result[d] = {"summary": summary, "layers": layers}
            print(d, summary, flush=True)
        bound = gain_only_bound(model, checkpoints, plan["heads"], device)
    write_json(OUT, {"protocol_sha256": sha(LOCK), "results": result, "gain_only_proxy_bound": bound})


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--gpu", type=int, default=0)
    run(command.parse_args().gpu)
