"""Select pre-existing Q/K plane proposals using a small measured input covariance."""

import argparse
import fcntl
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from scripts import audit_olmo31_joint_gain_response as native
from scripts import olmo31_joint_gain_rounding as controls
from scripts import olmo31_rope_rank_reconstruction as proposals
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = controls.REPORT / "activation_selected"
WORK = controls.WORK / "activation_selected"
LOCK, BUILD = REPORT / "protocol.json", REPORT / "construction.json"
TRAIN = Path("data/eval/wiki_train.jsonl")
ROLE = "activation_selected"
READ = controls.READ


def freeze():
    plan = controls.freeze()
    if LOCK.exists():
        frozen = READ(LOCK)
        for name, digest in frozen["pins"].items():
            verify(Path(name), digest)
        return frozen
    choices = READ(proposals.CALC)
    verify(proposals.LOCK, choices["protocol_sha256"])
    if not choices["exported"]:
        raise ValueError("The weight-only plane reconstruction did not qualify")
    path = Path(plan["models"]["half"]["path"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    with TRAIN.open() as handle:
        rows = sorted((json.loads(line) for line in handle), key=lambda x:
                      hashlib.sha256(f"empirical-phase-oracle-v1/{x['id']}".encode()).digest())
    documents = []
    for row in rows:
        ids = tok.encode(row["text"], add_special_tokens=False).ids
        if len(ids) >= native.WIDTH:
            documents.append({"id": row["id"], "ids": ids[:native.WIDTH]})
        if len(documents) == 12:
            break
    if len(documents) != 12:
        raise ValueError("Insufficient independent unlabeled train paragraphs")
    files = (Path(__file__), TRAIN, controls.LOCK, proposals.LOCK, proposals.CALC,
             Path(native.__file__), controls.panel.CASES)
    frozen = plan | {
        "pins": {str(p): sha(p) for p in files},
        "calibration": documents,
        "models": plan["models"] | choices["models"],
        "scope": "At the exact midpoint hidden inputs of twelve unlabeled WikiText-2 TRAIN prefixes, "
                 "select from two pre-existing zero-data BF16 tensors, either the midpoint plane or "
                 "the rank-one plane's two Q and two K projection rows and gains together. "
                 "Use the measured full-head causal score error against the complete teacher mean. "
                 "Greedy acceptance must reduce both six-document score errors under the fixed "
                 "midpoint RMS denominator. Require nonincreasing reconstructed per-layer score "
                 "error on both halves when the actual selected model's changing denominator is "
                 "recomputed. No task labels or held prompts enter selection.",
        "calibration_positions": 12 * native.WIDTH,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, frozen)
    return frozen


def rotaries(q, k, trig, heads, eps, gains, variance=None):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    actual = tuple(x.float().square().mean(-1, keepdim=True) for x in (q, k))
    variance = variance if variance is not None else actual
    q, k = ((g * (x.float() * torch.rsqrt(v + eps))).to(x.dtype).view(shape)
            for x, g, v in zip((q, k), gains, variance, strict=True))
    q, k = apply_rotary_pos_emb(q, k, *trig, unsqueeze_dim=2)
    return (q.transpose(1, 2).float(), k.transpose(1, 2).float()), actual


def head_scores(pair):
    q, k = pair
    return (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])


def phase_scores(pair, visible):
    q, k = pair
    width = q.shape[-1]
    dtype = q.dtype
    b, h, n, _ = q.shape
    q, k = (x.reshape(b, h, n, 2, width // 2) for x in (q, k))
    # Six short prefixes fit all per-plane causal score contributions in memory.
    scores = 0.
    for half in (0, 1):
        qpart, kpart = q[:, :, :, half], k[:, :, :, half]
        scores = scores + torch.einsum("bhxp,bhyp->bhpxy", qpart, kpart).to(dtype)
    return scores[..., visible] / math.sqrt(width)


def select(baseline, target, choices, visible):
    terms = []
    for ix in (slice(0, 6), slice(6, 12)):
        before = tuple(z[ix] for z in baseline)
        after = tuple(z[ix] for z in choices)
        delta = phase_scores(after, visible) - phase_scores(before, visible)
        size = delta.shape[1:3]
        designs = delta.permute(1, 2, 0, 3).reshape(*size, -1)
        residual = (head_scores(before) - target[ix])[..., visible]
        residual = residual.transpose(0, 1).reshape(size[0], -1)
        gram = designs @ designs.transpose(-1, -2)
        linear = 2 * (designs @ residual[..., None]).squeeze(-1) + gram.diagonal(dim1=-2, dim2=-1)
        terms.append((gram, linear))
    accepted = torch.zeros_like(terms[0][1], dtype=torch.bool)
    heads = torch.arange(len(accepted), device=accepted.device)
    grad0, grad1 = (linear.clone() for _, linear in terms)
    for _ in range(accepted.shape[1]):
        valid = (~accepted) & (grad0 < -1e-12) & (grad1 < -1e-12)
        score = (grad0 + grad1).masked_fill(~valid, torch.inf)
        ix = score.argmin(-1)
        moved = valid[heads, ix]
        if not moved.any():
            break
        accepted[heads[moved], ix[moved]] = True
        grad0 += 2 * terms[0][0][heads, :, ix] * moved[:, None]
        grad1 += 2 * terms[1][0][heads, :, ix] * moved[:, None]
    return accepted


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    with ExitStack() as stack:
        sources = {role: Checkpoint(stack, plan["models"][role])
                   for role in ("half", "code", "math31", "rank_one")}
        root = Path(plan["models"]["half"]["path"])
        midpoint = controls.panel.BASE.common.load_model(root, device)
        inputs, ropetable = native.capture(midpoint, plan["calibration"], device)
        updates = {}
        records = []
        visible = torch.ones((native.WIDTH, native.WIDTH), dtype=torch.bool, device=device).tril()
        for index, layer in enumerate(midpoint.model.layers):
            x = inputs[index]
            attn = layer.self_attn
            trig = ropetable[1] if attn.attention_type == "sliding_attention" and ropetable[1] is not None else ropetable[0]
            trig = tuple(t[:, :native.WIDTH] for t in trig)
            prefix = f"model.layers.{index}.self_attn."
            weights = tuple(prefix + f"{r}_proj.weight" for r in ("q", "k"))
            gains = tuple(prefix + f"{r}_norm.weight" for r in ("q", "k"))
            weights_by_role = {role: tuple(source.tensor(k).to(device) for k in weights)
                               for role, source in sources.items()}
            gains_by_role = {role: tuple(source.tensor(k).to(device) for k in gains)
                             for role, source in sources.items()}
            logits, base_variance = {}, None
            for role in ("half", "code", "math31", "rank_one"):
                q, k = (torch.nn.functional.linear(x, t) for t in weights_by_role[role])
                prior = base_variance if role == "rank_one" else None
                logits[role], variance = rotaries(q, k, trig, plan["heads"], attn.q_norm.variance_epsilon,
                                                  gains_by_role[role], prior)
                if role == "half":
                    base_variance = variance
            target = (head_scores(logits["code"]) + head_scores(logits["math31"])) / 2
            chosen = select(logits["half"], target, logits["rank_one"], visible)
            row_mask = torch.cat((chosen, chosen), dim=-1).flatten()
            proposed, proposed_g = [
                tuple(torch.where(row_mask.reshape(-1, *((1,) * (a.ndim - 1))), b, a)
                      for a, b in zip(source["half"], source["rank_one"], strict=True))
                for source in (weights_by_role, gains_by_role)
            ]
            qa, ka = (torch.nn.functional.linear(x, t) for t in proposed)
            measured, _ = rotaries(qa, ka, trig, plan["heads"], attn.q_norm.variance_epsilon, proposed_g)
            before = (head_scores(logits["half"]) - target)[..., visible].double().square().reshape(2, -1).sum(1)
            after = (head_scores(measured) - target)[..., visible].double().square().reshape(2, -1).sum(1)
            accepted = bool((after <= before).all()) and bool(chosen.any())
            if accepted:
                updates.update({key: t.contiguous().cpu()
                                for key, t in zip((*weights, *gains), (*proposed, *proposed_g), strict=True)})
            row = {"layer": index, "proposed_planes": int(chosen.sum()),
                   "accepted_planes": int(chosen.sum()) if accepted else 0,
                   "before": before.tolist(), "after": after.tolist() if accepted else before.tolist()}
            records.append(row)
            print(row, flush=True)
        if not updates:
            raise ValueError("No empirically feasible candidate was selected")
        with patch.object(controls.writer, "WORK", WORK):
            artifact = controls.writer.write_model(sources["half"], updates, root, ROLE, plan["parameters"])
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "models": {ROLE: artifact},
                       "layers": records, "training_positions": plan["calibration_positions"],
                       "selected_planes": sum(r["accepted_planes"] for r in records)})


def summarize(plan):
    rng = np.random.default_rng(plan["seed"])
    stats, point, bootstrap = {}, 0., 0.
    for d, cases in READ(controls.panel.CASES).items():
        refs = [READ(controls.receipt_path("half", d)), READ(REPORT / f"{ROLE}_{d}_completion.json")]
        for expected, receipt in zip((controls.LOCK, LOCK), refs, strict=True):
            verify(expected, receipt["protocol_sha256"])
            verify(Path(receipt["raw_path"]), receipt["raw_sha256"])
        order = [q["id"] for q in cases]
        rows = [{r["id"]: r for r in READ(x["raw_path"])["rows"]} for x in refs]
        if any(set(x) != set(order) for x in rows):
            raise ValueError("Cohort changed across empirical and frozen controls")
        before, after = (np.array([x[i]["strict"] for i in order], dtype=int) for x in rows)
        delta = after - before
        draws = rng.integers(0, len(order), (plan["draws"], len(order)))
        bootstrap += 50 * delta[draws].mean(1)
        point += 50 * delta.mean()
        stats[d] = {"half": int(before.sum()), ROLE: int(after.sum()), "n": len(order)}
    result = {"protocol_sha256": sha(LOCK), "counts": stats, "macro_gain_pp": float(point),
              "paired_ci95_pp": np.quantile(bootstrap, [.025, .975]).tolist()}
    write_json(REPORT / "results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "run", "stats"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    if args.action == "stats":
        summarize(plan)
    elif args.action != "freeze":
        with (WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            if args.action == "construct":
                construct(plan, device)
            else:
                with patch.multiple(controls, REPORT=REPORT, LOCK=LOCK, WORK=WORK, CALCULATION=BUILD):
                    controls.generate(plan, ROLE, device)
