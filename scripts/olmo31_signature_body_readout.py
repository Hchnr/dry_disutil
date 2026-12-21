"""Analytic, guarded LM-head writeback of verified program body paths."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.ffn_margin_floor import margin_floor_update
from drydistill.ffn_pair_guard import projected_grams
from scripts import fit_olmo31_opening_readout as opening
from scripts import olmo31_signature_body_writeback as body
from scripts.ifeval_run import sha, verify, write_json

REPORT = body.REPORT / "readout"
WORK = body.WORK / "readout"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
CORE = body.core
READ = body.READ
KEY = "lm_head.weight"


def freeze():
    previous = body.freeze()
    files = (Path(__file__), body.LOCK, body.CASES, CORE.full.LOCK)
    p = {"pins": {str(q): sha(q) for q in files}, "source": previous["source"],
         "parameters": previous["parameters"], "broad_guards": previous["broad_guards"],
         "admission": previous["admission_reached"], "rounds": 7, "margin": .125, "broad_rms": .001,
         "maximum_guard_changes": previous["allowed_protection_changes"],
         "scope": "Only rows for actual development target tokens can change. Fit the autonomous code "
                  "prefix margins against measured competitors while preserving the existing signature "
                  "and arithmetic decisions. Reproject against the same unlabeled activation guard."}
    if LOCK.exists() and READ(LOCK) != p:
        raise ValueError("The readout protocol changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(LOCK, p)
    return p


def normalized_rows(net, records, supplied):
    layer = net.model.layers[-1]
    h = []
    for start in range(0, len(records), 8):
        batch = records[start:start+8]
        pad = (0, 0, 0, 8-len(batch))
        skip = F.pad(torch.stack([q["skip"] for q in batch]), pad)
        if supplied:
            branch = F.pad(torch.stack([q["raw"] for q in batch]), pad)
        else:
            features = F.pad(torch.stack([q["features"] for q in batch]), pad)
            branch = layer.mlp.down_proj(features)
        h.append(net.model.norm(skip+layer.post_feedforward_layernorm(branch))[:len(batch)])
    return torch.cat(h)


def linear_b8(h, weights):
    return torch.cat([F.linear(F.pad(x, (0, 0, 0, 8-len(x))), weights).float()[:len(x)]
                      for x in h.split(8)])


def challenge(scores, vocab_rows, desired, n_source, margin, original):
    rivals = scores.clone()
    rivals.scatter_(1, desired[:, None], -float("inf"))
    edited = set(vocab_rows)
    pairs = {}
    for i, token in enumerate(desired.tolist()):
        if i < n_source or token in edited:
            other = int(rivals[i].argmax())
        else:
            subset = rivals[i, vocab_rows]
            other = vocab_rows[int(subset.argmax())]
        if token not in edited and other not in edited:
            continue
        floor = margin if i < n_source else min(margin, float(original[i, token]-original[i, other]))
        pairs[i, other] = floor
    return pairs


def update(h, broad, desired, editable, base, current, logits, pairs):
    device = h.device
    pos = {token: i for i, token in enumerate(editable)}
    x = torch.stack([h[i] for i, _ in pairs])
    signs = torch.zeros((len(pairs), len(editable)), device=device)
    bounds = []
    change = current.float()-base.float()
    for j, ((i, rival), floor) in enumerate(pairs.items()):
        token = int(desired[i])
        if token in pos:
            signs[j, pos[token]] = 1.
        if rival in pos:
            signs[j, pos[rival]] = -1.
        offset = (signs[j] @ change) @ x[j].float()
        bounds.append(floor-(logits[i, token]-logits[i, rival])+offset)
    normed, projected, norms = projected_grams(x, broad, 1e-5)
    return margin_floor_update(normed, projected, norms, signs, torch.stack(bounds), 1e-4)


@torch.inference_mode()
def construct(p, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    spec = p["source"]
    root = Path(spec["path"])
    cases = READ(body.CASES)
    writer = CORE.prior.replay.old.linear.controls.writer
    with ExitStack() as stack:
        bank = CORE.Checkpoint(stack, spec)
        model = CORE.old.OLD.BASE.common.load_model(root, device)
        raw = CORE.collect(model, cases)
        parent = CORE.full.freeze()
        guarded = CORE.full.capture(model, parent, CORE.full.panels(parent))["fit"]
        h = torch.cat((normalized_rows(model, raw, True), normalized_rows(model, guarded, False)))
        desired = torch.tensor([q["token"] for q in raw]+[q["next"] for q in guarded], device=device)
        broad = opening.guard_text(model, p["broad_guards"])
        head = model.lm_head.weight
        original = linear_b8(h, head)
        denominator = F.linear(broad, head).float().norm()
        selected = sorted({q["token"] for q in raw if q["in_window"]})
        base = bank.tensor(KEY)[selected].to(device)
        current = base
        logits = original
        pairs = challenge(original, selected, desired, len(raw), p["margin"], original)
        iterations, best = [], None
        indices = torch.tensor(selected, device=device)
        for step in range(p["rounds"]):
            patch_rows, active = update(h, broad, desired, selected, base, current, logits, pairs)
            current = (base.float()+patch_rows).to(base.dtype)
            head.index_copy_(0, indices, current)
            logits = linear_b8(h, head)
            differences = F.linear(broad.float(), current.float()-base.float()).norm()
            rms = float(differences/denominator)
            failures = CORE.replay_first_failure(model, cases)
            count = sum(q is None for q in failures.values())
            n_changed = int((logits[len(raw):].argmax(-1) != desired[len(raw):]).sum())
            info = {"iteration": step, "prefixes": count, "blocked": failures, "negative_changes": n_changed,
                    "broad_relative_logit_rms": rms, "binding": active, "constraints": len(pairs),
                    "squared_dose": CORE.prior.dose(base, current)}
            iterations.append(info)
            print(info, flush=True)
            valid = n_changed <= p["maximum_guard_changes"] and rms <= p["allowed_full_logit_rms"]
            if valid and count >= p["admission"]:
                if best is None or count > best[0]["prefixes"]:
                    best = (info, current)
                if count == len(cases):
                    break
            new = challenge(logits, selected, desired, len(raw), p["margin"], original)
            pairs.update(new)
        output = None
        if best:
            positive = best[1]
            dose = best[0]["squared_dose"]
            opposite, _ = CORE.prior.reverse_match(base, positive.float()-base.float(), dose, 1.)
            if abs(CORE.prior.dose(base, opposite)/dose-1.) > .0025:
                raise ValueError("Opposite readout missed its physical dose")
            output = {}
            with patch.object(writer, "WORK", WORK):
                for mode, value in (("writeback", positive), ("reverse", opposite)):
                    head.index_copy_(0, indices, value)
                    output[mode] = writer.write_model(
                        bank, {KEY: head.cpu().contiguous()}, root, mode, p["parameters"]
                    )
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "checkpoints": output, "rounds": iterations,
                       "editable_rows": selected, "protected": len(guarded)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=1)
    args = cli.parse_args()
    p = freeze()
    with (CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        dev = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        construct(p, dev)
