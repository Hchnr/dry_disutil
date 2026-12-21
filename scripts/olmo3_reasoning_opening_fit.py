"""Write one prompt-conditioned reasoning direction into two existing output rows."""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.functional import linear

from drydistill.olmo_decode import decoder_layer_rope
from scripts import olmo3_reasoning_opening_dev as dev
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = dev.REPORT, dev.WORK
LOCK = REPORT / "fit_protocol.json"
TARGET = "lm_head.weight"
STEPS = (1, 4, 16, 64, 192, 512, 1024)
SCALES = (.5, 1., 1.5, 2.)
ALEPH = .08


def freeze():
    dev.freeze()
    if LOCK.exists():
        p = dev.probe.fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        return p
    q = {"pins": {str(f): sha(f) for f in (Path(__file__), dev.LOCK, Path(dev.__file__),
                                             Path("src/drydistill/olmo_fixed_shape_decode.py"))},
         "scales": SCALES, "relative_two_row_dose_cap": .06, "minimum_fork_margin": .25,
         "minimum_held_guard_fraction": .98, "maximum_reverse_norm_error": .005,
         "soft_guard_ridge": ALEPH, "late_steps": STEPS, "target": TARGET,
         "rule": "The normalized hidden direction adds to Okay and subtracts from Answer. Adjust only these two "
                 "untied output rows. Exact linear protection on later Answer declarations of rescued arithmetic "
                 "paths plus starting old safe code. Soft protection uses all unadmitted authored openings, failed "
                 "or regressed openings and a fixed grid of later decisions. Fit counterfactual rescues that the "
                 "actual math teacher passes by solving a positive ridge margin system in the protected metric.",
         "release": "If the one-action gate passes, choose smallest physical scale reaching a positive 0.25 "
                    "margin over all vocabulary rivals at 75 percent of confirmed rescues and 98 percent guard "
                    "retention. Construct equal-physical-dose BF16 reverse; then check complete unassisted generation."}
    write_json(LOCK, q)
    return q


def admissible():
    p = dev.probe.fit_read(REPORT / "development_result.json")
    verify(dev.MATCH, p["match_sha256"])
    return p


class ReadoutTape:
    """Observe the input to the native complete-vocabulary output projection."""

    def __init__(self, model, p):
        self.capture = {}
        self.hook = model.lm_head.register_forward_pre_hook(self.record)
        self.decoder = dev.OpeningDecoder(model, p)
        self.cached = self.capture["hidden"]

    def record(self, _, args):
        self.capture["hidden"] = args[0]

    def prefill(self, rows):
        ids = [q["input_ids"] for q in rows]
        logits = self.decoder.prefill(ids, list(range(len(ids))))
        return self.capture["hidden"][:len(ids)].clone(), logits

    def step(self, tokens, lengths):
        self.decoder.step(tokens, lengths)
        return self.cached, self.decoder.decode_logits

    def close(self):
        self.hook.remove()


def collect(net, p, outcome):
    pos = {q["id"] for q in outcome["supported"]}
    torch_device = net.lm_head.weight.device
    x_pos, needs, positives, hard_x, soft_x = [], [], [], [], []
    statuses = {q["id"]: q for q in outcome["cases"]}
    all_cases = dev.probe.fit_read(dev.CASES)
    special = torch.tensor([dev.ANSWER, dev.REASON], device=torch_device, dtype=torch.long)
    with decoder_layer_rope():
        tape = ReadoutTape(net, p)
        try:
            for group in dev.chunks(all_cases, p["batch"]):
                h, values = tape.prefill(group)
                for i, q in enumerate(group):
                    score = values[i].float()
                    if q["id"] in pos:
                        if int(score.argmax()) != dev.ANSWER:
                            raise ValueError("A confirmed arithmetic rescue no longer starts with Answer")
                        answer, reason = score[special].tolist()
                        rival = next(float(score[j]) for j in score.topk(4).indices.tolist()
                                     if j not in (dev.ANSWER, dev.REASON))
                        x_pos.append(h[i].clone())
                        needs.append(max((answer - reason + .25) / 2, rival - reason + .25))
                        positives.append(q["id"])
                    elif q["id"] not in statuses or not statuses[q["id"]]["one_action"]:
                        soft_x.append(h[i].clone())
            forced_ref = dev.probe.fit_read(REPORT / "one_action_development.json")
            verify(forced_ref["path"], forced_ref["sha256"])
            outputs = {r["id"]: r["tokens"] for r in dev.probe.fit_read(forced_ref["path"])["rows"]}
            qualified = [q for q in all_cases if q["id"] in pos]
            for group in dev.chunks(qualified, p["batch"]):
                tape.prefill(group)
                seqs = [outputs[r["id"]] for r in group]
                lengths = [len(q["input_ids"]) for q in group]
                for t in range(1, max(map(len, seqs)) + 1):
                    tokens = [seq[t-1] if len(seq) >= t else 0 for seq in seqs]
                    slots = [n + t - 1 if len(seq) >= t else 0 for n,seq in zip(lengths, seqs, strict=True)]
                    pad = [0] * (p["batch"] - len(group))
                    h, _ = tape.step(tokens + pad, slots + pad)
                    for i, seq in enumerate(seqs):
                        if t < len(seq) and seq[t] == dev.ANSWER:
                            hard_x.append(h[i].clone())
                        elif t <= len(seq) and (t in STEPS or t == len(seq)):
                            soft_x.append(h[i].clone())
            development = dev.probe.fit_read(dev.probe.CASES)["guards"]["code"]
            guards = [r["case"] for r in development if len(r["case"]["input_ids"]) <= p["prompt_width"]]
            if len(guards) < 2:
                raise ValueError("Expected at least two short old safe code guard prompts")
            h, _ = tape.prefill(guards)
            hard_x.extend(h.unbind(0))
        finally:
            tape.close()
    return torch.stack(x_pos), torch.tensor(needs, dtype=torch.float64, device=torch_device), positives, hard_x, soft_x


def solve(x_pos, demands, hard_x, soft_x):
    positive = x_pos.double()
    exact = torch.stack(hard_x).double()
    approximate = torch.stack(soft_x).double()
    Q = torch.linalg.qr(exact.T, mode="reduced").Q
    pc = positive - (positive @ Q) @ Q.T
    X = approximate - (approximate @ Q) @ Q.T
    X /= approximate.norm(dim=1, keepdim=True)
    covariance = X @ X.T
    covariance.diagonal().add_(ALEPH)
    features = pc - torch.linalg.solve(covariance, X @ pc.T).T @ X
    gram = pc @ features.T
    d = gram.diagonal().clamp_min(1e-12).sqrt()
    weights = gram / d[:, None] / d[None, :]
    weights.diagonal().add_(.015)
    solved = torch.linalg.solve(weights, demands / d) / d
    edit = solved @ features
    return edit.float(), {"positive_rows": len(positive), "hard_rows": len(exact), "soft_rows": len(approximate),
                          "desired_row_changes": demands.tolist(), "projected_row_changes": (positive @ edit).tolist(),
                          "hard_residual_norm_fraction": float((edit @ Q).norm() / edit.norm())}


def rows_at(base, vector, scale):
    sign = vector * scale
    return (base.float() + torch.stack((sign, -sign))).bfloat16()


def norm_distance(rows, base):
    return float((rows.float() - base.float()).square().sum(dtype=torch.float64))


def matched_reverse(base, vector, scale, desired):
    lower, upper = 0., 2 * scale
    best, value = base, 0.
    for _ in range(21):
        candidate = (upper + lower) / 2
        trial = rows_at(base, vector, -candidate)
        energy = norm_distance(trial, base)
        if abs(energy - desired) < abs(value - desired):
            best, value = trial, energy
        if energy < desired:
            lower = candidate
        else:
            upper = candidate
    return best, value


def scores(head, x, target=None):
    winners, margins = [], []
    for group in dev.chunks(x, dev.BATCH):
        missing = dev.BATCH - len(group)
        padded = torch.cat((group, group.new_zeros((missing, group.shape[1]))), dim=0)
        z = linear(padded, head)[:len(group)]
        winners.append(z.argmax(-1))
        if target is not None:
            best, labels = z.topk(2, dim=-1)
            competitor = torch.where(labels[:, 0] == target, best[:, 1], best[:, 0])
            margins.append(z[:, target].float() - competitor.float())
    return torch.cat(winners), torch.cat(margins) if margins else None


def export(role, rows, parent, ids):
    source = Path(parent["path"])
    dest = WORK / role
    dest.mkdir(exist_ok=True)
    index = dev.probe.fit_read(source / "model.safetensors.index.json")["weight_map"]
    part = index[TARGET]
    for f in source.iterdir():
        if f.is_file() and f.name != part:
            shutil.copy2(f, dest / f.name)
    with safe_open(source / part, framework="pt", device="cpu") as shard:
        keys = shard.keys()
        tensors = {k: shard.get_tensor(k) for k in keys}
        target = tensors[TARGET].clone()
        target[ids] = rows.cpu()
        tensors[TARGET] = target
        pending = dest / f"{part}.pending"
        save_file(tensors, str(pending), metadata={"format": "pt"})
        with safe_open(pending, framework="pt", device="cpu") as reopened:
            if any(not torch.equal(reopened.get_tensor(k).view(torch.int16), v.view(torch.int16)) for k,v in tensors.items()):
                raise ValueError("Physical model does not match its verified edited layout")
        pending.replace(dest / part)
    shards = {f: sha(dest / f) for f in parent["shards"]}
    if any(shards[f] != parent["shards"][f] for f in shards if f != part):
        raise ValueError("A different physical tensor shard changed")
    return {"path": str(dest), "shards": shards}


@torch.inference_mode()
def construct(device):
    fit = freeze()
    outcome = admissible()
    if not outcome["passed"]:
        write_json(REPORT / "construction.json", {"fit_sha256": sha(LOCK), "ready": False,
                                                   "decision": "Repeated causal development gate did not pass."})
        return
    p = dev.freeze()
    parent = p["models"]["mixed"]
    net = dev.old.load(parent, device)
    head = net.lm_head.weight
    if head.data_ptr() == net.model.embed_tokens.weight.data_ptr():
        raise ValueError("The prompt-specific edit requires an untied LM head")
    x, target, positive_cases, hard_x, soft_x = collect(net, p, outcome)
    edit, geometry = solve(x, target, hard_x, soft_x)
    frozen_guard = torch.stack(hard_x + soft_x)
    ordinary, _ = scores(head, frozen_guard)
    ids = [dev.REASON, dev.ANSWER]
    source = head[ids].clone()
    size = float(source.float().norm())
    maximum = .99 * fit["relative_two_row_dose_cap"] * size / (2 ** .5 * float(edit.norm()))
    result = {"fit_sha256": sha(LOCK), "development_sha256": sha(REPORT / "development_result.json"),
              "ready": False, "geometry": geometry, "positive_cases": positive_cases, "trials": []}
    for scale in sorted({min(value, maximum) for value in fit["scales"]}):
        candidate = rows_at(source, edit, scale)
        energy = norm_distance(candidate, source)
        reverse, control = matched_reverse(source, edit, scale, energy)
        found = {}
        for role, rows in (("rank_one", candidate), ("reverse", reverse)):
            head[ids] = rows
            winners, margins = scores(head, x, dev.REASON)
            untouched, _ = scores(head, frozen_guard)
            found[role] = {"qualified": int(((winners == dev.REASON) & (margins >= fit["minimum_fork_margin"])).sum()),
                           "guard_retained": int(untouched.eq(ordinary).sum()), "margins": margins.tolist()}
        change = energy ** .5 / size
        kept = found["rank_one"]["guard_retained"]
        got = found["rank_one"]["qualified"]
        selected = (change <= fit["relative_two_row_dose_cap"] and abs(energy - control) <= energy * .005
                    and got >= .75 * len(x) and got > found["reverse"]["qualified"]
                    and kept >= fit["minimum_held_guard_fraction"] * len(frozen_guard))
        trial = {"scale": scale, "relative_two_row_dose": change, "candidate_squared_dose": energy,
                 "reverse_squared_dose": control, "guards": len(frozen_guard), "arms": found}
        result["trials"].append(trial)
        print(trial, flush=True)
        if selected:
            outputs = {"rank_one": export("rank_one", candidate, parent, ids),
                       "reverse": export("reverse", reverse, parent, ids)}
            result.update(ready=True, models=outputs)
            break
    write_json(REPORT / "construction.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "construct"))
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    else:
        construct(args.device)
