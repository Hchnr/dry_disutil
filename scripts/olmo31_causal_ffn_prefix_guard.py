"""Protect early native decisions when fitting a causal FFN edit."""

import argparse
import fcntl
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.rms_pair_rows import last_pair_on_rows
from scripts import audit_olmo31_final_ffn_ray as ray
from scripts import olmo31_causal_ffn_pair_rows as previous
from scripts import olmo31_causal_ffn_pair_writeback as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = previous.REPORT / "prefix_guard"
WORK = previous.WORK / "prefix_guard"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
REPLAY = prior.replay
OLD = REPLAY.old
READ = prior.READ
EARLY = 4
FIT_PREFIX = 8


def freeze():
    original = previous.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    build = READ(previous.BUILD)
    verify(previous.LOCK, build["protocol_sha256"])
    release = READ(previous.REPORT / "evaluation.json")
    verify(previous.BUILD, release["construction_sha256"])
    unseen = READ(OLD.CASES)
    target_ids = {qid for _, qid in original["target_rows"]}
    sets = {"fit": {}, "monitor": {}}
    for kind, group, count in (("math", "math_canonical", 8), ("code", "code_completion", 4)):
        ids = [q["id"] for q in unseen[group] if prior.fold_id(q["id"]) != 0 and q["id"] not in target_ids]
        ids.sort(key=lambda qid: OLD.order(f"native-prefix-guard-v1/{kind}", qid))
        if len(ids) < 2 * count:
            raise ValueError("Not enough disjoint development prompts")
        sets["fit"][kind] = ids[:count]
        sets["monitor"][kind] = ids[count:2 * count]
    keys = (Path(__file__), previous.LOCK, previous.BUILD, previous.REPORT / "evaluation.json", OLD.CASES)
    plan = original | {
        "pins": {str(path): sha(path) for path in keys},
        "guard_sets": sets, "early_positions": EARLY, "fit_prefix_positions": FIT_PREFIX,
        "rows": build["selected"]["rows"], "steps": [.875, 1., 1.03125, 1.0625],
        "scope": "Keep the parent axes, target actions, broad guard, size and weight limit. Fit extra native "
                 "guards at generated positions 0 through 3 on 12 disjoint development questions with both "
                 "formats, and the first eight decisions (or fewer up to the pivot) of fit paths. No evaluation "
                 "question enters the fit. Monitor a disjoint equal-size development set, without choosing "
                 "scales on it. In physical BF16, the extra guard may change at most one top1 decision while "
                 "at least eight targets flip; use the original broad RMS and physical dose thresholds.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def source_trace(group):
    receipt = READ(OLD.REPORT / f"math31_{group}.json")
    verify(OLD.LOCK, receipt["protocol_sha256"])
    path = Path(receipt["raw"])
    verify(path, receipt["raw_sha256"])
    return {r["id"]: r["tokens"] for r in READ(path)["rows"]}


@torch.inference_mode()
def capture(net, plan, panels):
    originals = READ(OLD.CASES)
    configs = REPLAY.freeze()
    states = {}
    stored = defaultdict(list)
    layer = net.model.layers[-1]
    with ExitStack() as hooks:
        hooks.enter_context(layer.mlp.register_forward_pre_hook(ray.capture_arguments(states, "skip")))
        hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(ray.capture_arguments(states, "features")))
        hooks.enter_context(decoder_layer_rope())
        for group, cases in originals.items():
            trace = source_trace(group)
            requested = panels[group]
            size = configs["batch"]
            max_prompt = (max(len(q["input_ids"]) for q in cases) + 63) // 64 * 64
            context = (max_prompt + configs["limits"][group] + 127) // 128 * 128
            decoder = FixedShapeDecoder(net, batch=size, context=context, physical_batch=size, max_prompt=max_prompt)
            graph = states.copy()
            groups = defaultdict(list)
            for q in cases:
                key = q["id"]
                if key in requested:
                    role, limit = requested[key]
                    tokens = trace[key]
                    groups[(len(q["input_ids"]) + 63) // 64].append((q, role, min(limit, len(tokens)), tokens))
            for bucket in groups.values():
                for begin in range(0, len(bucket), size):
                    batch = bucket[begin:begin + size]
                    inputs = [q["input_ids"] for q, _, _, _ in batch]
                    lengths = [len(ids) for ids in inputs]
                    rows = [n - 1 for n in lengths]
                    scores = decoder.prefill(inputs, list(range(len(batch))))
                    activations = states.copy()
                    pad = [0] * (size - len(batch))
                    for t in range(max(row[2] for row in batch)):
                        winners = scores.argmax(-1).tolist()
                        for i, (q, role, limit, tokens) in enumerate(batch):
                            if t < limit:
                                if winners[i] != tokens[t]:
                                    raise ValueError(f"Anchor top1 mismatch in {group} at generated step {t}")
                                scores_i = scores[i].float()
                                gap = scores_i.topk(2).values
                                stored[role].append({
                                    "group": group, "id": q["id"], "step": t, "next": tokens[t],
                                    "gap": (gap[0] - gap[1]).item(),
                                    "features": activations["features"][i, rows[i]].clone(),
                                    "skip": activations["skip"][i, rows[i]].clone(),
                                })
                        if t + 1 == max(row[2] for row in batch):
                            break
                        moves = [tokens[t] if t + 1 < limit else 0 for _, _, limit, tokens in batch]
                        cursor = [n + t if t + 1 < trial[2] else 0 for n, trial in zip(lengths, batch, strict=True)]
                        decoder.step(moves + pad, cursor + pad)
                        scores, activations = decoder.decode_logits, graph
                        rows = [0] * len(batch)
            del decoder
    return stored


def targets(plan, device):
    bank = torch.load(ray.WORK / "targets.pt", map_location=device, weights_only=True)
    index = {(g, row["id"]): row for g, rows in bank.items() for row in rows}
    return [index[tuple(pair)] for pair in plan["target_rows"]]


def panels(plan):
    forks = {(g, q["case"]["id"]): q["pivot"] for g, qs in READ(REPLAY.ROWS).items() for q in qs}
    selected = {}
    for group in READ(OLD.CASES):
        split = "math" if group.startswith("math") else "code"
        chosen = {
            qid: (role, plan["early_positions"])
            for role, ids in plan["guard_sets"].items() for qid in ids[split]
        }
        for g, qid in plan["target_rows"]:
            if g == group and forks[g, qid]:
                chosen[qid] = ("fit", min(plan["fit_prefix_positions"], forks[g, qid]))
        selected[group] = chosen
    return selected


def score_states(net, weight, states):
    width = 8
    winner, gaps, lost = 0, [], []
    for start in range(0, len(states), width):
        subset = states[start:start + width]
        features, skip = (torch.stack([row[key] for row in subset]) for key in ("features", "skip"))
        pad = width - len(subset)
        raw = F.linear(F.pad(features, (0, 0, 0, pad)), weight)
        block = net.model.layers[-1]
        output = net.lm_head(net.model.norm(F.pad(skip, (0, 0, 0, pad)) + block.post_feedforward_layernorm(raw)))
        expected = torch.tensor([row["next"] for row in subset], device=weight.device)
        live = output[:len(subset)].float()
        best = live.argmax(-1)
        winner += int((best == expected).sum())
        pos = torch.arange(len(subset), device=weight.device)
        actual = live[pos, expected]
        live[pos, expected] = -torch.inf
        gap = (actual - live.max(-1).values).tolist()
        gaps.extend(gap)
        lost.extend({"group": row["group"], "id": row["id"], "step": row["step"], "expected_margin": row["gap"],
                     "actual_margin": value} for row, value, same in zip(subset, gap, (best == expected).tolist(), strict=True)
                    if not same)
    return {"unchanged": winner, "total": len(states), "losses": lost,
            "min_margin": min(gaps), "mean_absolute_margin_shift": sum(
                abs(s["gap"] - m) for s, m in zip(states, gaps, strict=True)) / len(gaps)}


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    original = plan["recipient"]
    root = Path(original["path"])
    compared = READ(previous.BUILD)["checkpoints"]["writeback"]["model"]
    with ExitStack() as stack:
        source = Checkpoint(stack, original)
        modified = Checkpoint(stack, compared)
        net = OLD.BASE.common.load_model(root, device)
        layer = net.model.layers[-1]
        post, gain = layer.post_feedforward_layernorm, net.model.norm.weight
        states = capture(net, plan, panels(plan))
        train = targets(plan, device)
        axes = torch.tensor(plan["rows"], device=device)
        base = source.tensor(prior.KEY).to(device)
        previous_weight = modified.tensor(prior.KEY).to(device)
        broad = prior.old_guard.linear.activations(net, plan["guards"])[31][1].flatten(0, 1)
        broad_out = F.linear(broad, base).float()
        protect = torch.stack([x["features"] for x in states["fit"]])
        trained = torch.stack([x["features"] for x in train])
        desired = []
        for row in train:
            head = net.lm_head.weight
            pair = head[row["donor_action"]].float() - head[row["recipient_action"]].float()
            raw = row["original"]
            new = last_pair_on_rows(row["skip"], raw, post.weight, gain, pair, post.variance_epsilon, .25, axes)
            if new is None:
                raise ValueError("Frozen action is infeasible on the established rows")
            desired.append(new.float() - raw.float())
        fit = torch.stack(desired)
        delta = prior.fit_update(trained, fit, torch.cat((broad, protect)), plan["guard_ridge_relative"],
                                 plan["fit_ridge_relative"])
        norm = base.double().norm().item()
        references = {r: {panel: score_states(net, weight, rows) for panel, rows in states.items()}
                      for r, weight in (("anchor", base), ("previous", previous_weight))}
        attempts, choice, models = [], None, None
        for scale in plan["steps"]:
            weight = base.clone()
            weight[axes] = (base[axes].float() + scale * delta[axes]).to(base.dtype)
            energy = prior.dose(base, weight)
            dose = energy ** .5 / norm
            local = prior.preflight(net, weight, train, broad, broad_out)
            early = score_states(net, weight, states["fit"])
            attempts.append({"scale": scale, "relative_frobenius": dose, "preflight": local, "early": early})
            print("preflight", scale, dose, local["top1"], local["guard_relative_rms"],
                  early["unchanged"], early["total"], flush=True)
            if (local["top1"] >= 8 and local["guard_relative_rms"] <= .001 and dose <= .004
                    and early["total"] - early["unchanged"] <= 1):
                choice = (scale, energy, weight)
                break
        if choice is not None:
            scale, energy, positive = choice
            opposite, reverse_scale = prior.reverse_match(base, delta, energy, scale)
            outside = torch.ones(len(base), dtype=torch.bool, device=device)
            outside[axes] = False
            opposite[outside] = base[outside]
            negative_energy = prior.dose(base, opposite)
            if abs(negative_energy / energy - 1.) > .0025:
                raise ValueError("Physical dose differs from the matched reverse")
            models = {}
            with patch.object(prior.replay.old.linear.controls.writer, "WORK", WORK):
                for name, weight, multiplier in (("writeback", positive, scale), ("reverse", opposite, -reverse_scale)):
                    models[name] = {
                        "model": prior.replay.old.linear.controls.writer.write_model(
                            source, {prior.KEY: weight.cpu().contiguous()}, root, name, plan["parameters"]),
                        "preflight": prior.preflight(net, weight, train, broad, broad_out),
                        "physical_displacement_square": prior.dose(base, weight),
                        "scale": multiplier,
                        "native_decisions": {p: score_states(net, weight, rows) for p, rows in states.items()},
                    }
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "checkpoints": models, "reference_decisions": references,
                       "attempts": attempts, "guard_positions": len(broad), "fit_actions": len(train)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actions", nargs="+", choices=("freeze", "construct", "anchor", "writeback", "reverse", "report"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    p = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        elif action == "report":
            with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                prior.report(p)
        else:
            with (OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                if action == "construct":
                    construct(p, device)
                else:
                    with patch.multiple(prior, LOCK=LOCK, BUILD=BUILD, WORK=WORK, REPORT=REPORT):
                        prior.run_model(p, action, device)
