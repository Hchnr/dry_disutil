"""Analytic BF16 FFN writeback with guards added by actual prefix replay."""

import argparse
import fcntl
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from drydistill.ffn_margin_floor import margin_floor_update
from drydistill.ffn_pair_guard import local_pair_gradient, projected_grams
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.rms_pair_rows import shared_rows
from scripts import audit_olmo31_branch_composition as composition
from scripts import audit_olmo31_branch_composition_official as official_composition
from scripts import audit_olmo31_final_ffn_ray as ray
from scripts import olmo31_natural_code_weight_transfer as earlier
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

old, prior, full = earlier.old, earlier.prior, earlier.full
REPORT = composition.REPORT / "closed_loop_writeback"
WORK = earlier.WORK / "closed_loop_writeback"
LOCK = REPORT / "protocol.json"
CASES = WORK / "demonstrations.json"
BUILD = REPORT / "construction.json"


def freeze():
    base = earlier.freeze()
    role = composition.freeze()
    official_composition.freeze()
    if LOCK.exists():
        plan = old.READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    sources = ((composition.LOCK, composition.REPORT / "anchor_natural_role.json", composition.previous.CASES),
               (official_composition.LOCK, official_composition.REPORT / "anchor_code_completion.json",
                official_composition.WORK / "code_completion.json"))
    prototypes, files = [], [Path(__file__), earlier.LOCK]
    for lock, result, examples in sources:
        report = old.READ(result)
        verify(lock, report["protocol_sha256"])
        passed = report["tokens"]["8"]
        files.extend((lock, result, examples))
        for e in old.READ(examples):
            key = e["case"]["id"]
            if e["recipient"] != "anchor" or not passed.get(key):
                continue
            pivot = e["pivot"]
            prototypes.append({"case": e["case"], "prefix": e["native"]["code31"]["tokens"][:pivot+8],
                               "pivot": pivot, "width": e["width"], "context": e["context"], "cap": e["cap"],
                               "anchor_prefix": e["native"]["anchor"]["tokens"][:pivot]})
    if len(prototypes) != 9 or any(q["prefix"][:q["pivot"]] != q["anchor_prefix"] for q in prototypes):
        raise ValueError("Eight-token intervention development registry differs")
    disallowed = [q["case"]["id"].removeprefix("code_completion/") for q in prototypes
                  if q["case"]["id"].startswith("code_completion/")]
    if len(set(disallowed)) != 5 or len({q["case"]["id"] for q in prototypes}) != len(prototypes):
        raise ValueError("Unexpected official development exclusions")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    old.SAVE(CASES, prototypes)
    plan = {"pins": {str(path): sha(path) for path in files}, "source": base["source"],
            "parameters": base["parameters"], "broad_guards": base["guards"], "cases_sha256": sha(CASES),
            "stops": role["stops"], "allowed_relative_frobenius": .004, "allowed_guard_rms": .001,
            "allowed_protection_changes": 1, "axes": 512, "rounds": 7, "action_margin": .125,
            "admission_reached": 7, "official_development_exclusions": sorted(disallowed),
            "external_protocol_sha256": sha(official_composition.LOCK),
            "scope": "Use every verified eight-token path from the four authored development examples and five "
                     "retrospective official completions. Freeze their exclusions before solving. Fit the same "
                     "short teacher window for the initial arm and the closed-loop arm. At each round, the first "
                     "new wrong native action of each development trajectory creates a margin constraint on "
                     "that actual competitor. Fit the absolute update from original weights under the previous "
                     "physical budget, broad guard and early guard; no held prompts or outputs enter construction."}
    write_json(LOCK, plan)
    print("frozen", len(prototypes), sha(LOCK), flush=True)
    return plan


def by_shape(cases):
    buckets = defaultdict(list)
    for item in cases:
        buckets[(item["width"], item["context"], (len(item["case"]["input_ids"]) + 63)//64)].append(item)
    for shape, rows in buckets.items():
        for i in range(0, len(rows), 8):
            yield shape, rows[i:i+8]


def collect(net, cases):
    out = []
    live = {}
    block = net.model.layers[-1]
    with ExitStack() as stack:
        stack.enter_context(decoder_layer_rope())
        stack.enter_context(block.mlp.register_forward_pre_hook(ray.capture_arguments(live, "skip")))
        stack.enter_context(block.mlp.down_proj.register_forward_pre_hook(ray.capture_arguments(live, "features")))
        stack.enter_context(block.mlp.down_proj.register_forward_hook(ray.capture_output(live)))
        for (width, context, _), batch in by_shape(cases):
            dec = FixedShapeDecoder(net, batch=8, context=context, max_prompt=width, physical_batch=8)
            graph = live.copy()
            prompts = [q["case"]["input_ids"] for q in batch]
            lengths = [len(x) for x in prompts]
            pos = [x-1 for x in lengths]
            pad = [0]*(8-len(batch))
            logits = dec.prefill(prompts, list(range(len(batch))))
            state = live.copy()
            last = max(len(q["prefix"]) for q in batch) - 1
            for t in range(last+1):
                for j, q in enumerate(batch):
                    if t >= len(q["prefix"]):
                        continue
                    target = q["prefix"][t]
                    observed = logits[j].float()
                    top = int(observed.argmax())
                    if t < q["pivot"] and top != target:
                        raise ValueError(f"Original prefix mismatch: {q['case']['id']}/{t}")
                    if t == q["pivot"] and top == target:
                        raise ValueError(f"Original fork disappeared: {q['case']['id']}/{t}")
                    largest = observed.topk(3).indices.tolist()
                    challenger = next(k for k in largest if k != target)
                    out.append({k: state[k][j, pos[j]].clone() for k in ("skip", "features", "raw")}
                               | {"id": q["case"]["id"], "step": t, "token": target, "rival": challenger,
                                  "anchor_margin": float(observed[target]-observed[challenger]),
                                  "in_window": t >= q["pivot"]})
                if t < last:
                    active = [t+1 < len(q["prefix"]) for q in batch]
                    inputs = [q["prefix"][t] if a else 0 for q, a in zip(batch, active, strict=True)]
                    offsets = [n+t if a else 0 for n, a in zip(lengths, active, strict=True)]
                    dec.step(inputs + pad, offsets + pad)
                    logits, state, pos = dec.decode_logits, graph, [0]*len(batch)
            del dec
    return out


def replay_first_failure(net, cases):
    result = {}
    with decoder_layer_rope():
        for (width, context, _), batch in by_shape(cases):
            dec = FixedShapeDecoder(net, batch=8, context=context, max_prompt=width, physical_batch=8)
            prompts = [r["case"]["input_ids"] for r in batch]
            lengths = [len(x) for x in prompts]
            pad = [0]*(8-len(batch))
            logits = dec.prefill(prompts, list(range(len(batch))))
            step = 0
            pending = [True]*len(batch)
            while any(pending):
                native = logits.argmax(-1).tolist()
                for i, q in enumerate(batch):
                    if not pending[i]:
                        continue
                    if native[i] != q["prefix"][step]:
                        result[q["case"]["id"]] = {"step": step, "rival": native[i], "fork": q["pivot"]}
                        pending[i] = False
                    elif step+1 == len(q["prefix"]):
                        result[q["case"]["id"]] = None
                        pending[i] = False
                if any(pending):
                    moves = [native[j] if yes else 0 for j, yes in enumerate(pending)]
                    cursor = [n+step if yes else 0 for n, yes in zip(lengths, pending, strict=True)]
                    dec.step(moves + pad, cursor + pad)
                    logits = dec.decode_logits
                step += 1
            del dec
    return result


def constraints(states, guard, captured, action_margin):
    rows = {(q["id"], q["step"]): q for q in states}
    active = {(key, q["rival"]): action_margin for key, q in rows.items() if q["in_window"]}
    for i, q in enumerate(guard):
        key = ("early-guard", i)
        rows[key] = q | {"token": q["next"]}
        for j, rival in enumerate(captured["rivals"][i]):
            active[key, int(rival)] = min(action_margin, float(captured["margin"][i, j]))
    return rows, active


def head_probe(net, features, weight, skip):
    last = net.model.layers[-1].post_feedforward_layernorm
    final = net.model.norm
    down, logits = [], []
    for i in range(0, len(features), 8):
        batch = features[i:i+8]
        padding = (0, 0, 0, 8-len(batch))
        raw = F.linear(F.pad(batch, padding), weight)
        hidden = final(F.pad(skip[i:i+8], padding) + last(raw))
        down.append(raw[:len(batch)])
        logits.append(net.lm_head(hidden).float()[:len(batch)])
    return torch.cat(down), torch.cat(logits)


def early_challengers(net, rows):
    down = net.model.layers[-1].mlp.down_proj.weight
    x = torch.stack([q["features"] for q in rows])
    h = torch.stack([q["skip"] for q in rows])
    _, scores = head_probe(net, x, down, h)
    current = torch.tensor([q["next"] for q in rows], device=scores.device)
    winner = scores.gather(1, current[:, None])
    scores.scatter_(1, current[:, None], -float("inf"))
    rivals = scores.topk(2, dim=-1).indices
    return {"rivals": rivals.cpu(), "margin": (winner-scores.gather(1, rivals)).cpu()}


def solve(net, base, current, axes, broad, rows, active):
    atoms = [(rows[key], rival) for key, rival in active]
    x = torch.stack([q["features"] for q, _ in atoms])
    skip = torch.stack([q["skip"] for q, _ in atoms])
    raw, logits = head_probe(net, x, current, skip)
    target = torch.tensor([q["token"] for q, _ in atoms], device=x.device)
    opponent = torch.tensor([rival for _, rival in atoms], device=x.device)
    margin = (logits.gather(1, target[:, None]) - logits.gather(1, opponent[:, None])).flatten()
    direction = net.lm_head.weight[target].float() - net.lm_head.weight[opponent].float()
    last = net.model.layers[-1].post_feedforward_layernorm
    final = net.model.norm
    tangent = local_pair_gradient(raw, skip, last.weight, final.weight, direction,
                                  last.variance_epsilon, final.variance_epsilon)[:, axes]
    local_delta = F.linear(x.float(), current[axes].float() - base[axes].float())
    current_affine = (tangent.float() * local_delta).sum(-1)
    minimum = torch.tensor(list(active.values()), device=x.device)
    projected, orthogonal, input_norm = projected_grams(x, broad, 1e-5)
    return margin_floor_update(projected, orthogonal, input_norm, tangent, minimum - margin + current_affine, 1e-4)


def score_weight(net, layer, base, weight, broad, original, guards, cases, base_norm):
    ratio = prior.dose(base, weight)**.5 / base_norm
    rms = float((F.linear(broad, weight).float()-original).norm() / original.norm())
    protected = full.score_states(net, weight, guards)
    layer.weight.copy_(weight)
    failures = replay_first_failure(net, cases)
    return {"relative_frobenius": ratio, "broad_guard_rms": rms, "early": protected,
            "full_prefixes": sum(r is None for r in failures.values()), "failures": failures}


def admissible(plan, rec):
    return (rec["relative_frobenius"] <= plan["allowed_relative_frobenius"]
            and rec["broad_guard_rms"] <= plan["allowed_guard_rms"]
            and rec["early"]["total"]-rec["early"]["unchanged"] <= plan["allowed_protection_changes"])


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, old.READ(BUILD)["protocol_sha256"])
        return
    spec = plan["source"]
    folder = Path(spec["path"])
    cases = old.READ(CASES)
    with ExitStack() as stack:
        bank = Checkpoint(stack, spec)
        net = old.OLD.BASE.common.load_model(folder, device)
        layer = net.model.layers[-1].mlp.down_proj
        base = bank.tensor(prior.KEY).to(device)
        broad = prior.old_guard.linear.activations(net, plan["broad_guards"])[31][1].flatten(0, 1)
        original = F.linear(broad, base).float()
        states = collect(net, cases)
        parent = full.freeze()
        protected = full.capture(net, parent, full.panels(parent))["fit"]
        rows, active = constraints(states, protected, early_challengers(net, protected), plan["action_margin"])
        selected = [q for q in states if q["in_window"]]
        last = net.model.layers[-1].post_feedforward_layernorm
        head = net.lm_head.weight
        axes = shared_rows(torch.stack([q["raw"] for q in selected]), last.weight, net.model.norm.weight,
                           torch.stack([head[q["token"]].float() - head[q["rival"]].float() for q in selected]),
                           plan["axes"])
        base_norm = base.double().norm().item()
        current = base
        envelope, rounds = [], []
        initial = len(active)
        for i in range(plan["rounds"]):
            edit, binding = solve(net, base, current, axes, broad, rows, active)
            approximate = edit.double().norm().item() / base_norm
            shrink = min(1., .995 * plan["allowed_relative_frobenius"] / max(approximate, 1e-20))
            current = base.clone()
            current[axes] = (base[axes].float() + shrink*edit).to(base.dtype)
            rec = score_weight(net, layer, base, current, broad, original, protected, cases, base_norm)
            rec |= {"round": i, "constraints": len(active), "binding": binding, "scale_to_budget": shrink}
            rec["valid"] = admissible(plan, rec)
            rounds.append(rec)
            if rec["valid"]:
                envelope.append((rec, current))
            print("round", i, "reached", rec["full_prefixes"], "of", len(cases), "native constraints", len(active),
                  "relative dose", rec["relative_frobenius"], "guard", rec["early"]["unchanged"],
                  "broad RMS", rec["broad_guard_rms"], flush=True)
            if rec["full_prefixes"] == len(cases):
                break
            for name, failure in rec["failures"].items():
                if failure is not None:
                    key = ((name, failure["step"]), failure["rival"])
                    active[key] = plan["action_margin"] if key not in active else active[key] + .0625
        layer.weight.copy_(base)
        choices = sorted(envelope, key=lambda a: (-a[0]["full_prefixes"], a[0]["relative_frobenius"]))
        checkpoints = None
        if choices and choices[0][0]["full_prefixes"] >= plan["admission_reached"]:
            best, positive = choices[0]
            dose = prior.dose(base, positive)
            reverse_vector, multiplier = prior.reverse_match(base[axes], positive[axes].float()-base[axes].float(), dose, 1.)
            reverse = base.clone()
            reverse[axes] = reverse_vector
            if abs(prior.dose(base, reverse) / dose-1.) > .0025:
                raise ValueError("Reverse control did not match the BF16 displacement")
            checkpoints = {}
            with patch.object(prior.replay.old.linear.controls.writer, "WORK", WORK):
                for role, w in (("writeback", positive), ("reverse", reverse)):
                    checkpoints[role] = {"model": prior.replay.old.linear.controls.writer.write_model(
                        bank, {prior.KEY: w.cpu().contiguous()}, folder, role, plan["parameters"]),
                        "dose_square": prior.dose(base, w), "reverse_scale": multiplier if role == "reverse" else None}
            checkpoints["writeback"]["selected"] = best
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "initial_constraints": initial, "rounds": rounds,
                       "checkpoints": checkpoints})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "construct"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        else:
            with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                construct(p, device)
