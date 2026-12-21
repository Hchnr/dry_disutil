"""Fit finite margins with one physical low-rank edit to the last MLP down map."""

import argparse
import shutil
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import minimize

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo3_causal_late_margin_probe as probe
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_coupled_ov_fusion import Checkpoint

REPORT, WORK = probe.REPORT, probe.WORK
LOCK = REPORT / "fit_protocol.json"
TARGET = "model.layers.31.mlp.down_proj.weight"
ARMS = ("fitted", "reverse")
TEACHER_MIN = .0625
COMPETITORS = 3
DUAL_RIDGE = .02


def freeze():
    if LOCK.exists():
        q = probe.fit_read(LOCK)
        for f, digest in q["pins"].items():
            verify(f, digest)
        return q
    p = probe.freeze()
    files = (Path(__file__), probe.LOCK, probe.REVIEW, Path("src/drydistill/olmo_decode.py"))
    plan = {"pins": {str(f): sha(f) for f in files}, "target_tensor": TARGET, "roles": list(ARMS),
            "minimum_positive_teacher_advantage": TEACHER_MIN, "competing_mixed_logits_per_action": COMPETITORS,
            "dual_ridge": DUAL_RIDGE, "chosen_grid": p["physical_scale_candidates"], "body_dose_cap": p["relative_body_dose_cap"],
            "linearization": "Pull back target-minus-competitor through the last output norm and post-MLP norm. "
                             "Use its outer product with the incoming down-projection activation. Joint Gram is "
                             "(gradient inner product) times (feature inner product). Solve a nonnegative dual "
                             "for minimum-norm margin inequalities with ridge. Guard natural mixed winners.",
            "finite_checks": "Each consecutive forced action needs a native B1 teacher edge >=0.0625 on the exact "
                             "captured prefix. Use at least two complete causal witnesses. Require a >=0.25 physical "
                             "native target margin over each of three competitors on at least half the first actions, "
                             "90% guard winner retention, and higher median first-action margin than equal physical "
                             "dose reversed direction. Choose the smallest frozen scale that qualifies."}
    write_json(LOCK, plan)
    return plan


def read_witnesses(p):
    outputs = {}
    for part in (0, 1):
        receipt = probe.fit_read(REPORT / f"probe_part{part}_completion.json")
        verify(probe.LOCK, receipt["protocol_sha256"])
        verify(receipt["path"], receipt["sha256"])
        raw = probe.fit_read(receipt["path"])
        for key, row in raw["outcomes"].items():
            if key in outputs:
                raise ValueError("Duplicate witness across parts")
            outputs[key] = row
    cases = probe.fit_read(probe.CASES)
    expected = {q["case"]["id"] for rows in cases["probes"].values() for q in rows}
    if set(outputs) != expected:
        raise ValueError("An admitted archive fork was never tried")
    out = []
    for d, cases_list in cases["probes"].items():
        for q in cases_list:
            record = outputs[q["case"]["id"]]
            n = record["selected"]
            if n is None:
                continue
            result = record["trials"][str(n)]
            if not result["strict"] or record["natural"]["strict"] or result["applied"] != q["teacher_tokens"][:n]:
                raise ValueError("An intervention did not causally improve a complete strict outcome")
            out.append(q | {"domain": d, "n": n, "path": result["tokens"]})
    return out


def load(spec, device):
    path = Path(spec["path"])
    for f, value in spec["shards"].items():
        verify(path / f, value)
    return probe.BASE.common.load_model(path, device)


class MarginDecoder(Decoder):
    def _step(self):
        self.raw_logits = self.forward(self.token, self.slots, self.position)
        return self.raw_logits.argmax(-1)


@torch.inference_mode()
def capture(net, prompt, cap, locations, forced=None, features=False, stops=()):
    context = ((len(prompt) + cap + 127) // 128) * 128
    current = {}
    last = net.model.layers[-1]
    wanted = set(locations)
    saved = {}
    prefix = []
    with ExitStack() as stack, decoder_layer_rope():
        if features:
            stack.callback(last.mlp.register_forward_pre_hook(lambda _m, args: current.update(residual=args[0])).remove)
            stack.callback(last.mlp.down_proj.register_forward_pre_hook(lambda _m, args: current.update(feature=args[0])).remove)
            stack.callback(last.mlp.down_proj.register_forward_hook(lambda _m, _args, out: current.update(down=out)).remove)
        decoder = MarginDecoder(net, batch=1, context=context, graph=True)
        graph_state = dict(current)
        logits = decoder.prefill([prompt], [0])[0]
        for t in range(max(wanted) + 1):
            winner = int(logits.argmax())
            if t in wanted:
                state = current if t == 0 else graph_state
                saved[t] = {"logits": logits.float().cpu().clone(), "winner": winner, "prefix": prefix.copy(),
                            **({k: v[0, -1].cpu().clone() for k, v in state.items()} if features else {})}
            if t == max(wanted) or forced is None and winner in stops:
                break
            step = forced[t] if forced is not None else winner
            prefix.append(step)
            decoder.step([step], [len(prompt) + t])
            logits = decoder.raw_logits[0]
    return saved


def pull_back(direction, state, gain, epsilon):
    inverse = torch.rsqrt(state.square().mean() + epsilon)
    v = direction * gain
    return inverse * v - inverse.pow(3) * state * (state * v).mean()


def contrast(net, data, positive, negative):
    head = net.lm_head.weight
    final = net.model.norm
    post = net.model.layers[-1].post_feedforward_layernorm
    d = data["down"].double()
    x = data["residual"].double()
    a, b = post.weight.detach().cpu().double(), final.weight.detach().cpu().double()
    v = d * torch.rsqrt(d.square().mean() + post.variance_epsilon) * a
    g = (head[positive].double() - head[negative].double()).detach().cpu()
    return pull_back(pull_back(g, x + v, b, final.variance_epsilon), d, a, post.variance_epsilon)


def native_records(net, p, witnesses, available, device):
    features, accepted, rejected = [], [], []
    teachers = {}
    for item in witnesses:
        example, d, n, fork = item["case"], item["domain"], item["n"], item["pivot"]
        locations = range(fork, fork + n)
        target = item["teacher_tokens"][:n]
        parent = capture(net, example["input_ids"], p["caps"][d], locations, item["path"], features=True)
        if item["teacher"] not in teachers:
            teachers[item["teacher"]] = load(available[item["teacher"]], device)
        donor = capture(teachers[item["teacher"]], example["input_ids"], p["caps"][d], locations, item["path"])
        advantages = []
        options = []
        for t, positive in zip(locations, target, strict=True):
            old = parent[t]["logits"]
            competitors = [i for i in old.argsort(descending=True)[:COMPETITORS + 1].tolist() if i != positive][:COMPETITORS]
            edge = float(donor[t]["logits"][positive] - donor[t]["logits"][competitors[0]])
            advantages.append(edge)
            options.append({"case": example, "position": t, "winner": positive, "against": competitors,
                            "feature": parent[t], "domain": d, "path": item["path"], "kind": "teacher",
                            "first": t == fork, "teacher_advantage": edge})
        summary = {"id": example["id"], "teacher": item["teacher"], "advantages": advantages, "actions": n}
        if min(advantages) < TEACHER_MIN:
            rejected.append(summary)
            continue
        accepted.append(summary)
        features.extend(options)
    del teachers
    return features, accepted, rejected


def guards(net, p):
    anchors = []
    for domain, wanted in probe.fit_read(probe.CASES)["guards"].items():
        for item in wanted:
            example = item["case"]
            probes = capture(net, example["input_ids"], p["caps"][domain], p["guard_starts"], features=True, stops=p["stops"])
            for t, record in probes.items():
                i = record["winner"]
                antagonist = next(j for j in record["logits"].argsort(descending=True)[:2].tolist() if j != i)
                anchors.append({"case": example, "position": t, "winner": i, "against": [antagonist],
                                "feature": record, "domain": domain, "path": record["prefix"], "kind": "guard", "first": False})
    return anchors


def solve(net, items, goal):
    grads, activations, targets = [], [], []
    for item in items:
        state = item["feature"]
        for rival in item["against"]:
            positive = item["winner"]
            margin = float(state["logits"][positive] - state["logits"][rival])
            demand = goal - margin if item["kind"] == "teacher" else -min(.125, max(0., margin) / 2)
            grads.append(contrast(net, state, positive, rival))
            activations.append(state["feature"].double())
            targets.append(demand)
    g, h = torch.stack(grads), torch.stack(activations)
    K = ((g @ g.T) * (h @ h.T)).numpy()
    n = np.sqrt(np.maximum(np.diag(K), 1e-30))
    normalized = K / n[:, None] / n
    normalized += DUAL_RIDGE * np.eye(len(n))
    limits = np.array(targets) / n

    def objective(coefficient):
        force = normalized @ coefficient
        return .5 * (coefficient @ force) - limits @ coefficient, force - limits

    fit = minimize(objective, np.zeros(len(n)), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(n),
                   options={"maxiter": 1000, "gtol": 1e-13, "ftol": 1e-15})
    if not fit.success:
        raise ValueError(f"Joint finite margin dual failed: {fit.message}")
    alpha = torch.from_numpy(fit.x / n)
    return (g.T @ (alpha[:, None] * h)).float(), {"constraints": len(n), "active_dual": int((fit.x > 0).sum()),
                                                "rank_bound": len(n)}


def rounded(original, edit, factor):
    target = (original.float() + edit * factor).bfloat16()
    energy = float((target.float() - original.float()).square().sum(dtype=torch.float64))
    return target, energy


def opposite(original, delta, factor, energy):
    lower, upper = 0., factor * 2
    keep = original, 0.
    for _ in range(17):
        scale = (lower + upper) / 2
        target, actual = rounded(original, -delta, scale)
        if abs(actual - energy) < abs(keep[1] - energy):
            keep = target, actual
        if actual < energy:
            lower = scale
        else:
            upper = scale
    return keep


def write_artifacts(net_updates, spec):
    models = {}
    with ExitStack() as stack:
        parent = Checkpoint(stack, spec)
        for role, edit in net_updates.items():
            destination = WORK / role
            destination.mkdir(exist_ok=True)
            for f in Path(spec["path"]).iterdir():
                if f.is_file() and f.suffix != ".safetensors":
                    shutil.copy2(f, destination / f.name)
            shards = {}
            count = 0
            for f in parent.files:
                part = {key: edit if key == TARGET else parent.tensor(key) for key, shard in parent.index.items() if shard == f}
                count += sum(w.numel() for w in part.values())
                target = destination / f
                pending = target.with_suffix(".pending")
                save_file(part, str(pending), metadata={"format": "pt"})
                with safe_open(pending, framework="pt", device="cpu") as stored:
                    if any(not torch.equal(stored.get_tensor(k).view(torch.int16), w.view(torch.int16)) for k, w in part.items()):
                        raise ValueError("Cold serialized weight is different")
                pending.replace(target)
                shards[f] = sha(target)
            if count != probe.BASE.PARAMETERS:
                raise ValueError("Edited model is not the identical parameter count")
            models[role] = {"path": str(destination), "shards": shards}
            write_json(REPORT / f"{role}.json", {"fit_protocol_sha256": sha(LOCK), "parameters": count,
                                                "edit": TARGET, "model": models[role]})
    return models


@torch.inference_mode()
def physical_scores(net, tensor, items, p):
    target = net.model.layers[-1].mlp.down_proj.weight
    target.copy_(tensor.to(target.device))
    batches = {}
    for item in items:
        label = (item["domain"], item["case"]["id"])
        batches.setdefault(label, []).append(item)
    by_case = {}
    for key, rows in batches.items():
        d, _ = key
        last = max(rows, key=lambda item: item["position"])
        full = last["path"]
        for row in rows:
            t = row["position"]
            if row["feature"]["prefix"] != full[:t]:
                raise ValueError("Two guard or causal target sites do not share the recorded trajectory")
        by_case[key] = capture(net, last["case"]["input_ids"], p["caps"][d],
                               sorted({a["position"] for a in rows}), full, stops=p["stops"])
    out = []
    for item in items:
        t = item["position"]
        selected = by_case[item["domain"], item["case"]["id"]].get(t)
        if selected is None:
            out.append({"id": item["case"]["id"], "kind": item["kind"], "first": item["first"],
                        "position": t, "winner": False, "margin": None})
            continue
        logits = selected["logits"]
        answer = item["winner"]
        margin = float(logits[answer] - logits[item["against"]].max())
        out.append({"id": item["case"]["id"], "kind": item["kind"], "first": item["first"], "position": t,
                    "winner": selected["winner"] == answer, "margin": margin})
    return out


def construct(device):
    fit_plan = freeze()
    p = probe.freeze()
    witnesses = read_witnesses(p)
    result = {"fit_protocol_sha256": sha(LOCK), "archived_causal_witnesses": len(witnesses), "artifact_ready": False}
    if len(witnesses) < 2:
        write_json(REPORT / "construction.json", result | {"decision": "Too few causal witnesses"})
        print(result, flush=True)
        return
    net = load(p["model"], device)
    local, kept, rejected = native_records(net, p, witnesses, p["teachers"], device)
    result.update(qualified_teacher_witnesses=kept, rejected_teacher_witnesses=rejected)
    if len(kept) < 2:
        write_json(REPORT / "construction.json", result | {"decision": "Too few teacher-native finite advantages"})
        print(result, flush=True)
        return
    records = local + guards(net, p)
    update, solver = solve(net, records, p["target_margin"])
    plain = net.model.layers[-1].mlp.down_proj.weight.detach().cpu().clone()
    maximum = plain.float().norm().item() * p["relative_body_dose_cap"]
    anchor = min(1., maximum / max(update.norm().item(), 1e-30))
    net_edits, trials = {}, []
    for s in fit_plan["chosen_grid"]:
        scale = min(s * anchor, maximum / max(update.norm().item(), 1e-30))
        candidate, value = rounded(plain, update, scale)
        reversed_candidate, reverse_dose = opposite(plain, update, scale, value)
        physical = {r: physical_scores(net, t, records, p)
                    for r, t in (("fitted", candidate), ("reverse", reversed_candidate))}
        first = {r: [q for q in rows if q["first"]] for r, rows in physical.items()}
        guards_found = [q["winner"] for q in physical["fitted"] if q["kind"] == "guard"]
        qualified = sum(q["winner"] and q["margin"] >= p["target_margin"] for q in first["fitted"])
        median = {r: float(np.median([q["margin"] for q in rows])) for r, rows in first.items()}
        ok = (qualified >= len(kept) / 2 and median["fitted"] > median["reverse"]
              and value <= maximum ** 2 and abs(value - reverse_dose) <= value * .005
              and sum(guards_found) >= .90 * len(guards_found))
        trials.append({"scale": scale, "squared_dose": {"fitted": value, "reverse": reverse_dose}, "physical": physical,
                       "target_successes": qualified, "guard_survival": sum(guards_found) / len(guards_found),
                       "median_first_margin": median, "qualifies": ok})
        print(scale, value, reverse_dose, qualified, len(kept), median, ok, flush=True)
        if ok:
            net_edits = {"fitted": candidate, "reverse": reversed_candidate}
            break
    result.update(solver=solver, trials=trials, artifact_ready=bool(net_edits))
    if net_edits:
        del net
        torch.cuda.empty_cache()
        result["checkpoint_out"] = write_artifacts(net_edits, p["model"])
    write_json(REPORT / "construction.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "construct"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.operation == "freeze":
        print(sha(LOCK) if LOCK.exists() else freeze())
    else:
        construct(args.device)
