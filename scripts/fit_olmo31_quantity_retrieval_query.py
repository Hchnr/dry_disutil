"""Test and compile early teacher-supported record retrieval into an ordinary Q matrix."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import save_file

from drydistill.olmo_rope import olmo_layer_rope
from scripts import fit_olmo31_order_role_contrast as template
from scripts import olmo31_quantity_retrieval_cases as design
from scripts import olmo31_quantity_retrieval_probe as probe
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = design.REPORT, design.WORK
LOCK, DECISION = REPORT / "fit_protocol.json", REPORT / "source_decision.json"
BUNDLE = WORK / "query_retrieval_candidates.safetensors"
ARMS = ("teacher_retrieval", "receiver_retrieval", "opposite_retrieval")
DEPLOY_DOSES = (.125, .25, .50, 1.0)


def evidence():
    captured = {role: probe.load_result(role, "source") for role in design.MODELS}
    teachers = {role: probe.load_result(role, "anchor") for role in design.MODELS[1:]}
    guards = probe.load_result("fixed_masked", "guard")
    for table in captured.values():
        if [q["id"] for q in table[0]] != [q["id"] for q in captured["fixed_masked"][0]]:
            raise ValueError("Mismatched native source histories")
    return captured, teachers, guards


def freeze(captured, teachers, guards):
    if LOCK.exists():
        receipt = design.previous.data.read(LOCK)
        for file, digest in receipt["pins"].items():
            verify(Path(file), digest)
        return receipt
    refs = (Path(__file__), design.LOCK, guards[2], *(x[2] for x in captured.values()), *(x[2] for x in teachers.values()))
    fit = {"pins": {str(q): sha(q) for q in refs}, "physical_doses": list(DEPLOY_DOSES), "ridge": 0.01,
           "neutral_floor": 0.98, "max_control_relative_difference": 0.005, "preserve_net_winners": True,
           "agreement": "Use anchors on which both teachers natively choose the right digit in both roles. Rank "
                        "by the geometric mean of positive per-head means of the paired initial-versus-final "
                        "score changes, each normalized by per-head paired RMS. The student-only control ranks "
                        "the same response on unanchored original questions using the identical statistic.",
           "virtual_selection": "Among all registered layer/dose settings, prioritize source base target wins "
                                "with all incumbent base target wins retained, then better base-versus-foil "
                                "margin, then smaller dose and earlier layer. The selected source intervention "
                                "uses only the cached first query. Source labels mark oracle fact positions.",
           "physical_selection": "Couple both source paraphrases, regress the virtual raw-query offsets in the "
                                 "student's activation coordinates, project away natural net and code prefix "
                                 "guards, apply register doses after the relative Q norm cap, and re-run native "
                                 "prefill. Require an increase in target first choices and preserve all incumbent "
                                 "correct initial and net first choices and at least 98% of neutral choices. "
                                 "Break equal counts using smaller realized Frobenius change. If none are "
                                 "admitted, preserve the best measured mechanism-only checkpoint for the frozen "
                                 "held check with no promotion. Compare both controls at the candidate's dose."}
    write_json(LOCK, fit)
    return fit


def contrast_strength(rows, captured, eligible=None):
    index = {q["id"]: i for i, q in enumerate(rows)}
    groups = design.pairs(rows)
    ids = list(groups) if eligible is None else [key for key in groups if key in eligible]
    if not ids:
        raise ValueError("No verified two-arm donor facts")
    pairs = [(index[groups[k]["base"]["id"]], index[groups[k]["net"]["id"]]) for k in ids]
    one, two = zip(*pairs, strict=True)
    delta = captured["gap"][list(one)] - captured["gap"][list(two)]
    return delta.mean(dim=0) / delta.square().mean(dim=0).sqrt().clamp_min(1e-8)


def both_valid(teachers):
    valid = {}
    for role, table in teachers.items():
        valid[role] = {k for k, sides in design.pairs(table[0]).items()
                       if sides["base"]["first_correct"] and sides["net"]["first_correct"]}
    return set.intersection(*valid.values())


def choices(plan, native, teachers, eligible, layer):
    t = [contrast_strength(values[0], values[1][layer], eligible) for values in teachers.values()]
    strength = torch.stack(t).clamp_min(0).prod(dim=0).sqrt()
    if int((strength > 0).sum()) < plan["head_budget"]:
        # The predetermined nominal support is shared by both condition types.
        # If joint support is smaller, use the available genuinely agreed heads.
        count = int((strength > 0).sum())
    else:
        count = plan["head_budget"]
    if count == 0:
        raise ValueError(f"No shared positive fact-routing heads at registered layer {layer}")
    baseline = contrast_strength(native[0], native[1][layer])
    chosen = torch.argsort(strength, descending=True, stable=True)[:count].tolist()
    control = torch.argsort(baseline, descending=True, stable=True)[:count].tolist()
    return {"teacher_heads": chosen, "receiver_heads": control, "teacher_strength": strength.tolist(),
            "teacher_components": [w.tolist() for w in t], "receiver_strength": baseline.tolist()}


def offsets(cases, geometry, heads, dose):
    head_index = torch.tensor(heads)
    raw = geometry["q"][..., head_index, :]
    gradient = geometry["signed_key_grad"][..., head_index, :]
    step = gradient / gradient.norm(dim=-1, keepdim=True).clamp_min(1e-9) * raw.norm(dim=-1, keepdim=True) * dose
    move = torch.zeros_like(geometry["q"])
    move[:, head_index] = step
    for i, q in enumerate(cases):
        if q["role"] not in design.BASE_ROLE:
            move[i].zero_()
    return move.flatten(1)


@contextmanager
def move_first(module, delta):
    def apply(_module, _args, output):
        revised = output.clone()
        revised[:, -1] = (output[:, -1].float() + delta).to(output.dtype)
        return revised
    hook = module.register_forward_hook(apply)
    try:
        yield
    finally:
        hook.remove()


def dense_probe(net, plan, cases, module=None, moves=None, guard=False):
    rows = []
    with olmo_layer_rope(net):
        for start in range(0, len(cases), plan["batch"]):
            group = cases[start:start + plan["batch"]]
            if moves is None:
                score, _ = probe.native_first(net, group, plan)
            else:
                offset = moves[start:start + len(group)].to(net.device)
                with move_first(module, offset):
                    score, _ = probe.native_first(net, group, plan)
            if guard:
                rows.extend({"id": q["id"], "winner": int(x)} for q,x in zip(group, score.argmax(1), strict=True))
            else:
                rows.extend(probe.probe_rows(group, score))
    return rows


def projection(net, layer):
    return net.model.layers[layer].self_attn.q_proj


def changed(base, current):
    if [r["id"] for r in base] != [r["id"] for r in current]:
        raise ValueError("Source prompt set/order changed between actual forward passes")
    before = {r["id"] for r in base if r.get("first_correct")}
    after = {r["id"] for r in current if r.get("first_correct")}
    base_ids = {r["id"] for r in base if r["role"] in design.BASE_ROLE}
    net_ids = {r["id"] for r in base} - base_ids
    return {
        "base_wins": len(after & base_ids), "base_gains": sorted((after - before) & base_ids),
        "base_losses": sorted((before - after) & base_ids), "net_wins": len(after & net_ids),
        "net_losses": sorted((before - after) & net_ids),
        "mean_base_margin": sum(r["target_minus_foil"] for r in current if r["id"] in base_ids) / len(base_ids),
    }


def select_virtual(net, plan, cases, natural, teachers):
    accepted = both_valid(teachers)
    trials, ranking = [], {}
    original = natural[0]
    for n in plan["layers"]:
        ranking[n] = choices(plan, natural, teachers, accepted, n)
        for dose in plan["doses"]:
            added = offsets(cases, natural[1][n], ranking[n]["teacher_heads"], dose)
            rows = dense_probe(net, plan, cases, projection(net, n), added)
            outcome = changed(original, rows)
            trials.append({"layer": n, "dose": dose} | outcome)
            print("virtual", n, dose, outcome["base_wins"], len(outcome["base_losses"]),
                  f"{outcome['mean_base_margin']:.4f}", flush=True)
    best = max(trials, key=lambda q: (not q["base_losses"], q["base_wins"], q["mean_base_margin"], -q["dose"], -q["layer"]))
    n, dose = best["layer"], best["dose"]
    target = offsets(cases, natural[1][n], ranking[n]["teacher_heads"], dose)
    matching = dense_probe(net, plan, cases, projection(net, n), -target)
    independent = {"selected": best, "opposite": changed(original, matching), "trials": trials,
                   "ranking": ranking, "eligible_donor_pairs": sorted(accepted)}
    return n, dose, ranking[n], independent


def null_basis(anchor, relative=5e-6):
    norm = anchor / anchor.norm(dim=1, keepdim=True).clamp_min(1e-9)
    eig, vectors = torch.linalg.eigh(norm @ norm.T)
    keep = eig > eig[-1] * relative
    return (vectors[:, keep].T @ norm) / eig[keep].sqrt()[:, None]


def compile_q(source, guard, cases, desired, fit, original, limit):
    original_role = torch.tensor([r["role"] in design.BASE_ROLE for r in cases], device=source.device)
    wall = null_basis(torch.cat((source[~original_role], guard), dim=0))
    accepted = source[original_role]
    z = accepted - (accepted @ wall.T) @ wall
    gram = z @ z.T
    eye = torch.eye(len(gram), device=gram.device)
    rhs = desired.to(source.device)[original_role]
    result = torch.linalg.solve(gram + fit["ridge"] * gram.diag().mean() * eye, rhs).T @ z
    real = float(result.norm())
    budget = float(original.float().norm()) * limit
    result *= min(1., budget / max(real, 1e-9))
    diagnostics = {"wall_rank": len(wall), "uncapped_norm": real, "capped_norm": float(result.norm()),
                   "source_protected_energy_fraction": float(z.square().sum() / accepted.square().sum()),
                   "target_rms": float(rhs.square().mean().sqrt())}
    return result, diagnostics


def physical(original, update, scale):
    modified = (original.float() + scale * update).bfloat16()
    dose = (modified.float() - original.float()).norm()
    return modified, float(dose)


def match_dose(original, update, aim):
    low, high = 0., 8.
    for _ in range(24):
        mid = (low + high) / 2
        _, dose = physical(original, update, mid)
        if dose < aim:
            low = mid
        else:
            high = mid
    scale = (low + high) / 2
    matched, dose = physical(original, update, scale)
    return matched, dose, scale


@torch.inference_mode()
def fit_all(gpu):
    plan = design.freeze()
    if DECISION.exists():
        out = design.previous.data.read(DECISION)
        verify(BUNDLE, out["weight_bundle_sha256"])
        return out
    captured, teachers, guards = evidence()
    local = freeze(captured, teachers, guards)
    natural = captured["fixed_masked"]
    case = design.load_cases(plan, "source")
    guard_case = design.load_cases(plan, "guard")
    native = design.previous.BASE.models
    with native.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net, _ = native.open_role(plan, "fixed_masked", device)
        layer, virtual_dose, head, diagnostics = select_virtual(net, plan, case, natural, teachers)
        module = projection(net, layer)
        original = module.weight.detach().clone()
        original_norm = float(original.float().norm())
        source_x, guard_x = natural[1][layer]["x"].to(device), guards[1][layer]["x"].to(device)
        alternatives, records = {}, {}
        for a, pick in zip(ARMS[:2], ("teacher_heads", "receiver_heads"), strict=True):
            target = offsets(case, natural[1][layer], head[pick], virtual_dose)
            alternatives[a], records[a] = compile_q(source_x, guard_x, case, target, local, original,
                                                    plan["relative_physical_limit"])
        alternatives[ARMS[-1]] = -alternatives[ARMS[0]]
        native_winners = [q["winner"] for q in guards[0]]
        result, best = [], None
        for scale in local["physical_doses"]:
            matrix, dose = physical(original, alternatives[ARMS[0]], scale)
            module.weight.copy_(matrix)
            readout = dense_probe(net, plan, case)
            protected = dense_probe(net, plan, guard_case, guard=True)
            summary = changed(natural[0], readout)
            summary |= {"scale": scale, "dose": dose, "relative_dose": dose / original_norm,
                        "neutral_exact": sum(x["winner"] == y for x,y in zip(protected, native_winners, strict=True))}
            admitted = bool(summary["base_gains"] and not summary["base_losses"] and not summary["net_losses"] and
                            summary["neutral_exact"] >= local["neutral_floor"] * len(native_winners))
            summary["first_gate"] = admitted
            result.append(summary)
            print("physical", summary, flush=True)
            order = (admitted, not summary["base_losses"] and not summary["net_losses"], summary["base_wins"],
                     summary["neutral_exact"], -dose)
            if best is None or order > best[0]:
                best = order, summary, matrix.clone(), readout, protected
        _, selected, matrix, readout, protected = best
        compiled = {ARMS[0]: matrix.cpu()}
        verification = {ARMS[0]: {"source": readout, "guard": protected, "summary": selected}}
        for name in ARMS[1:]:
            adjusted, dose, scale = match_dose(original, alternatives[name], selected["dose"])
            if abs(dose - selected["dose"]) > selected["dose"] * local["max_control_relative_difference"]:
                raise ValueError(f"Realized BF16 relative deviation exceeded the registered limit for {name}")
            module.weight.copy_(adjusted)
            raw = dense_probe(net, plan, case)
            protected = dense_probe(net, plan, guard_case, guard=True)
            verification[name] = {"source": raw, "guard": protected, "summary": changed(natural[0], raw) |
                                  {"scale": scale, "dose": dose, "relative_dose": dose / original_norm,
                                   "neutral_exact": sum(x["winner"] == y for x,y in zip(protected, native_winners, strict=True))}}
            compiled[name] = adjusted.cpu()
        module.weight.copy_(original)
    save_file(compiled, str(BUNDLE))
    result = {"pins": {str(q): sha(q) for q in (LOCK, design.LOCK, Path(__file__), Path(probe.__file__))},
              "layer": layer, "key": f"model.layers.{layer}.self_attn.q_proj.weight",
              "virtual": diagnostics, "physical_trials": result, "solutions": records, "selected": selected,
              "weight_bundle_sha256": sha(BUNDLE), "checks": verification}
    write_json(DECISION, result)
    print("compiled", layer, selected, flush=True)
    return result


def materialize(arm):
    decision = design.previous.data.read(DECISION)
    spec = design.freeze()["models"]["fixed_masked"]
    out = REPORT / f"{arm}_candidate.json"
    if out.exists():
        entry = design.previous.data.read(out)
        verify(DECISION, entry["source_sha256"])
        return entry
    from safetensors import safe_open

    verify(BUNDLE, decision["weight_bundle_sha256"])
    with safe_open(BUNDLE, framework="pt", device="cpu") as bundle:
        values = bundle.get_tensor(arm)
    candidate = template.gate.prior.export(spec, decision["key"], values, (WORK / arm).resolve())
    result = {"source_sha256": sha(DECISION), "model": candidate, "arm": arm, "mechanism_only": not
              decision["selected"]["first_gate"]}
    write_json(out, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "export"))
    parser.add_argument("--gpu", type=int, choices=(3, 4))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.stage == "fit":
        if args.gpu is None:
            parser.error("fit requires --gpu")
        fit_all(args.gpu)
    else:
        if args.arm is None:
            parser.error("export requires --arm")
        materialize(args.arm)
