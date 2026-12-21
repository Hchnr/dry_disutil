"""Compile role-aware complete-layer movement through a bounded real FFN RMS shell."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_quantity_value_transport as causal
from scripts import fit_olmo31_quantity_retrieval_query as qfit
from scripts import olmo31_quantity_retrieval_cases as design
from scripts import olmo31_quantity_retrieval_probe as probe
from scripts.ifeval_run import sha, verify, write_json

REPORT = causal.REPORT / "bounded_ffn"
WORK = causal.WORK / "bounded_ffn"
LOCK, RESULTS = REPORT / "protocol.json", REPORT / "physical.json"
BUNDLE = WORK / "ffn_candidates.safetensors"
KEYS = ("teacher_right", "teacher_wrong", "receiver_right")
LAYERS = (16, 20, 24, 28, 30)
ALPHAS = (.25, .5, 1.)


def freeze():
    if LOCK.exists():
        p = design.previous.data.read(LOCK)
        for key,digest in p["pins"].items():
            verify(Path(key), digest)
        return p
    refs = (Path(__file__), design.LOCK, causal.LOCK, causal.OUT, Path(qfit.__file__),
            *(causal.REPORT / f"{m}_anchor.json" for m in design.MODELS),
            causal.REPORT / "fixed_masked_source.json")
    settings = {"pins": {str(p): sha(p) for p in refs}, "layers": list(LAYERS), "virtual_alphas": list(ALPHAS),
                "physical_alphas": [.25, .5, 1.], "matrix_norm_limit": .025, "ridge": .002,
                "scope": "Test the complete-layer correction through a constrained RMS preimage on calibrated "
                "source only. Use the candidate layer's unmodified residual skip, and solve the weighted "
                "least-squares problem for the normalized FFN coordinates inside their L2 ball. The ball is "
                "an optimistic set; if the optimum is interior, fill remaining radius using the weakest-gain "
                "axis before running the actual BF16 FFN RMS. Select the layer and dose with the largest "
                "positive source-only difference from opposite-state control, preserving correct original "
                "choices whenever possible. Regress raw FFN down output on actual context features with "
                "the net role and 48 neutral code states in the input nullspace. Match physically realized "
                "BF16 displacement for both teacher wrong-quantity and native student locator controls. "
                "No runtime intervention is part of a compiled checkpoint."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, settings)
    return settings


def shell_preimage(raw, gain, add, eps):
    rawf = raw.float()
    n = rawf.shape[-1]
    norm0 = (rawf.square().mean(-1, keepdim=True) + eps).sqrt()
    z = rawf / norm0
    # Near-zero gain is weighted in the fit, never inverted without a bound.
    target = z * gain + add
    b = gain * target
    diag = gain.square()
    lo = torch.zeros_like(norm0)
    hi = b.square().mean(dim=-1, keepdim=True).sqrt() + diag.max() + 1
    threshold = z.norm(dim=-1, keepdim=True)
    constrained = (b / diag.clamp_min(1e-14)).norm(dim=-1, keepdim=True) > threshold
    for _ in range(35):
        mid = (lo + hi) / 2
        trial = b / (diag + mid).clamp_min(1e-14)
        outer = trial.norm(dim=-1, keepdim=True) > threshold
        lo = torch.where(outer, mid, lo)
        hi = torch.where(outer, hi, mid)
    lagrange = torch.where(constrained, (lo + hi) / 2, 0.)
    y = b / (diag + lagrange).clamp_min(1e-14)
    weak = int(gain.abs().argmin())
    used = y.square().sum(dim=-1) - y[:, weak].square()
    slack = (threshold.flatten().square() - used).clamp_min(0).sqrt()
    choose = torch.where(y[:, weak] < 0, -slack, slack)
    y[:, weak] = torch.where(constrained.flatten(), y[:, weak], choose)
    rounded = (y * norm0).bfloat16()
    err = (rounded.float() * torch.rsqrt(rounded.float().square().mean(-1,keepdim=True) + eps) * gain - target)
    return rounded, {"l2_error_median": float(err.norm(dim=1).median()),
                     "target_move_median": float(add.norm(dim=1).median()),
                     "protected_ball_radius": n ** .5, "shell_active": int(constrained.sum()),
                     "mean_relative_error": float((err.norm(dim=1) / add.norm(dim=1).clamp_min(1e-8)).mean())}


@contextmanager
def note_ffn(net):
    state, handles = {}, []

    def record(n):
        def keep(_module, args, output):
            state[n] = {"inner": args[0][:, -1].detach().float().cpu(),
                        "raw": output[:, -1].detach().cpu()}
        return keep

    for n in LAYERS:
        handles.append(net.model.layers[n].mlp.down_proj.register_forward_hook(record(n)))
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


def capture(net, plan, rows):
    final = {}
    with olmo_layer_rope(net), note_ffn(net) as state:
        for start in range(0, len(rows), plan["batch"]):
            probe.native_first(net, rows[start:start+plan["batch"]], plan)
            for layer, values in state.items():
                final.setdefault(layer, []).append(values)
    return {n: {k: torch.cat([piece[k] for piece in field]) for k in field[0]} for n,field in final.items()}


def virtual(net, plan, items, module, change):
    result = []
    with olmo_layer_rope(net):
        for start in range(0, len(items), plan["batch"]):
            block = items[start:start+plan["batch"]]
            local = change[start:start+len(block)].to(net.device)
            with qfit.move_first(module, local):
                logit,_ = probe.native_first(net, block, plan)
            result.extend(probe.probe_rows(block, logit))
    return result


def compare(base, step):
    order = {q["id"]: q["first_correct"] for q in base}
    new = {q["id"]: q["first_correct"] for q in step}
    return {"wins": sum(new.values()), "gains": sorted(k for k in order if not order[k] and new[k]),
            "losses": sorted(k for k in order if order[k] and not new[k])}


def section(net, settings, fit, source, donors, cases, state):
    target_cases = [q for q in cases if q["role"] in design.BASE_ROLE]
    which = torch.tensor([q["role"] in design.BASE_ROLE for q in cases])
    baseline = [q for q in source[0] if q["role"] in design.BASE_ROLE]
    trials, picked = [], None
    for n in fit["layers"]:
        block = net.model.layers[n]
        norm = block.post_feedforward_layernorm
        g = norm.weight.float()
        old = state[n]["raw"][which].to(net.device)
        movement = causal.direction((n, "layer_residual"), source, donors, target_cases)
        for scale in fit["virtual_alphas"]:
            cache, trial = {}, {"layer": n, "alpha": scale, "arms": {}}
            for arm in KEYS:
                active, error = shell_preimage(old, g, (scale * movement[arm]).to(net.device), norm.variance_epsilon)
                add = torch.zeros((len(cases), old.size(-1)), device=net.device)
                add[which.to(net.device)] = active.float() - old.float()
                cache[arm] = add
                output = [q for q in virtual(net, settings, cases, block.mlp.down_proj, add)
                          if q["role"] in design.BASE_ROLE]
                trial["arms"][arm] = compare(baseline, output) | error
            arms = trial["arms"]
            wins = arms["teacher_right"]["wins"]
            score = (not arms["teacher_right"]["losses"], wins,
                     wins - arms["teacher_wrong"]["wins"], -scale, -n)
            if picked is None or score > picked[0]:
                picked = score, trial, cache
            trials.append(trial)
            print("shell", n, scale, {k: (x["wins"],len(x["gains"]),len(x["losses"]),
                     round(x["mean_relative_error"], 3)) for k,x in arms.items()}, flush=True)
    return trials, picked[1:]


def compile_native(source, guards, case, target, fit, original):
    mask = torch.tensor([r["role"] in design.BASE_ROLE for r in case], device=source.device)
    support = qfit.null_basis(torch.cat((source[~mask], guards), dim=0))
    x = source[mask]
    z = x - (x @ support.T) @ support
    gram = z @ z.T
    w = torch.linalg.solve(gram + fit["ridge"] * gram.diag().mean() * torch.eye(len(gram),device=x.device), target[mask])
    change = w.T @ z
    limit = float(original.float().norm()) * fit["matrix_norm_limit"]
    sizing = float(change.norm())
    change *= min(1., limit / max(sizing, 1e-12))
    return change, {"protected_rank": len(support), "pre_cap_norm": sizing, "cap": limit,
                    "post_cap_norm": float(change.norm()), "retained_source_energy":
                    float(z.square().sum() / x.square().sum())}


@torch.inference_mode()
def run(gpu):
    fit, plan = freeze(), design.freeze()
    if RESULTS.exists():
        r = design.previous.data.read(RESULTS)
        verify(BUNDLE, r["bundle_sha256"])
        return r
    case, guard = (design.load_cases(plan, split) for split in ("source", "guard"))
    source = causal.load("fixed_masked", "source")
    donors = {k: causal.load(k, "anchor") for k in design.MODELS}
    initial_guard, _, _ = probe.load_result("fixed_masked", "guard")
    base = design.previous.BASE.models
    with base.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        net, _ = base.open_role(plan, "fixed_masked", device)
        native, guarded = capture(net, plan, case), capture(net, plan, guard)
        trials, (selected, desired) = section(net, plan, fit, source, donors, case, native)
        layer = selected["layer"]
        module = net.model.layers[layer].mlp.down_proj
        start = module.weight.detach().clone()
        states, controls = {}, {}
        for arm, target in desired.items():
            states[arm], controls[arm] = compile_native(native[layer]["inner"].to(device),
                      guarded[layer]["inner"].to(device), case, target, fit, start)
        doses, best = [], None
        for level in fit["physical_alphas"]:
            candidate, dose = qfit.physical(start, states["teacher_right"], level)
            module.weight.copy_(candidate)
            out = qfit.dense_probe(net, plan, case)
            guard_result = qfit.dense_probe(net, plan, guard, guard=True)
            neutral = sum(x["winner"] == y["winner"] for x,y in zip(guard_result,initial_guard,strict=True))
            data = qfit.changed(source[0], out) | {"dose": dose, "neutral": neutral, "level": level,
                                               "relative_dose": dose/float(start.float().norm())}
            doses.append(data)
            score = (not data["base_losses"] and not data["net_losses"], data["base_wins"], neutral, -dose)
            if best is None or score > best[0]:
                best = score, data, candidate.clone()
            print("physical_shell", data, flush=True)
        _, preferred, chosen = best
        all_weights = {"teacher_right": chosen.cpu()}
        rendered = {"teacher_right": preferred}
        for arm in KEYS[1:]:
            new, dose, scale = qfit.match_dose(start, states[arm], preferred["dose"])
            module.weight.copy_(new)
            source_out = qfit.dense_probe(net, plan, case)
            guard_out = qfit.dense_probe(net, plan, guard, guard=True)
            rendered[arm] = qfit.changed(source[0], source_out) | {"dose": dose, "scale": scale,
                 "neutral": sum(x["winner"] == y["winner"] for x,y in zip(guard_out,initial_guard,strict=True)),
                 "relative_dose": dose / float(start.float().norm())}
            all_weights[arm] = new.cpu()
    save_file(all_weights,str(BUNDLE))
    result = {"protocol_sha256": sha(LOCK), "selected_shell": selected, "virtual_trials": trials, "physical_trials": doses,
              "physical": rendered, "solver": controls, "weight_key": f"model.layers.{layer}.mlp.down_proj.weight",
              "bundle_sha256": sha(BUNDLE)}
    write_json(RESULTS,result)
    print("bounded final", {k:(q["base_wins"],q["dose"]) for k,q in rendered.items()}, flush=True)
    return result


def export(arm):
    result = design.previous.data.read(RESULTS)
    verify(LOCK,result["protocol_sha256"])
    verify(BUNDLE,result["bundle_sha256"])
    with safe_open(BUNDLE, framework="pt", device="cpu") as saved:
        w = saved.get_tensor(arm)
    parent = design.freeze()["models"]["fixed_masked"]
    outcome = qfit.template.gate.prior.export(parent, result["weight_key"], w, (WORK / arm).resolve())
    record = {"model": outcome, "physical": result["physical"][arm], "physical_sha256": sha(RESULTS),
              "arm": arm}
    write_json(REPORT / f"{arm}_candidate.json",record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze","run","export"))
    parser.add_argument("--gpu",type=int,choices=(3,4))
    parser.add_argument("--arm",choices=KEYS)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        if args.gpu is None:
            parser.error("run requires GPU")
        run(args.gpu)
    else:
        if args.arm is None:
            parser.error("export requires physical arm")
        export(args.arm)
