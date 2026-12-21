"""Fold causal input/adjoint pairs into the existing middle SwiGLU gate."""

import argparse
import fcntl
import gc
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_attention_terminal_transport as prior
from scripts.ifeval_run import sha, verify, write_json

REPORT = prior.external.REPORT / "midgate_adjoint"
LOCK = REPORT / "protocol.json"
WORK = prior.ROOT / "olmo31_midgate_adjoint"
MATH = prior.ROOT / "olmo31_rational_branch_scout"
MATH_LOCK = prior.BASE / "rational_branch_scout/protocol.json"
LAYER = 15
ROLES = ("adjoint", "permuted_adjoint")
read = prior.READ


def freeze():
    plan, old = prior.freeze()
    if LOCK.exists():
        rules = read(LOCK)
        for file, digest in rules["pins"].items():
            verify(Path(file), digest)
        return plan, rules
    raw = read(MATH / "math31.json")
    verify(MATH_LOCK, raw["protocol_sha256"])
    cases = prior.case_map(read(MATH_LOCK)["cases"])
    ordered = sorted((r for r in raw["rows"] if r["strict"] and len(r["tokens"]) >= 32),
                     key=lambda r: prior.digest_key(f"midgate-adjoint/{r['id']}"))
    math = [{"id": r["id"], "prompt": cases[r["id"]]["input_ids"], "question": cases[r["id"]]["question"],
             "completion": r["tokens"][:128]} for r in ordered]
    if len(math) < 16:
        raise ValueError("Insufficient naturally completed author trajectories for independent selection")
    protect = {}
    code = [r for r in old["training"] if r["domain"] == "code" and r["kind"] == "transfer"]
    for domain in ("math", "code"):
        cases = [r for r in old["training"] if r["domain"] == domain and r["kind"] == "protect"]
        protect[domain] = {"fit": cases[:4], "shadow": cases[4:]}
    # An author case used as a native success guard cannot also be a shadow target.
    guard_ids = {q["id"] for groups in protect.values() for rows in groups.values() for q in rows}
    math = [r for r in math if r["id"] not in guard_ids]
    if len(math) < 10:
        raise ValueError("Insufficient math targets independently of protection histories")
    chosen = {"fit": math[:-5], "shadow": math[-5:]}
    heldout = {k: [r["id"] for r in v[40:56]] for k, v in plan["dataset"].items()}
    source_ids = {q["id"] for q in code} | {q["id"] for q in math} | guard_ids
    if source_ids & {i for ids in heldout.values() for i in ids}:
        raise ValueError("Training sources intersect the frozen independent screen")
    paths = [Path(__file__), Path(prior.__file__), prior.LOCK, prior.external.LOCK,
             MATH_LOCK, MATH / "math31.json"]
    eval_file = Path(__file__).with_name("eval_olmo31_midgate_adjoint.py")
    if eval_file.exists():
        paths.append(eval_file)
    rules = {"pins": {str(p): sha(p) for p in paths}, "layer": LAYER,
             "anchor": old["models"][prior.FIXED], "math_teacher": old["models"]["math31"],
             "math": chosen, "code_fit": code, "protection": protect, "screen_ids": heldout,
             "fit": {"digit_window": [8, 128], "min_math_teacher_gain": .25, "min_anchor_deficit": .03125,
                     "max_anchor_deficit": 1.5, "teacher_topk": 3, "max_math_forks": 6,
                     "min_math_forks": 3, "min_code_forks": 2, "ridge": .025, "target_margin": .125,
                     "max_relative_weight_norm": .005, "guard_eigen_fraction": 1e-7},
             "gate": {"min_train_math_flips": 2, "min_train_code_flips": 1, "min_independent_math_actions": 2,
                      "min_independent_math_flips": 1, "max_independent_guard_top1_changes": 0,
                      "max_independent_guard_loss_nats": .01, "max_relative_bf16_dose_difference": .001},
             "control": "Use a fixed output-row permutation of the identical adjoint outer-product sum. Match BF16 squared displacement by weight-only bisection.",
             "scope": "Only an existing middle gate tensor changes. All earlier positions in each fitting action and observed successful fit-state positions form the input guard. Native independent shadow cases can veto deployment. After this gate, run the prelocked external IDs 40–55 with original full queue schedule. This already-published evaluation cohort is independent of fitting, not a new release-level test."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, rules)
    return plan, rules


def get_model(spec):
    for name, digest in spec["shards"].items():
        verify(Path(spec["path"]) / name, digest)
    model = prior.load_model(Path(spec["path"]), prior.GPU)
    model.requires_grad_(False)
    return model


def gate(model):
    return model.model.layers[LAYER].mlp.gate_proj


def trace(model, tokens, positions=None):
    hidden = model.model(input_ids=torch.tensor([tokens], device=prior.GPU), use_cache=False).last_hidden_state[0]
    return model.lm_head(hidden if positions is None else hidden[positions]).float()


def numeric_positions(case, tokenizer, config):
    positions = []
    start, stop = config["digit_window"]
    for i, token in enumerate(case["completion"][:stop]):
        if i < start or not re.fullmatch(r"\s*[0-9]+", tokenizer.decode([token], skip_special_tokens=False)):
            continue
        before = tokenizer.decode(case["completion"][max(0, i - 12):i], skip_special_tokens=False)
        if re.search(r"[=+*/]|\\(?:times|cdot|frac|sqrt|div)", before):
            positions.append(i)
    return positions


@torch.no_grad()
def math_proposals(teacher, cases, tokenizer, config):
    out = {}
    with olmo_layer_rope(teacher):
        for case in cases:
            slots = numeric_positions(case, tokenizer, config)
            if slots:
                positions = [len(case["prompt"]) + i - 1 for i in slots]
                scores = trace(teacher, case["prompt"] + case["completion"][:slots[-1]], positions)
                out[case["id"]] = (slots, scores.cpu())
    return out


@torch.no_grad()
def select_math(model, cases, proposals, config):
    actions = []
    for case in cases:
        if case["id"] not in proposals:
            continue
        slots, teacher = proposals[case["id"]]
        result = trace(model, case["prompt"] + case["completion"][:slots[-1]], [len(case["prompt"]) + i - 1 for i in slots]).cpu()
        for idx, i in enumerate(slots):
            want = case["completion"][i]
            avoid = int(result[idx].argmax())
            now = float(result[idx, want] - result[idx, avoid])
            donor = float(teacher[idx, want] - teacher[idx, avoid])
            if not (-config["max_anchor_deficit"] <= now <= -config["min_anchor_deficit"]
                    and donor - now >= config["min_math_teacher_gain"]
                    and int((teacher[idx] > teacher[idx, want]).sum()) < config["teacher_topk"]):
                continue
            actions.append({"id": case["id"], "domain": "math", "input": case["prompt"] + case["completion"][:i],
                            "want": want, "avoid": avoid, "generated_before": i,
                            "archived_feasible_margin": donor, "base": now})
            break
    return actions


@torch.no_grad()
def select_code(model, cases):
    actions = []
    for item in cases:
        tokens = item["context"] + item["completion"]
        label = item["labels"][0]
        scores = trace(model, tokens, [-1])[0]
        avoid = int(scores.argmax())
        if avoid != label["avoid"]:
            continue
        actions.append({"id": item["id"], "domain": "code", "input": tokens,
                        "want": label["want"], "avoid": avoid, "generated_before": len(item["completion"]),
                        "base": float(scores[label["want"]] - scores[avoid])})
    return actions


@torch.no_grad()
def guard_states(model, protections):
    keys, receipts = [], []
    for domain, items in protections.items():
        for r in items:
            seq = r["context"] + r["completion"]
            positions = sorted({len(r["context"]) + x["at"] - 1 for x in r["labels"]} |
                               {len(r["context"]) + i - 1 for i in (0, 4, 12) if i <= len(r["completion"])})
            hook = gate(model).register_forward_pre_hook(lambda _, a, pos=positions: keys.append(a[0][0, pos].float()))
            try:
                logits = trace(model, seq, positions)
                receipts.append((domain, r["id"], logits))
            finally:
                hook.remove()
    return torch.cat(keys), receipts


def causal_adjoint(model, item):
    keys, activations = [], []

    def hook(_, args, result):
        keys.append(args[0][0].detach().float())
        activations.append(result.requires_grad_())

    h = gate(model).register_forward_hook(hook)
    try:
        scores = trace(model, item["input"], [-1])[0]
        contrast = scores[item["want"]] - scores[item["avoid"]]
        gradient = torch.autograd.grad(contrast, activations[0])[0][0].float()
    finally:
        h.remove()
    if abs(float(contrast) - item["base"]) > .5:
        raise ValueError("A numerically incompatible common-history replay changed a fitting margin")
    return keys[0], gradient[-1], float(contrast)


def proposal(model, actions, protected, config):
    history, left, final, base = [], [], [], []
    for row in actions:
        inputs, grad, original = causal_adjoint(model, row)
        history.append(inputs[:-1])
        left.append(grad)
        final.append(inputs[-1])
        base.append(original)
    x = torch.cat([protected, *history]).double()
    norm = x.norm(dim=1).clamp_min(1e-8)
    x = x / norm[:, None]
    eigen, v = torch.linalg.eigh(x @ x.T)
    keep = eigen > eigen[-1] * config["guard_eigen_fraction"]
    basis = (v[:, keep].T @ x) / eigen[keep].sqrt()[:, None]
    current = torch.stack(final).double()
    right = current - (current @ basis.T) @ basis
    left = torch.stack(left).double()
    kernel = (right @ right.T) * (left @ left.T)
    if not torch.isfinite(kernel).all() or float(kernel.diag().mean()) <= 0:
        raise ValueError("No representable guard-compatible causal adjoint")
    goals = torch.tensor(base, dtype=torch.float64, device=prior.GPU)
    residual = (config["target_margin"] - goals).clamp_min(0)
    a = torch.linalg.solve(kernel + config["ridge"] * kernel.diag().mean() * torch.eye(len(actions), device=prior.GPU), residual)
    proof = {"guard_observed": len(x), "guard_rank": int(keep.sum()), "right_retained_fraction": (right.norm(dim=1) / current.norm(dim=1)).tolist(),
             "linear_prediction": (kernel @ a + goals).tolist(), "actual_replayed_anchor_margins": base}
    return (left.T * a).float(), right.float(), proof


@torch.no_grad()
def energy(weight, anchor):
    return float((weight.float() - anchor.float()).square().sum(dtype=torch.float64))


@torch.no_grad()
def dose_match(anchor, diff, target):
    lo, hi, best = 0., 2., None
    for _ in range(16):
        mid = (lo + hi) / 2
        weight = (anchor.float() + mid * diff).to(torch.bfloat16)
        e = energy(weight, anchor)
        if best is None or abs(e - target) < best[0]:
            best = (abs(e - target), mid, e, weight)
        if e < target:
            lo = mid
        else:
            hi = mid
    return best


@torch.no_grad()
def measurements(model, actions, guards):
    action_out = []
    for row in actions:
        logits = trace(model, row["input"], [-1])[0]
        action_out.append({"id": row["id"], "domain": row["domain"], "generated_before": row["generated_before"],
                           "base": row["base"], "margin": float(logits[row["want"]] - logits[row["avoid"]]),
                           "top1_target": int(logits.argmax()) == row["want"]})
    _, new = guard_states(model, guards)
    return action_out, new


def guard_report(old, post):
    report = []
    for (domain, key, before), (_, other, after) in zip(old, post, strict=True):
        if key != other:
            raise ValueError("Independent guard ordering changed")
        best = before.argmax(-1, keepdim=True)
        diff = before.log_softmax(-1).gather(1, best) - after.log_softmax(-1).gather(1, best)
        report.append({"id": key, "domain": domain, "positions": len(best),
                       "top1_changed": int((best[:, 0] != after.argmax(-1)).sum()), "mean_loss": float(diff.mean())})
    return report


def publish(model, rules, role, count, e):
    output = WORK / role
    output.mkdir(exist_ok=False)
    for f in Path(rules["anchor"]["path"]).iterdir():
        if f.suffix in (".json", ".jinja", ".txt") and f.name not in ("fusion.json", "source.json"):
            shutil.copyfile(f, output / f.name)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if sum(v.numel() for v in state.values()) != count:
        raise ValueError("Physical parameter count changed")
    file = output / "model.safetensors"
    save_file(state, file, metadata={"format": "pt"})
    rec = {"model": {"path": str(output), "shards": {file.name: sha(file)}}, "physical_parameters": count,
           "protocol_sha256": sha(LOCK), "dose": e, "changed_tensor": f"model.layers.{LAYER}.mlp.gate_proj.weight"}
    write_json(REPORT / f"{role}.json", rec)
    print(role, rec, flush=True)


def run(plan, rules):
    torch.set_float32_matmul_precision("highest")
    config = rules["fit"]
    criteria = rules["gate"]
    tokenizer = Tokenizer.from_file(str(Path(rules["anchor"]["path"]) / "tokenizer.json"))
    donor_tok = Tokenizer.from_file(str(Path(rules["math_teacher"]["path"]) / "tokenizer.json"))
    math = rules["math"]["fit"] + rules["math"]["shadow"]
    ids = {i for r in math for i in r["prompt"] + r["completion"]}
    if any(tokenizer.id_to_token(i) != donor_tok.id_to_token(i) for i in ids):
        raise ValueError("Common arithmetic histories contain incompatible IDs")
    teacher = get_model(rules["math_teacher"])
    teacher_capture = math_proposals(teacher, math, tokenizer, config)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    model = get_model(rules["anchor"])
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Unexpected physical anchor")
    protections = {split: {d: r[split] for d, r in rules["protection"].items()} for split in ("fit", "shadow")}
    with olmo_layer_rope(model):
        train = select_math(model, rules["math"]["fit"], teacher_capture, config)[:config["max_math_forks"]]
        shadow = select_math(model, rules["math"]["shadow"], teacher_capture, config)
        actions = select_code(model, rules["code_fit"])
        write_json(REPORT / "selection.json", {"protocol_sha256": sha(LOCK), "math_train": train,
                                                "math_shadow": shadow, "code_train": actions})
        print("eligible targets math fit/shadow and code fit", len(train), len(shadow), len(actions), flush=True)
        if len(train) < config["min_math_forks"] or len(actions) < config["min_code_forks"]:
            print("Fixed target-coverage gate failed", flush=True)
            return
        protected, _ = guard_states(model, protections["fit"])
        _, protected_shadow = guard_states(model, protections["shadow"])
        left, right, proof = proposal(model, train + actions, protected, config)
        param = gate(model).weight
        anchor = param.detach().clone()
        diff = left @ right
        cap = config["max_relative_weight_norm"] * anchor.float().norm()
        scale = float((cap / diff.norm()).clamp(max=1))
        diff *= scale
        directed = (anchor.float() + diff).to(torch.bfloat16)
        target = energy(directed, anchor)
        if target <= 0:
            raise ValueError("Directed weights are entirely below BF16 resolution")
        permutation = torch.randperm(len(left), generator=torch.Generator().manual_seed(2026121917)).to(prior.GPU)
        error, strength, realized, control = dose_match(anchor, diff[permutation], target)
        write_json(REPORT / "fit.json", {"proof": proof, "relative_weight_cap_scale": scale,
                                        "dose": target, "control_dose": realized, "control_scale": strength,
                                        "relative_dose_error": error / target, "protocol_sha256": sha(LOCK)})
        if error / target > criteria["max_relative_bf16_dose_difference"]:
            raise ValueError("Physical BF16 dose does not match the frozen tolerance")
        results = {}
        for role, weight, e in zip(ROLES, (directed, control), (target, realized), strict=True):
            with torch.no_grad():
                param.copy_(weight)
            observations, native = measurements(model, train + actions + shadow, protections["shadow"])
            results[role] = {"train": observations[:len(train)+len(actions)], "shadow": observations[len(train)+len(actions):],
                             "protection": guard_report(protected_shadow, native)}
            publish(model, rules, role, plan["parameters"], e)
        candidate = results[ROLES[0]]
        compare = results[ROLES[1]]
        train_flips = {d: sum(r["top1_target"] for r in candidate["train"] if r["domain"] == d) for d in ("math", "code")}
        shadow_flips = sum(r["top1_target"] for r in candidate["shadow"])
        control_flips = sum(r["top1_target"] for r in compare["shadow"])
        passed = bool(train_flips["math"] >= criteria["min_train_math_flips"] and train_flips["code"] >= criteria["min_train_code_flips"]
                      and len(shadow) >= criteria["min_independent_math_actions"] and shadow_flips >= criteria["min_independent_math_flips"]
                      and shadow_flips > control_flips
                      and sum(r["top1_changed"] for r in candidate["protection"]) <= criteria["max_independent_guard_top1_changes"]
                      and float(np.mean([r["mean_loss"] for r in candidate["protection"]])) <= criteria["max_independent_guard_loss_nats"])
        write_json(REPORT / "physical_gate.json", {"protocol_sha256": sha(LOCK), "passes": passed, "results": results,
                                                   "train_flips": train_flips, "shadow_flips": shadow_flips,
                                                   "control_shadow_flips": control_flips,
                                                   "backward_positions": sum(len(q["input"]) for q in train + actions)})
        print("physical shadow gate", passed, train_flips, shadow_flips, control_flips, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    args = cli.parse_args()
    plan, rules = freeze()
    print("middle gate freeze", sha(LOCK), flush=True)
    if args.action == "run":
        with prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(4)
            torch.cuda.set_device(prior.GPU)
            run(plan, rules)
