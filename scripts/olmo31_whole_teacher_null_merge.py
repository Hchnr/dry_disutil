"""Balance full Teacher-minus-anchor FFN maps on complete successful author trajectories."""

import argparse
import gc
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from scripts import olmo31_full_outcome_transfer as old_paths
from scripts import olmo31_full_path_null_merge as old_guard
from scripts import olmo31_outcome_window_writeback as old_window
from scripts import olmo31_reachable_fork_merge as reach
from drydistill.olmo_rope import olmo_layer_rope

io, trial, native = reach.io, reach.trial, reach.native
REPORT = old_guard.REPORT.parent / "whole_teacher_null_merge"
WORK = old_guard.WORK.parent / "olmo31_whole_teacher_null_merge"
LOCK = REPORT / "protocol.json"
SEED = 202612211936
MATRIX, LIMIT = old_guard.MATRIX, old_guard.LIMIT
SAMPLE, N_FIT, N_HOLD = 16, 8, 12
ROLES = {"math": "math31", "code": "code31"}


def priority(q, label):
    return hashlib.sha256(f"{SEED}/{label}/{q}".encode()).digest()


def raw_rows(path, lock):
    x = trial.read(path)
    io.verify(lock, x["protocol_sha256"])
    return {r["id"]: r for r in x["rows"]}


def code_rows(dataset, paths, protocols):
    authored, receivers, donors = {}, {}, {}
    for f in dataset:
        authored.update({q["id"]: q for q in trial.read(f)["fit"]})
    for key, phase in enumerate(("seed", "fit", "extension")):
        a, b = paths[phase]
        receivers.update(raw_rows(a, protocols[key]))
        donors.update(raw_rows(b, protocols[key]))
    return authored, receivers, donors


def accepted(x, domain):
    return x["finish"] == "eos" and (
        x["strict"] if domain == "math" else x["verdict"] == "pass"
    )


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(Path(path), digest)
        return plan
    old = old_guard.freeze()
    folder = old_guard.REPORT.parents[3]
    scout = folder / "rational_branch_scout/protocol.json"
    code_p = folder / "branch_transport/protocol.json"
    code_new = folder / "branch_transport_extension/protocol.json"
    assert scout.is_file() and code_p.is_file() and code_new.is_file()
    formal = trial.read(scout)
    transport = trial.read(code_p)
    code_inventory = [Path(transport["cohort_sources"][k]) for k in ("seed", "fit", "blind")]
    r = old_guard.WORK.parent
    m = [r / "olmo31_rational_branch_scout" / f"{k}.json" for k in ("fixed_masked", "math31")]
    c_root = r / "olmo31_fusion_branch_transport"
    x_root = r / "olmo31_fusion_branch_transport_extension"
    c = {
        "seed": [c_root / f"seed_{k}.json" for k in ("fusion", "code")],
        "fit": [c_root / f"fit_{k}.json" for k in ("fusion", "code")],
        "extension": [x_root / f"{k}.json" for k in ("fusion", "code")],
    }
    math_cases = {q["id"]: q for q in formal["cases"]}
    math_anchor, math_teacher = (raw_rows(f, scout) for f in m)
    code_cases, code_anchor, code_teacher = code_rows(code_inventory, c, [code_p, code_p, code_new])
    # Remove every previously used local construction, protected author, and detected format-only source.
    blocked = {q["id"] for rows in old["guard"].values() for q in rows} | {"math-train-algebra-0275"}
    old_local = {q["id"] for rows in old["construction"].values() for q in rows}
    tok_file = Path(old["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    fit, author = {}, {}
    for domain, catalog, teachers, anchor in (
        ("math", math_cases, math_teacher, math_anchor),
        ("code", code_cases, code_teacher, code_anchor),
    ):
        population = (set(catalog) & set(teachers) & set(anchor)) - blocked
        passing = {k for k in population if accepted(teachers[k], domain)}
        gains = {k for k in passing if not accepted(anchor[k], domain)}
        # Keep true specialist-only cases for the author gate; broad fit uses natural correct teacher traces.
        fit_keys = sorted(passing - gains - old_local, key=lambda q: priority(q, f"fit/{domain}"))[:N_FIT]
        if len(fit_keys) < N_FIT:
            fit_keys += sorted(gains - old_local, key=lambda q: priority(q, f"fit/{domain}"))[: N_FIT - len(fit_keys)]
        remaining = population - set(fit_keys)
        author_keys = sorted(remaining, key=lambda q: (q not in gains, priority(q, f"author/{domain}")))[:N_HOLD]
        if len(fit_keys) != N_FIT or len(author_keys) != N_HOLD or not (gains & set(author_keys)):
            raise ValueError(f"Insufficient genuine {domain} positive support or author controls")
        fit[domain] = [
            {
                "id": k, "input_ids": tok.encode(catalog[k]["prompt"], add_special_tokens=False).ids,
                "teacher_tokens": teachers[k]["tokens"], "teacher_stop_kind": teachers[k]["finish"],
            }
            for k in fit_keys
        ]
        author[domain] = [
            {
                **{k0: v for k0, v in catalog[k].items() if k0 in ("id", "question", "prompt", "tests", "gold")},
                "input_ids": tok.encode(catalog[k]["prompt"], add_special_tokens=False).ids,
                "archived_specialist_only": k in gains,
            }
            for k in author_keys
        ]
        for model_role in (ROLES[domain], "fixed_masked"):
            q_tok = Tokenizer.from_file(str(Path(old["models"][model_role]["path"]) / "tokenizer.json"))
            for z in fit[domain] + author[domain]:
                if q_tok.encode(catalog[z["id"]]["prompt"], add_special_tokens=False).ids != z["input_ids"]:
                    raise ValueError(f"Teacher and anchor prompt token mismatch at {z['id']}")
    paths = {
        Path(__file__), Path(old_guard.__file__), old_guard.LOCK, scout, code_p, code_new, *m, *code_inventory,
        *(p for paths in c.values() for p in paths), tok_file, Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
    }
    plan = old | {
        "pins": {str(p): io.sha(p) for p in sorted(paths)}, "author_fit": fit, "author_check": author,
        "protected": old["protected_input_positions"], "matrix": MATRIX, "seed": SEED,
        "primary": (
            "Whole last-layer down projection differences Math3.1-minus-anchor and Code3.1-minus-anchor; "
            "project both off 7211 original successful native prefix states. On complete naturally correct "
            "teacher author trajectories sample equally spaced 16 next states including the true terminal "
            "position. Measure receiving states with common original prompts and teacher-forced history. "
            "Each author has equal energy-normalized residual weight within task. Normalize the two full "
            "projected matrices in Frobenius metric then solve a two-direction simplex line with each "
            "weight >=0.15 and the original 0.4% relative displacement cap. One candidate, no outcome tuning."
        ),
        "backup": (
            "Only if the two coordinates after projection have absolute cosine >=0.98 or minimum projected "
            "matrix norm <1% of its donor norm, fit jointly to the same complete author response targets "
            "with ridge 0.02 times mean projected Gram diagonal. Keep one output-row-permuted equal actual "
            "BF16 dose control and never open blind based on a secondary alternative."
        ),
        "admission": (
            "All ten original natural author successes retained; separately held author validation has "
            "at least one strict natural EOS/functional recovery in each domain where the corresponding real "
            "teacher passed and the current anchor fails, without losing any original validation success. "
            "Then run an independently frozen fresh panel, not the already used functional_null panel."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def tensor(plan, role, device):
    spec = plan["models"][role]
    base = Path(spec["path"])
    idx = base / "model.safetensors.index.json"
    name = trial.read(idx)["weight_map"][MATRIX] if idx.is_file() else "model.safetensors"
    file = base / name
    io.verify(file, spec["shards"][name])
    with safe_open(file, framework="pt", device="cpu") as source:
        w = source.get_tensor(MATRIX)
    if tuple(w.shape) != (4096, 11008) or w.dtype != torch.bfloat16:
        raise ValueError("Whole decoder donors must share the original BF16 FFN geometry")
    return w.to(device)


@torch.inference_mode()
def source_states(model, plan, device):
    values = {}
    latest = []

    def observe(_module, args):
        latest.append(args[0])

    hook = model.model.layers[-1].mlp.down_proj.register_forward_pre_hook(observe)
    try:
        with olmo_layer_rope(model):
            for d, rows in plan["author_fit"].items():
                samples = []
                for q in rows:
                    ids = q["input_ids"] + q["teacher_tokens"]
                    n, m = len(q["input_ids"]), len(q["teacher_tokens"])
                    take = sorted({n - 1 + (m * j) // (SAMPLE - 1) for j in range(SAMPLE)})
                    latest.clear()
                    model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
                    states = latest[0][0, take].float()
                    samples.append({"id": q["id"], "n": len(take), "matrix": states, "forward_positions": len(ids)})
                values[d] = samples
                print("whole response teacher histories", d, [(q["id"], q["n"]) for q in samples], flush=True)
    finally:
        hook.remove()
    return values


@torch.no_grad()
def geometry(w, donors, guards, states):
    q, r = torch.linalg.qr(guards.T.contiguous(), mode="reduced")
    del r
    projected, retained = {}, {}
    for d, teacher in donors.items():
        delta = teacher.float() - w.float()
        original = float(delta.norm())
        projected[d] = delta - (delta @ q) @ q.T
        retained[d] = [original, float(projected[d].norm())]
    da, db = (projected[d] for d in ROLES)
    dot = float((da * db).sum(dtype=torch.float64))
    cos = dot / max(float(da.norm()) * float(db.norm()), 1e-20)
    degeneracy = abs(cos) >= 0.98 or min(kept / a for a, kept in retained.values()) < 0.01
    unit = [z / z.norm() for z in (da, db)]
    qa, qb, xy, yy = [], [], [], []
    by_role = {}
    for d, items in states.items():
        by_role[d] = []
        for row in items:
            x = row["matrix"]
            protected = x - (x @ q) @ q.T
            desired = x @ (donors[d].float() - w.float()).T
            weight = 1 / (float(desired.norm()) * len(items)**0.5)
            z, v = [x @ u.T for u in unit]
            qa.append(z.flatten() * weight)
            qb.append(v.flatten() * weight)
            yy.append(desired.flatten() * weight)
            xy.append(protected * weight)
            by_role[d].append({
                "id": row["id"], "positions": row["n"], "forward_input_positions": row["forward_positions"],
                "receiver_projected_activation_l2_fraction": float(protected.norm() / x.norm()),
                "complete_teacher_delta_response_l2": float(desired.norm()),
                "null_teacher_delta_response_l2": float((x @ projected[d].T).norm()),
            })
    y = torch.cat(yy)
    # Minimize squared relative response error: ||s(c U_math + (1-c) U_code)-Y||,
    # with one fixed global geometric amplitude giving 0.4% Frobenius motion.
    amplitude = LIMIT * float(w.float().norm())
    if degeneracy:
        x = torch.cat(xy)
        target = y.view(-1, w.shape[0])
        gram = (x @ x.T).double()
        ridge = 0.02 * float(gram.diag().mean())
        delta = torch.linalg.solve(gram + ridge * torch.eye(len(x), device=w.device), target.double()).T.float() @ x
        coeff = None
    else:
        # Coefficients use response statistics only. Function is scalar and convex before the final norm cap.
        diff, start = torch.cat(qa) - torch.cat(qb), torch.cat(qb)
        coeff = float(((y - amplitude * start) @ diff) / (amplitude * (diff @ diff)))
        coeff = min(0.85, max(0.15, coeff))
        delta = unit[0] * coeff + unit[1] * (1 - coeff)
        delta = delta * (amplitude / float(delta.norm()))
    scale = min(1.0, amplitude / float(delta.norm()))
    delta *= scale
    continuous_guard = (guards @ delta.T).square().mean().sqrt()
    physical = (w.float() + delta).bfloat16()
    energy = float((physical.float() - w.float()).square().sum(dtype=torch.float64))
    if energy <= 0:
        raise ValueError("Whole teacher projection vanished in actual BF16")
    perm = torch.randperm(w.shape[0], generator=torch.Generator(device=w.device).manual_seed(SEED), device=w.device)
    control = delta[perm]
    dose, physical_control, nonce = trial.long.selection.matched(w, control * (energy**0.5 / float(control.norm())), energy)
    if abs(dose / energy - 1.0) > 0.005:
        raise ValueError("BF16 nullspace control fails same-dose check")
    results = {
        "coefficient_math_unit_direction": coeff, "coefficient_code_unit_direction": None if coeff is None else 1 - coeff,
        "donor_projected_cosine": cos, "donor_frobenius_original_and_projected": retained,
        "whole_direction_degenerate": degeneracy, "fallback_ridge": ridge if degeneracy else None,
        "continuous_relative_motion": float(delta.norm() / w.float().norm()),
        "continuous_original_guard_response_rms": float(continuous_guard),
        "dose": {"candidate": energy, "shuffled": dose, "match": nonce},
        "per_author_donor_responses": by_role,
    }
    for name, a in (("candidate", physical), ("shuffled", physical_control)):
        update = a.float() - w.float()
        rms = (guards @ update.T).square().mean(-1).sqrt()
        results[name] = {
            "guard_bf16_response_rms_median": float(rms.median()),
            "guard_bf16_response_rms_p95": float(torch.quantile(rms, 0.95)),
            "domain_response": {},
        }
        for d, items in states.items():
            errors, alignments = [], []
            for row in items:
                x = row["matrix"]
                target = x @ (donors[d].float() - w.float()).T
                got = x @ update.T
                errors.append(float((got - target).norm() / target.norm()))
                alignments.append(float((got * target).sum() / (got.norm() * target.norm())))
            results[name]["domain_response"][d] = {
                "mean_relative_response_error": sum(errors) / len(errors),
                "mean_response_cosine": sum(alignments) / len(alignments),
            }
    return {"candidate": physical.cpu(), "shuffled": physical_control.cpu()}, results


@torch.inference_mode()
def free_run(model, tok, plan, phase):
    return {d: old_paths.captured_run(model, tok, plan, rows, d) for d, rows in plan[phase].items()}


def analyze(plan, original, base, candidate, guards):
    gains, losses, qualified_gains = {}, {}, {}
    for d, rows in candidate.items():
        gains[d] = [k for k, z in rows.items() if z["pass"] and z["finish"] == "eos" and not base[d][k]["pass"]]
        losses[d] = [k for k, z in rows.items() if base[d][k]["pass"] and not z["pass"]]
        support = {z["id"] for z in plan["author_check"][d] if z["archived_specialist_only"]}
        qualified_gains[d] = sorted(support & set(gains[d]))
    dropped = [
        k for d, rows in guards.items() for k, z in rows.items() if original[d][k]["pass"] and not z["pass"]
    ]
    return {
        "qualified": not dropped and not any(losses.values()) and all(qualified_gains.values()),
        "original_guard_losses": dropped, "validation_gains": gains, "validation_losses": losses,
        "specialist_supported_gains": qualified_gains,
        "guard_identical_native_trajectories": {
            d: sum(original[d][k]["pass"] and reach.equal_path(original[d][k], z) for k, z in rows.items())
            for d, rows in guards.items()
        },
        "author_score": {d: sum(z["pass"] for z in rows.values()) for d, rows in candidate.items()},
        "author_eos_correct": {
            d: sum(z["pass"] and z["finish"] == "eos" for z in rows.values()) for d, rows in candidate.items()
        },
    }


def run(plan, device):
    torch.set_float32_matmul_precision("highest")
    model, tok = native.load_model(plan["anchor"], device)
    original = reach.read_pinned(Path(plan["originals"]["guard"]), old_paths.LOCK)
    history = []
    for d, rows in plan["guard"].items():
        _, g, progress = old_guard.record(model, tok, plan, rows, d, original[d], history=True)
        history.extend(g)
        print("replayed original guards", d, sum(progress.values()), flush=True)
    full = torch.cat(history).float()
    del history
    if len(full) != sum(plan["protected"].values()):
        raise ValueError("Original complete native guard count drifted")
    sample = source_states(model, plan, device)
    donors = {d: tensor(plan, role, device) for d, role in ROLES.items()}
    edits, stats = geometry(model.get_parameter(MATRIX), donors, full, sample)
    io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **stats})
    print("whole teacher response selected", {k: v for k, v in stats.items() if k != "per_author_donor_responses"}, flush=True)
    del donors, full, sample
    gc.collect()
    torch.cuda.empty_cache()
    reference = free_run(model, tok, plan, "author_check")
    io.write_json(WORK / "anchor_author_raw.json", {"protocol_sha256": io.sha(LOCK), "rows": reference})
    print("anchor free author", {d: sum(x["pass"] for x in rows.values()) for d, rows in reference.items()}, flush=True)
    for role, change in edits.items():
        with torch.inference_mode():
            model.get_parameter(MATRIX).copy_(change.to(device))
        scores = free_run(model, tok, plan, "author_check")
        guards = free_run(model, tok, plan, "guard")
        result = analyze(plan, original, reference, scores, guards)
        raw = WORK / f"{role}_author_raw.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "validation": scores, "guard": guards})
        io.write_json(REPORT / f"{role}_author.json", {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw), **result})
        print("physical whole teacher author", role, result, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(trial, WORK=WORK, REPORT=REPORT, LOCK=LOCK):
        for role, changed in edits.items():
            trial.physical_copy(role, plan["anchor"], {MATRIX: changed}, {MATRIX: stats["dose"]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    p = freeze()
    print("frozen whole teacher response", io.sha(LOCK), {k: len(v) for k, v in p["author_fit"].items()}, flush=True)
    if args.action == "run":
        run(p, args.device)
