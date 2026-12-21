"""Project a frozen multi-teacher update away from real anchor trajectory phase margins."""

import argparse
import gc
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import olmo31_phase_guarded_transfer as exp

io, trial = exp.io, exp.trial
LOCK = exp.REPORT / "fit_protocol.json"
TIE = 0.0625


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        io.verify(exp.LOCK, plan["experiment_sha256"])
        io.verify(Path(__file__), plan["source_sha256"])
        return plan
    plan = {
        "experiment_sha256": io.sha(exp.LOCK),
        "source_sha256": io.sha(Path(__file__)),
        "native_capture": "Reproduce all anchor guard generations including actual stopped ID before taking a gradient. Only true naturally exact EOS mathematics and verified executed programs are eligible.",
        "positions": "Preserve the weakest available original greedy margin within the first 8 actions and an interior sample phase, plus the precise observed stop action for every normal-ended successful author trajectory. Candidate positions must reproduce the real expected original greedy action or be within prespecified 0.0625 logit tie.",
        "geometry": "On each of four matrices, remove the row span of all normalized protected action-vs-runner-up gradients from original two-expert BF16 update. RNE writeback matched to same original physical squared energy within .5% per tensor. No auxiliary control variants and no blind feedback.",
        "physical_admission": "The matrix rewrite must pass all original successful author prompt outputs at fixed native budgets, protected full-vocabulary margin ≥−0.0625 on captured viable states, and retain at least two of old donor-derived program recoveries on the separate author construction prompts. Recheck after reloading permanent BF16.",
    }
    io.write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def capture_native(model, tok, plan, domain, cases):
    cap = exp.prior.old.CAPS[domain]
    context = ((max(len(r["input_ids"]) for r in cases) + cap + 127) // 128) * 128
    out = {}
    with decoder_layer_rope():
        dec = Decoder(model, batch=exp.prior.old.BATCH, context=context)
        original_prefill, original_step = dec.prefill, dec.step
        for start in range(0, len(cases), exp.prior.old.BATCH):
            chunk = cases[start : start + exp.prior.old.BATCH]
            slot_of = {q["id"]: i for i, q in enumerate(chunk)}
            latest = [None] * exp.prior.old.BATCH
            witness = exp.prior.old.external.WitnessTokenizer(tok)

            def prefill(seq, slots):
                raw = original_prefill(seq, slots)
                for slot, token in zip(slots, raw.argmax(-1).tolist(), strict=True):
                    latest[slot] = token
                return raw

            def step(ids, positions):
                actual = original_step(ids, positions)
                latest[:] = actual
                return actual

            dec.prefill, dec.step = prefill, step
            batch = [(q, q["input_ids"], cap) for q in chunk]
            for q, text, length, finish in dec.generate(batch, plan["stops"], witness, lambda *_: False):
                ids = list(witness.ids)
                terminal = latest[slot_of[q["id"]]] if finish == "eos" else None
                if len(ids) != length or (finish == "eos" and terminal not in plan["stops"]):
                    raise ValueError("Actual EOS capture failed to replay the scored trajectory")
                out[q["id"]] = {
                    "tokens": ids,
                    "finish": finish,
                    "pass": exp.prior.old.score(domain, q, text, finish, None),
                    "terminal": terminal,
                }
            del dec.prefill, dec.step
    return out


def prepare(model, tok, plan, device):
    data = trial.read(exp.WORK / "guard_fixed_masked.json")
    io.verify(exp.LOCK, data["protocol_sha256"])
    guards = []
    captured = {}
    for d, rows in plan["guard"].items():
        fresh = capture_native(model, tok, plan, d, rows)
        prior = data["rows"][d]
        captured[d] = fresh
        for k, r in fresh.items():
            before = prior[k]
            if (r["tokens"], r["finish"], r["pass"]) != (before["tokens"], before["finish"], before["pass"]):
                raise ValueError(f"New EOS witness cannot reproduce fixed baseline {k}")
        for q in rows:
            truth = fresh[q["id"]]
            if not truth["pass"]:
                continue
            ids = truth["tokens"]
            n = len(ids)
            if n < 8:
                raise ValueError("Protected success has insufficient natural trajectory length")
            offset = len(q["input_ids"]) - 1
            seq = q["input_ids"] + ids
            early_candidates = sorted({p for p in (0, 1, 2, 4, 7) if p < n})
            middle_candidates = sorted({min(max(n // 2 + shift, 0), n - 1) for shift in (-4, -2, 0, 2, 4)})
            groups = [("early", early_candidates), ("interior", middle_candidates)]
            if truth["terminal"] is not None:
                groups.append(("eos", [n]))
            used = []
            with torch.no_grad(), olmo_layer_rope(model):
                inputs = torch.tensor([seq], device=device)
                hidden = model.model(input_ids=inputs, use_cache=False).last_hidden_state[0]
                for phase, candidates in groups:
                    gathered = hidden[[offset + p for p in candidates]]
                    outputs = model.lm_head(gathered).float()
                    ranked = []
                    for i, p in enumerate(candidates):
                        chosen = ids[p] if p < n else truth["terminal"]
                        values = outputs[i].clone()
                        actual = float(values[chosen])
                        values[chosen] = -torch.inf
                        opposite = int(values.argmax())
                        margin = actual - float(values[opposite])
                        if margin >= -TIE:
                            ranked.append(
                                {
                                    "phase": phase,
                                    "position": offset + p,
                                    "generated_position": p,
                                    "chosen": chosen,
                                    "competitor": opposite,
                                    "base_margin": margin,
                                }
                            )
                    if ranked:
                        used.append(min(ranked, key=lambda x: (x["base_margin"], x["generated_position"])))
                    elif phase == "eos" and d == "math":
                        used = []
                        break
            if used:
                guards.append({"id": q["id"], "domain": d, "seq": seq, "positions": used, "capture": truth})
    return guards, captured


def gradients(model, guards, device):
    model.requires_grad_(False)
    names = exp.prior.EDIT
    state = {}
    inputs = {}
    hooks = []
    gradients_by_tensor = {key: [] for key in names}
    for key in names:

        def watch(_m, args, out, name=key):
            if not out.requires_grad:
                out = out.requires_grad_(True)
            inputs[name] = args[0].detach()
            state[name] = out
            return out

        hooks.append(model.get_submodule(key).register_forward_hook(watch))
    try:
        with olmo_layer_rope(model):
            for author in guards:
                state.clear()
                inputs.clear()
                ids = torch.tensor([author["seq"]], device=device)
                hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
                entries = author["positions"]
                scores = model.lm_head(hidden[[e["position"] for e in entries]]).float()
                for i, mark in enumerate(entries):
                    value = scores[i, mark["chosen"]] - scores[i, mark["competitor"]]
                    g = torch.autograd.grad(
                        value, [state[k] for k in names], retain_graph=i + 1 < len(entries)
                    )
                    for key, signal in zip(names, g, strict=True):
                        a = inputs[key].reshape(-1, inputs[key].shape[-1]).float()
                        b = signal.reshape(-1, signal.shape[-1]).float()
                        flattened = (b.T @ a).reshape(-1)
                        norm = flattened.norm()
                        gradients_by_tensor[key].append(flattened / norm.clamp_min(1e-12))
    finally:
        for hook in hooks:
            hook.remove()
    return gradients_by_tensor


@torch.no_grad()
def projection(model, grad, plan, device):
    control = plan["physical_control"]
    candidate = {}
    record = {}
    for shard, digest in control["shards"].items():
        file = Path(control["path"]) / shard
        io.verify(file, digest)
        with safe_open(file, framework="pt", device="cpu") as source:
            for key in exp.prior.EDIT:
                name = key + ".weight"
                if name not in source.keys():
                    continue
                old = model.get_parameter(name)
                direction = (source.get_tensor(name).to(device=device).float() - old.float()).flatten()
                g = torch.stack(grad.pop(key))
                gram = (g @ g.T).double()
                lam, unit = torch.linalg.eigh(gram)
                mask = lam > lam[-1] * 1e-7
                inv = unit[:, mask]
                original_slopes = (g @ direction).double()
                projected = direction - (inv @ ((inv.T @ original_slopes) / lam[mask])).float() @ g
                actual = float(direction.square().sum(dtype=torch.float64))
                retained = float(projected.norm() / direction.norm())
                diag = {
                    "retained_fp32_direction_norm": retained,
                    "physical_original_sq_energy": actual,
                    "constraint_rank": int(mask.sum()),
                    "original_max_abs_normalized_gradient_projection": float(original_slopes.abs().max()),
                    "projected_max_abs_normalized_gradient_projection": float((g @ projected).abs().max()),
                }
                if retained < 0.505:
                    return (
                        None,
                        record | {name: diag},
                        f"Cannot match physical energy with safely projected support of {name}",
                    )
                dose, new, match = trial.long.selection.matched(old, projected.view_as(old), actual)
                rounded = (new.float() - old.float()).flatten()
                diag.update(
                    {
                        "physical_protected_sq_energy": dose,
                        "match": match,
                        "physical_max_abs_normalized_gradient_projection": float((g @ rounded).abs().max()),
                    }
                )
                candidate[name] = new.cpu()
                record[name] = diag
                del g
    if set(candidate) != {f"{k}.weight" for k in exp.prior.EDIT}:
        raise ValueError("Missing one of the four predeclared physical matrices")
    return candidate, record, None


@torch.inference_mode()
def actual_phase(model, guards, device):
    results = {}
    with olmo_layer_rope(model):
        for r in guards:
            hidden = model.model(
                input_ids=torch.tensor([r["seq"]], device=device), use_cache=False
            ).last_hidden_state[0]
            points = r["positions"]
            logits = model.lm_head(hidden[[q["position"] for q in points]]).float()
            rows = []
            for q, z in zip(points, logits, strict=True):
                chosen = q["chosen"]
                mark = float(z[chosen])
                best = int(z.argmax())
                z[chosen] = -torch.inf
                rows.append(q | {"actual_margin": mark - float(z.max()), "actual_top": best})
            results[r["id"]] = rows
    return results


@torch.inference_mode()
def guard_outcomes(model, tok, plan, guards, device):
    branches = actual_phase(model, guards, device)
    natural = {d: exp.prior.old.native(model, tok, plan, q, d, None) for d, q in plan["guard"].items()}
    source = trial.read(exp.WORK / "guard_fixed_masked.json")["rows"]
    lost = [
        k for d, rows in source.items() for k, r in rows.items() if r["pass"] and not natural[d][k]["pass"]
    ]
    past = trial.read(exp.prior.WORK / "train_fixed_masked.json")["rows"]
    about = {
        d: exp.prior.old.native(model, tok, plan, q, d, None)
        for d, q in plan["previous_fit_examples"].items()
    }
    preserved = [k for k, r in about["code"].items() if r["pass"] and not past["code"][k]["pass"]]
    smallest = min(q["actual_margin"] for a in branches.values() for q in a)
    quali = not lost and len(preserved) >= 2 and smallest >= -TIE
    return {
        "qualified": quali,
        "old_guard_lost": lost,
        "transferred_author_programs_preserved": preserved,
        "min_new_guard_full_vocab_margin": smallest,
        "actual_guard_margins": branches,
        "guard_counts": {d: sum(x["pass"] for x in q.values()) for d, q in natural.items()},
        "author_previous_fit_counts": {d: sum(x["pass"] for x in q.values()) for d, q in about.items()},
        "specific_gate": "All successful guard math/program authors passed fixed native tests; ≥2 transferred author programs; all selected protected actions remain within .0625 logits of full vocabulary top1.",
    }


def summarize(plan):
    roles = ("fixed_masked", "code31", "math31", "guarded", "unguarded")
    metrics = {}
    sets = {}
    sources = {}
    for role in roles:
        file = exp.WORK / f"holdout_{role}.json"
        data = trial.read(file)
        io.verify(exp.LOCK, data["protocol_sha256"])
        sets[role] = data["rows"]
        sources[role] = io.sha(file)
        metrics[role] = {}
        for d, cases in plan["holdout"].items():
            group = data["rows"][d]
            if {q["id"] for q in cases} != set(group):
                raise ValueError("Independent IDs differ")
            ordered = [group[q["id"]] for q in cases]
            metrics[role][d] = np.array([v["pass"] for v in ordered])
    rng = np.random.default_rng(exp.SEED)
    draws = {d: rng.integers(len(q), size=(10000, len(q))) for d, q in plan["holdout"].items()}
    arrays = {
        a: (x["math"][draws["math"]].mean(axis=-1) + x["code"][draws["code"]].mean(axis=-1)) * 0.5
        for a, x in metrics.items()
    }
    means = {a: float((x["math"].mean() + x["code"].mean()) / 2) for a, x in metrics.items()}
    differences = {}
    for k in ("fixed_masked", "unguarded", "strongest_full_teacher"):
        comp = np.maximum(arrays["code31"], arrays["math31"]) if k == "strongest_full_teacher" else arrays[k]
        point = max(means["code31"], means["math31"]) if k == "strongest_full_teacher" else means[k]
        a = arrays["guarded"] - comp
        differences[k] = {
            "point_pp": 100 * (means["guarded"] - point),
            "paired95_pp": (100 * np.quantile(a, [0.025, 0.975])).tolist(),
        }
    out = {
        "protocol_sha256": io.sha(exp.LOCK),
        "fit_protocol_sha256": io.sha(LOCK),
        "raw_sha256": sources,
        "scores": {
            r: {
                d: {
                    "passed": int(x.sum()),
                    "n": len(x),
                    "eos": sum(q["finish"] == "eos" for q in sets[r][d].values()),
                }
                for d, x in g.items()
            }
            for r, g in metrics.items()
        },
        "macro_percent": {r: 100 * x for r, x in means.items()},
        "paired": differences,
        "paired_ids": {
            r: {
                d: {
                    "gains": [
                        i for i, x in group.items() if x["pass"] and not sets["fixed_masked"][d][i]["pass"]
                    ],
                    "losses": [
                        i for i, x in group.items() if not x["pass"] and sets["fixed_masked"][d][i]["pass"]
                    ],
                    "exact_unchanged_ids": sum(
                        x["tokens"] == sets["fixed_masked"][d][i]["tokens"]
                        and x["finish"] == sets["fixed_masked"][d][i]["finish"]
                        for i, x in group.items()
                    ),
                }
                for d, group in sets[r].items()
            }
            for r in ("guarded", "unguarded")
        },
        "qualified": all(row["paired95_pp"][0] > 0 for row in differences.values()),
    }
    io.write_json(exp.REPORT / "results.json", out)
    print("independent analysis", out, flush=True)


def run(plan, device):
    torch.set_float32_matmul_precision("highest")
    net, tok = exp.prior.old.load_model(plan["anchor"], device)
    guards, captured = prepare(net, tok, plan, device)
    io.write_json(
        exp.WORK / "native_guard_capture.json", {"protocol_sha256": io.sha(exp.LOCK), "rows": captured}
    )
    preflight = {
        "fit_protocol_sha256": io.sha(LOCK),
        "capture_sha256": io.sha(exp.WORK / "native_guard_capture.json"),
        "qualified_guard_counts": Counter(r["domain"] for r in guards),
        "phase_counts": Counter(p["phase"] for r in guards for p in r["positions"]),
        "unique_guard_input_positions": sum(len(r["seq"]) for r in guards),
        "records": [{k: r[k] for k in ("id", "domain", "positions")} for r in guards],
    }
    io.write_json(exp.REPORT / "preflight.json", preflight)
    print("phase protection preflight", {k: v for k, v in preflight.items() if k != "records"}, flush=True)
    if preflight["qualified_guard_counts"]["math"] < 3 or preflight["qualified_guard_counts"]["code"] < 2:
        return
    g = gradients(net, guards, device)
    weights, stats, reason = projection(net, g, plan, device)
    io.write_json(
        exp.REPORT / "fit.json", {"fit_protocol_sha256": io.sha(LOCK), "per_tensor": stats, "failure": reason}
    )
    print("phase perturbation", stats, reason, flush=True)
    del g
    gc.collect()
    torch.cuda.empty_cache()
    if weights is None:
        return
    with torch.inference_mode():
        for k, w in weights.items():
            net.get_parameter(k).copy_(w.to(device))
        admit = guard_outcomes(net, tok, plan, guards, device)
    io.write_json(exp.REPORT / "admission.json", {"fit_protocol_sha256": io.sha(LOCK), **admit})
    print(
        "actual BF16 admission", {k: v for k, v in admit.items() if k != "actual_guard_margins"}, flush=True
    )
    if not admit["qualified"]:
        return
    del net
    gc.collect()
    torch.cuda.empty_cache()
    with patch.multiple(trial, WORK=exp.WORK, REPORT=exp.REPORT, LOCK=exp.LOCK):
        receipt = trial.physical_copy("guarded", plan["anchor"], weights, stats)
    model, tok = exp.prior.old.load_model(receipt["model"], device)
    for k, w in weights.items():
        if not torch.equal(model.get_parameter(k).detach().cpu(), w):
            raise ValueError("The reloaded BF16 edit does not match admitted in-memory actual deployment")
    tape = actual_phase(model, guards, device)
    if tape != admit["actual_guard_margins"]:
        raise ValueError("Reloaded protected phase states do not reproduce the admission")
    io.write_json(
        exp.REPORT / "reloaded_admission.json",
        {
            "protocol_sha256": io.sha(exp.LOCK),
            "admission_sha256": io.sha(exp.REPORT / "admission.json"),
            "model_receipt_sha256": io.sha(exp.REPORT / "guarded.json"),
        },
    )
    result = {}
    with torch.inference_mode():
        for d, rows in plan["holdout"].items():
            result[d] = exp.prior.old.native(model, tok, plan, rows, d, None)
            print(
                "independent guarded",
                d,
                sum(x["pass"] for x in result[d].values()),
                "/",
                len(rows),
                flush=True,
            )
    io.write_json(
        exp.WORK / "holdout_guarded.json",
        {"protocol_sha256": io.sha(exp.LOCK), "model_spec": receipt["model"], "rows": result},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "report"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    plan = exp.freeze()
    frozen = freeze()
    print("fit frozen", io.sha(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.device)
    elif args.action == "report":
        summarize(plan)
