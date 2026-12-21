"""Write reachable, causally confirmed B8 action changes into the native FFN."""

import argparse
import fcntl
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_final_ffn_ray as ray
from scripts import audit_olmo31_winning_prefix_splice as replay
from scripts import olmo31_ffn_tie_code_guard as old_guard
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = replay.REPORT / "physical_pair"
WORK = replay.WORK / "physical_pair"
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
ROLES = ("writeback", "reverse")
READ = replay.old.READ
LIMIT = .004
KEY = "model.layers.31.mlp.down_proj.weight"
SCALES = (.75, 1., 1.25, 1.5, 2., 3.)


def fold_id(question_id):
    return int.from_bytes(replay.old.order("splice-split-v1", question_id)[:2], "big") % 3


def freeze():
    origin = replay.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for file, digest in plan["pins"].items():
            verify(Path(file), digest)
        return plan
    fit = READ(replay.REPORT / "result.json")
    verify(replay.LOCK, fit["protocol_sha256"])
    source = READ(ray.REPORT / "result.json")
    for path, digest in source["pins"].items():
        verify(Path(path), digest)
    verify(ray.WORK / "targets.pt", source["target_records_sha256"])
    feasible = {(group, row["id"]) for group, rows in source["metrics"].items()
                for row in rows if row["eligible"] and row["pair_source_action"]}
    admitted = [(r["group"], r["id"]) for r in fit["per_question"]
                if r["stage"] == "development" and r["both_exact_archive_replays"]
                and r["dose"].get("1", {}).get("recipient_succeeds")
                and (r["group"], r["id"]) in feasible]
    if len({k[1] for k in admitted}) < 3 or not all(any(k[0].startswith(q) for k in admitted) for q in ("math", "code")):
        raise ValueError("Insufficient causally confirmed writeback cases spanning both domains")
    old = old_guard.freeze()
    guards = old["fit"][:12] + old["code_fit"][:12]
    fit_ids = {i for _, i in admitted}
    if any(fold_id(ident) == 0 for ident in fit_ids):
        raise ValueError("Unexpected archive audit in the fit")
    inputs = (Path(__file__), replay.LOCK, replay.REPORT / "result.json", ray.REPORT / "result.json",
              ray.WORK / "targets.pt", old_guard.LOCK, replay.old.LOCK)
    plan = {
        "pins": {str(p): sha(p) for p in inputs}, "target_rows": admitted, "guards": guards,
        "recipient": origin["sources"][replay.RECIPIENT], "parameters": origin["parameters"], "key": KEY,
        "fit_ridge_relative": 0.0001, "guard_ridge_relative": 0.00001, "scales": SCALES,
        "physical_relative_frobenius_limit": LIMIT, "native_guard_max_relative_rms": .001,
        "seed": replay.old.SEED,
        "scope": "Only native one-action interventions that caused a successful full continuation, came from "
                 "the preassigned development questions, and were attainable in the fixed-RMS final block. "
                 "Fit their minimum pairwise raw FFN perturbations, centered on the intact strongest teacher. "
                 "Project each writeback input against 24 unlabeled Wiki/code reference prefixes. Accept "
                 "the first physical BF16 step hitting at least 80% of development actions and the frozen "
                 "relative guard/dose limits. Match the actual BF16 Frobenius displacement of a reversed "
                 "direction with a one-dimensional bracket. Both checkpoints retain the same architecture.",
        "held_rule": "Entire opposite hash fold from the original 96 math / 48 code benchmark, both prompt "
                     "styles. Fit question IDs do not enter the held fold. Because the examples are public and "
                     "the intact teachers previously completed them, characterize this as an archive audit.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def fit_update(features, wanted, guard, guard_ridge, fit_ridge):
    x = features.double()
    g = F.normalize(guard.double(), dim=-1)
    norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    x, y = x / norm, wanted.double() / norm
    gg = g @ g.T
    gg.diagonal().add_(guard_ridge * gg.diagonal().mean())
    component = torch.linalg.solve(gg, g @ x.T).T @ g
    keep = x - component
    kernel = x @ keep.T
    kernel = (kernel + kernel.T) * .5
    kernel.diagonal().add_(fit_ridge * kernel.diagonal().mean())
    return (torch.linalg.solve(kernel, y).T @ keep).float()


def dose(base, new):
    return (new.float() - base.float()).square().sum(dtype=torch.float64).item()


def reverse_match(base, update, wanted, scale):
    low, high = 0., 2 * scale
    for _ in range(24):
        candidate = (base.float() - high * update).to(base.dtype)
        if dose(base, candidate) >= wanted:
            break
        high *= 2.
    for _ in range(25):
        middle = (low + high) * .5
        candidate = (base.float() - middle * update).to(base.dtype)
        if dose(base, candidate) < wanted:
            low = middle
        else:
            high = middle
    options = [((base.float() - s * update).to(base.dtype), s) for s in (low, high)]
    return min(options, key=lambda p: abs(dose(base, p[0]) - wanted))


def preflight(model, weight, train, guard, base_guard_output):
    features = torch.stack([row["features"] for row in train]).to(weight.device)
    skip = torch.stack([row["skip"] for row in train]).to(weight.device)
    layout = ((len(features) + 7) // 8) * 8
    padded = F.pad(features, (0, 0, 0, layout - len(features)))
    raw = F.linear(padded, weight)[:len(features)]
    block = model.model.layers[-1]
    h = model.model.norm(skip + block.post_feedforward_layernorm(raw))
    measured = model.lm_head(F.pad(h, (0, 0, 0, layout - len(features))))[:len(features)]
    target = torch.tensor([row["donor_action"] for row in train], device=measured.device)
    competitor = torch.tensor([row["recipient_action"] for row in train], device=measured.device)
    position = torch.arange(len(target), device=measured.device)
    paired = measured[position, target].float() - measured[position, competitor].float()
    y = F.linear(guard, weight).float()
    returned = (y - base_guard_output).double().square().sum() / base_guard_output.double().square().sum()
    return {"top1": int((measured.argmax(-1) == target).sum()), "total": len(target),
            "pair_margin": paired.tolist(), "guard_relative_rms": float(returned.sqrt())}


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    spec = plan["recipient"]
    root = Path(spec["path"])
    bank = torch.load(ray.WORK / "targets.pt", weights_only=True)
    by_id = {(g, r["id"]): r for g, values in bank.items() for r in values}
    train = [by_id[tuple(row)] for row in plan["target_rows"]]
    if not all(r["eligible"] for r in train):
        raise ValueError("An ineligible native state entered the fit")
    with ExitStack() as stack:
        checkpoint = Checkpoint(stack, spec)
        net = replay.old.BASE.common.load_model(root, device)
        activated = old_guard.linear.activations(net, plan["guards"])[31][1].flatten(0, 1)
        features = torch.stack([r["features"] for r in train]).to(device)
        desired = torch.stack([r["pair_proposal"].float() - r["original"].float() for r in train]).to(device)
        update = fit_update(features, desired, activated, plan["guard_ridge_relative"], plan["fit_ridge_relative"])
        base = checkpoint.tensor(KEY).to(device)
        guard_output = F.linear(activated, base).float()
        norm = base.double().square().sum().sqrt().item()
        baseline = preflight(net, base, train, activated, guard_output)
        scans, accepted, controls = [], None, None
        for s in plan["scales"]:
            trial = (base.float() + s * update).to(base.dtype)
            physical = preflight(net, trial, train, activated, guard_output)
            energy = dose(base, trial)
            relative = energy**.5 / norm
            scans.append({"scale": s, "relative_frobenius": relative, **physical})
            if (physical["top1"] >= .8 * len(train) and physical["guard_relative_rms"] <= .001 and relative <= LIMIT):
                accepted = s, trial, energy
                break
        if accepted is not None:
            chosen, target, d = accepted
            opposite, scale = reverse_match(base, update, d, chosen)
            magnitude = dose(base, opposite)
            if abs(magnitude - d) > .0025 * d:
                raise ValueError("Unable to match physical BF16 dose within a quarter percent")
            controls = {r: {
                "preflight": preflight(net, weight, train, activated, guard_output),
                "physical_displacement_square": dose(base, weight),
                "signed_scale": chosen if r == "writeback" else -scale,
            } for r, weight in zip(ROLES, (target, opposite), strict=True)}
            with patch.object(replay.old.linear.controls.writer, "WORK", WORK):
                for r, weight in zip(ROLES, (target, opposite), strict=True):
                    controls[r]["model"] = replay.old.linear.controls.writer.write_model(
                        checkpoint, {KEY: weight.cpu().contiguous()}, root, r, plan["parameters"])
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "baseline": baseline, "scales": scans,
                       "fit_actions": len(train), "guard_positions": len(activated), "checkpoints": controls})
    print("FIT", baseline, scans, flush=True)


@torch.inference_mode()
def run_model(plan, role, device):
    build = READ(BUILD)
    verify(LOCK, build["protocol_sha256"])
    if build["checkpoints"] is None:
        return
    spec = plan["recipient"] if role == "anchor" else build["checkpoints"][role]["model"]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    model = replay.old.BASE.common.load_model(root, device)
    if sum(x.numel() for x in model.parameters()) != plan["parameters"]:
        raise ValueError("The cold checkpoint does not match the fixed parameter budget")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    source = replay.freeze()
    original = READ(replay.old.CASES)
    exercises = READ(replay.ROWS)
    enrolled = {tuple(pair) for pair in plan["target_rows"]}
    receipts, data = REPORT / role, WORK / role
    receipts.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True, mode=0o700)
    for group, cases in original.items():
        proof, raw = receipts / f"{group}.json", data / f"{group}.json"
        if proof.exists():
            receipt = READ(proof)
            verify(LOCK, receipt["protocol_sha256"])
            verify(raw, receipt["raw_sha256"])
            continue
        width = (max(len(q["input_ids"]) for q in cases) + 63) // 64 * 64
        context = (width + source["limits"][group] + 127) // 128 * 128
        batch = source["batch"]
        groups = {
            "fit": [q for q in exercises[group] if (group, q["case"]["id"]) in enrolled],
            "held": [
                {"case": q, "common": [], "native_first": None, "donor_suffix": [], "foil_suffix": []}
                for q in cases if fold_id(q["id"]) == 0
            ],
        }
        with decoder_layer_rope():
            native = SpliceDecoder(model, batch=batch, physical_batch=batch, context=context, max_prompt=width)
            result = {name: replay.release(native, tokenizer, cases, group, source) for name, cases in groups.items()}
        del native
        for name, trials in groups.items():
            if set(result[name]) != {q["case"]["id"] for q in trials}:
                raise ValueError("Native causal writeback case inventory changed")
        replay.old.linear.controls.panel.probe.safety.reserved.write_private(raw, result)
        write_json(proof, {"protocol_sha256": sha(LOCK), "construction_sha256": sha(BUILD), "raw": str(raw),
                           "raw_sha256": sha(raw), "checkpoint": spec, "role": role,
                           "size": {part: len(r) for part, r in result.items()}})
        print(role, group, {name: (len(results), sum(r[replay.score_field(group)] for r in results.values()))
                            for name, results in result.items()}, flush=True)


def report(plan):
    build = READ(BUILD)
    verify(LOCK, build["protocol_sha256"])
    if build["checkpoints"] is None:
        return
    rng = np.random.default_rng(plan["seed"])
    official_rows = READ(replay.old.CASES)
    held, fit_audit, evidence = {}, {}, {}
    role_names = ("anchor", *ROLES, "code31")
    for group, cases in official_rows.items():
        ids = [q["id"] for q in cases if fold_id(q["id"]) == 0]
        proof_base = replay.old.REPORT / f"math31_{group}.json"
        proof_code = replay.old.REPORT / f"code_{group}.json"
        original = {}
        for role, proof in (("anchor", proof_base), ("code31", proof_code)):
            rec = READ(proof)
            verify(replay.old.LOCK, rec["protocol_sha256"])
            verify(Path(rec["raw"]), rec["raw_sha256"])
            original[role] = {q["id"]: q for q in READ(rec["raw"])["rows"]}
        trial = {}
        for role in ("anchor", *ROLES):
            p = REPORT / role / f"{group}.json"
            proof = READ(p)
            verify(LOCK, proof["protocol_sha256"])
            verify(BUILD, proof["construction_sha256"])
            verify(Path(proof["raw"]), proof["raw_sha256"])
            if sorted(READ(proof["raw"])["held"]) != sorted(ids):
                raise ValueError("Independent archive fold changed")
            trial[role] = READ(proof["raw"])
            evidence[str(p)] = sha(p)
        for part in ("held", "fit"):
            for i, row in trial["anchor"][part].items():
                if any(row[key] != original["anchor"][i][key] for key in ("tokens", "finish", "correct", "strict")):
                    raise ValueError("The unmodified archive baseline did not reproduce")
        archived_forks = {q["case"]["id"]: q for q in READ(replay.ROWS)[group]}
        fit_audit[group] = {}
        field = replay.score_field(group)
        for role in ROLES:
            cold = {}
            for i, r in trial[role]["fit"].items():
                original_fork = archived_forks[i]
                pivot = original_fork["pivot"]
                common = r["tokens"][:pivot] == original_fork["common"]
                cold[i] = {"prefix_exact": common, "source_action": common
                           and r["tokens"][pivot:pivot + 1] == original_fork["donor_suffix"][:1],
                           "successful": bool(r[field])}
            fit_audit[group][role] = cold
        held[group] = {r: np.array([trial[r]["held"][i][field] if r != "code31" else original[r][i][field]
                                   for i in ids], dtype=int) for r in role_names}
    aggregate, pairs = {}, {}
    points = {r: 0. for r in role_names}
    draws = {r: 0. for r in role_names}
    for groups in (("math_canonical", "math_reordered"), ("code_completion", "code_closed")):
        l, k = groups
        n = len(held[l]["anchor"])
        indexes = rng.integers(0, n, (30000, n))
        for r in role_names:
            pooled = (held[l][r] + held[k][r]) * .5
            points[r] += 50 * pooled.mean()
            draws[r] += 50 * pooled[indexes].mean(1)
        for g in groups:
            aggregate[g] = {"questions": n, "pass": {r: int(x.sum()) for r, x in held[g].items()}}
    best = np.maximum(draws["anchor"], draws["code31"])
    for ref in ("anchor", "reverse", "stronger_teacher"):
        distribution = best if ref == "stronger_teacher" else draws[ref]
        center = max(points["anchor"], points["code31"]) if ref == "stronger_teacher" else points[ref]
        pairs[ref] = {"point_pp": points["writeback"] - center,
                      "paired_ci95_pp": np.quantile(draws["writeback"] - distribution, [.025, .975]).tolist()}
    fit_totals = {r: {k: sum(q[k] for group in fit_audit.values() for q in group[r].values())
                     for k in ("prefix_exact", "source_action", "successful")} for r in ROLES}
    write_json(REPORT / "evaluation.json", {
        "protocol_sha256": sha(LOCK), "construction_sha256": sha(BUILD), "evidence": evidence,
        "held_by_prompt": aggregate, "held_macro_percent": points, "held_comparison": pairs,
        "fit_native": fit_audit, "fit_native_totals": fit_totals,
    })
    print("Held", points, pairs, "fit", fit_totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "construct", "report", "anchor", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    opts = cli.parse_args()
    frozen = freeze()
    for task in opts.actions:
        if task == "freeze":
            print(sha(LOCK), frozen["target_rows"], flush=True)
        elif task == "report":
            report(frozen)
        else:
            with (replay.old.linear.WORK.parent / f"cuda{opts.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{opts.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                if task == "construct":
                    construct(frozen, device)
                else:
                    run_model(frozen, task, device)
