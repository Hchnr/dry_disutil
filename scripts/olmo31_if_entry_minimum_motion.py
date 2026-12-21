"""Minimum-norm guarded three-row BF16 writeback from verified native IF branches."""

import argparse
import gc
import itertools
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_if_native_entry_fit as prior

trial, io = prior.trial, prior.io
SEED, MARGIN = 202612204134, 0.5
REPORT = prior.REPORT.parent / "if_entry_minimum_motion"
WORK = prior.WORK.parent / "olmo31_if_entry_minimum_motion"
LOCK = REPORT / "protocol.json"
SHORT = (
    ("plume-lock", "Output just the exact text plume_94, no quotes or punctuation.", "plume_94"),
    (
        "paired-ten",
        "Use the exact format Answer: <number>, with no explanation. What is 140 minus 97?",
        "Answer: 43",
    ),
    ("gray-form", "Copy this one-line response word for word: Answer: gray", "Answer: gray"),
    ("count-leaves", "What is the number of a dozen leaves? Output one number and no other text.", "12"),
    (
        "no-prose-fraction",
        "Respond with the fraction 3/7 written exactly as Answer: 3/7. Include no explanation.",
        "Answer: 3/7",
    ),
)
CODE = (
    (
        "before-unique",
        "ildren_before_unique",
        "Count the occurrences of the maximum value that are immediately preceded by a smaller number. Do not count an occurrence at position zero. Return zero for an empty list.",
        [
            "assert ildren_before_unique([9,3,9,9,4,9]) == 2",
            "assert ildren_before_unique([4,4]) == 0",
            "assert ildren_before_unique([]) == 0",
        ],
        "return 0 if not xs else sum(a<b==max(xs) for a,b in zip(xs,xs[1:]))",
    ),
    (
        "valid-echo",
        "celsav_valid_echo",
        "Return each input string that consists of exactly two identical nonempty halves, preserving order and repetitions.",
        [
            "assert celsav_valid_echo(['abab','aa','aba','abcb','aa','']) == ['abab','aa','aa']",
            "assert celsav_valid_echo(['x','ab','abd']) == []",
            "assert celsav_valid_echo([]) == []",
        ],
        "return [v for v in xs if v and len(v)%2==0 and v[:len(v)//2]==v[len(v)//2:]]",
    ),
    (
        "inside-chain",
        "mulvek_inside_chain",
        "Count all consecutive triples with a strictly decreasing first-to-second value and a strictly increasing second-to-third value.",
        [
            "assert mulvek_inside_chain([4,3,9,2,8]) == 2",
            "assert mulvek_inside_chain([4,4,5,5]) == 0",
            "assert mulvek_inside_chain([]) == 0",
        ],
        "return sum(a>b<c for a,b,c in zip(xs,xs[1:],xs[2:]))",
    ),
    (
        "interval-change",
        "balren_interval_change",
        "Replace each input integer that is divisible by three with its index, and leave other entries unchanged.",
        [
            "assert balren_interval_change([3,-3,5,6]) == [0,1,5,3]",
            "assert balren_interval_change([0,1,2]) == [0,1,2]",
            "assert balren_interval_change([]) == []",
        ],
        "return [v if v%3 else i for i,v in enumerate(xs)]",
    ),
)


def freeze():
    before = prior.freeze()
    _, previous = trial.freeze()
    parent, long = trial.long.freeze()
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    source = before["model"]
    tok_path = Path(source["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    claims = trial.read(prior.REPORT / "preflight.json")
    source_raw = prior.WORK / "search.json"
    io.verify(source_raw, claims["raw_sha256"])
    raw = trial.read(source_raw)
    if set(raw["winner"]) != set(claims["selected"]) or len(raw["winner"]) != 4:
        raise ValueError("Unexpected independently verified author branch identities")
    rows_by_id = {r["id"]: r for r in before["train_math"]}
    for key, hit in raw["winner"].items():
        if (
            len(hit["forced_tokens"]) != 1
            or not hit["success"]
            or hit["finish"] != "eos"
            or raw["bare"][key]["success"]
        ):
            raise ValueError("The registered author intervention is not a successful one-action fork")
        if rows_by_id[key]["gold"] != hit["value"]:
            raise ValueError("Original author exact answer differs from frozen branch evidence")
    old_locks = (trial.long.selection.LOCK, trial.long.residual.LOCK, trial.long.clock.LOCK)
    archive = (
        list(parent["dataset"]["math"])
        + long["cases"]
        + previous["holdout"]["math"]
        + before["holdout"]["math"]
    )
    for lock in old_locks:
        archive += [r for r in trial.read(lock)["math"] if "/" in r["id"]]
    maths, history = trial.long.selection.fresh_math(
        tok, parent | {"dataset": parent["dataset"] | {"math": archive}}
    )
    direct = trial.read(io.DIRECT_CONFIG)
    _, split = io.dataset_split(direct["dataset"])
    blocked = {r["key"] for r in previous["holdout"]["ifeval"] + before["holdout"]["ifeval"]}
    for lock in old_locks + (trial.long.clock.entry.LOCK, trial.long.clock.geometry.LOCK):
        d = trial.read(lock)
        for key in ("ifeval", "ifeval_heldout"):
            blocked.update(r["key"] for r in d.get(key, []) if isinstance(r, dict))
    ranked = sorted(
        set(split["holdout"]) - blocked, key=lambda x: sha256(f"{SEED}/real/if/{x}".encode()).digest()
    )
    data = Path(direct["dataset"]["path"])
    public = {r["key"]: r for r in map(json.loads, data.read_text().splitlines())}
    ifeval = [dict(public[k], id=str(k)) for k in ranked[:8]]
    short = [{"id": k, "key": k, "prompt": q, "expected": val} for k, q, val in SHORT]
    _, chat = io.prompts(ifeval + short, direct["tokenizer"], direct["generation"])
    for row, (_, ids, _) in zip(ifeval + short, chat, strict=True):
        row["input_ids"] = ids
    programs = []
    for key, name, summary, tests, body in CODE:
        sig = f"def {name}(xs):\n"
        if check(sig + "    " + body, tests) != "pass":
            raise ValueError(f"Independent reference did not execute: {key}")
        q = f"# {summary}\n# Example: {tests[0]}\n" + sig
        programs.append(
            {
                "id": key,
                "prompt": q,
                "question": summary,
                "tests": tests,
                "input_ids": tok.encode(q, add_special_tokens=False).ids,
            }
        )
    editable = [tok.token_to_id(t) for t in ("Answer", "First", "Step")]
    if None in editable or {editable[1], editable[2]} != {
        r["forced_tokens"][0] for r in raw["winner"].values()
    }:
        raise ValueError("The new physical readout scope differs from validated actions")
    pins = (
        set(history)
        | set(old_locks)
        | {
            Path(__file__),
            Path(prior.__file__),
            Path(trial.__file__),
            tok_path,
            prior.LOCK,
            trial.LOCK,
            trial.long.LOCK,
            prior.REPORT / "preflight.json",
            source_raw,
            io.DIRECT_CONFIG,
            data,
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
        }
    )
    plan = {
        "pins": {str(p): io.sha(p) for p in sorted(pins)},
        "model": source,
        "parameters": before["parameters"],
        "stops": before["stops"],
        "seed": SEED,
        "train": [rows_by_id[k] for k in rows_by_id if k in raw["winner"]],
        "all_author_math": before["train_math"],
        "train_guard": before["train_guard"],
        "author_source": str(source_raw),
        "editable": editable,
        "target_real_margin": MARGIN,
        "holdout": {"math": maths, "code": programs, "short": short, "ifeval": ifeval},
        "method": "Minimum Frobenius movement satisfying each viable author action against all three editable rows and the largest fixed score over the rest of the true vocabulary. Real guard-null projection over all former constraints plus early and final points of each verified successful released trajectory. Solve finite KKT active sets exactly numerically, nearest-even BF16 fold and recheck.",
        "author_admission": "Every target wins by .25 actual stock BF16 logits after writeback; protected states keep exact original top action and actual full-vocabulary logit drift <=.0625; original passed author maths still pass; at least two of four validated targets newly give correct visible answer and actual EOS naturally. Blind outcomes never consulted before this test.",
        "blind_gate": "At least two new strict-EOS public MATH heldout successes, more than original IF and physical same-dose placebo, preserve every original short answer, genuine strict IFEval and program test success.",
        "control": "One deterministic signed within-row permutation of each solution update, BF16 nearest total movement of that row matched within 0.5%.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def minimum_movement(features, bounds):
    normal = features @ features.T
    size = len(bounds)
    for k in range(1, size + 1):
        for subset in itertools.combinations(range(size), k):
            rows = np.array(subset)
            active = normal[np.ix_(rows, rows)]
            try:
                multipliers = np.linalg.solve(active, bounds[rows])
            except np.linalg.LinAlgError:
                continue
            if min(multipliers) < -1e-9:
                continue
            weights = features[rows].T @ multipliers
            actual = features @ weights
            if np.all(actual >= bounds - 1e-8):
                return weights, {
                    "active": list(subset),
                    "duals": multipliers.tolist(),
                    "min_primal_slack": float((actual - bounds).min()),
                    "norm_squared": float(weights @ weights),
                }
    raise ValueError("No feasible minimum-motion certificate in the exact protected span")


def guard_prefixes(plan, baseline, routine):
    previous = {"train_guard": plan["train_guard"], "train_math": plan["all_author_math"]}
    seqs = prior.reserve_guard(previous, baseline, routine)
    for row in plan["train"]:
        path = baseline["winner"][row["id"]]["tokens"]
        for n in sorted({1, 2, 4, 8, 16, len(path) - 3, len(path) - 1, len(path)}):
            seqs.append(row["input_ids"] + path[:n])
    return seqs


def solve(model, plan, anchors, routine):
    guards = guard_prefixes(plan, anchors, routine)
    protect, guard_logits = prior.representation(model, guards)
    x, scores = prior.representation(model, [q["input_ids"] for q in plan["train"]])
    _, sv, vh = torch.linalg.svd(protect.double(), full_matrices=False)
    span = vh[sv > sv[0] * 1e-6].T.contiguous()
    xp = x.double() - (x.double() @ span) @ span.T
    _, svp, qhp = torch.linalg.svd(xp, full_matrices=False)
    v = qhp[svp > svp[0] * 1e-8].T.contiguous()
    coords = (xp @ v).cpu().numpy()
    edit = plan["editable"]
    best_fixed = scores.clone()
    best_fixed[:, edit] = -torch.inf
    best = best_fixed.argmax(-1).tolist()
    targets = [anchors["winner"][r["id"]]["forced_tokens"][0] for r in plan["train"]]
    features, bounds, pairings = [], [], []
    for i, (state, target, competitors) in enumerate(zip(coords, targets, best, strict=True)):
        for rival in [*edit, competitors]:
            if rival == target:
                continue
            feature = np.zeros((len(edit), coords.shape[1]))
            feature[edit.index(target)] += state
            if rival in edit:
                feature[edit.index(rival)] -= state
            features.append(feature.reshape(-1))
            bounds.append(MARGIN + float(scores[i, rival] - scores[i, target]))
            pairings.append([plan["train"][i]["id"], target, rival])
    flat, certificate = minimum_movement(np.array(features), np.array(bounds))
    delta = (torch.tensor(flat, device=x.device).reshape(len(edit), -1) @ v.T).float()
    original = model.lm_head.weight[edit].clone()
    candidate = (original.float() + delta).to(original.dtype)
    rng = torch.Generator(device=x.device).manual_seed(SEED)
    shuffle = torch.randperm(len(delta[0]), device=x.device, generator=rng)
    sign = torch.randint(0, 2, (len(delta[0]),), device=x.device, generator=rng) * 2 - 1
    energies, control = {}, []
    for i, token in enumerate(edit):
        actual_d = candidate[i].float() - original[i].float()
        dose = float(actual_d.square().sum(dtype=torch.float64))
        mixed, row, details = trial.long.selection.matched(original[i], delta[i, shuffle] * sign, dose)
        control.append(row)
        energies[str(token)] = {
            "candidate": dose,
            "shuffled": mixed,
            "match": details,
            "candidate_relative_row_norm": float(actual_d.norm() / original[i].float().norm()),
        }
    info = {
        "certificate": certificate | {"active_pairs": [pairings[k] for k in certificate["active"]]},
        "guard_count": len(protect),
        "guard_rank": span.shape[1],
        "author_rank": v.shape[1],
        "dose": energies,
        "best_fixed_id": dict(zip((r["id"] for r in plan["train"]), best, strict=True)),
        "all_constraint_pairs": pairings,
    }
    return original, candidate, torch.stack(control), info, guards, guard_logits, targets


def actual_gate(model, tok, plan, guards, origins, targets, source):
    _, guard_logits = prior.representation(model, guards)
    _, logits = prior.representation(model, [q["input_ids"] for q in plan["train"]])
    protection = guard_logits - origins
    moved = protection.clone()
    moved[:, plan["editable"]] = 0
    if not torch.equal(moved, torch.zeros_like(moved)):
        raise ValueError("Output scores changed in an untouched row")
    max_guard = float(protection.abs().max())
    guard_top_unchanged = bool(torch.equal(guard_logits.argmax(-1), origins.argmax(-1)))
    margin = {}
    for i, (row, target) in enumerate(zip(plan["train"], targets, strict=True)):
        values = logits[i].clone()
        val = float(values[target])
        values[target] = -torch.inf
        margin[row["id"]] = val - float(values.max())
    with decoder_layer_rope():
        dec = Decoder(model, batch=prior.BATCH, context=prior.CAP + 512)
        result = prior.branch_rollouts(dec, tok, plan, plan["all_author_math"], {})
    old_pass = {k for k, row in source["bare"].items() if row["success"]}
    new_pass = {k for k, row in result.items() if row["success"]}
    new_true = sorted((new_pass - old_pass) & source["winner"].keys())
    qualified = (
        min(margin.values()) >= 0.25
        and max_guard <= 0.0625
        and guard_top_unchanged
        and old_pass <= new_pass
        and len(new_true) >= 2
    )
    info = {
        "protocol_sha256": io.sha(LOCK),
        "actual_closed_bare_target_margin": margin,
        "max_guard_actual_full_vocab_logit_change": max_guard,
        "every_guard_top_action_unchanged": guard_top_unchanged,
        "original_correct_authors": sorted(old_pass),
        "correct_authors": sorted(new_pass),
        "recovered_verified_natural_authors": new_true,
        "qualified": qualified,
    }
    return info, result


def run(plan):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    direct = trial.read(io.DIRECT_CONFIG)
    scorer = io.prepare_scorer(direct["scorer"], direct["dataset"])
    spec = plan["model"]
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    trial.long.selection.old.verify_weights(spec)
    model = trial.prior.load_model(Path(spec["path"]), trial.prior.GPU)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Expected complete original IF parameter budget")
    author = trial.read(Path(plan["author_source"]))
    with torch.inference_mode():
        ordinary = trial.native(model, tok, plan, plan["train_guard"], "guard", scorer)
        orig, new, placebo, fit, guard, origins, targets = solve(model, plan, author, ordinary)
        io.write_json(REPORT / "fit.json", {"protocol_sha256": io.sha(LOCK), **fit})
        editable = plan["editable"]
        print("minimum row motion", fit, flush=True)
        model.lm_head.weight[editable] = new
        admit, raw = actual_gate(model, tok, plan, guard, origins, targets, author)
        io.write_json(WORK / "author_actual.json", {"protocol_sha256": io.sha(LOCK), "rows": raw})
        io.write_json(
            REPORT / "admission.json", admit | {"author_raw_sha256": io.sha(WORK / "author_actual.json")}
        )
        print("actual protected physical gate", admit, flush=True)
        if not admit["qualified"]:
            return
        changed = {}
        for name, rows in (("candidate", new), ("shuffled", placebo)):
            base = model.lm_head.weight.detach().cpu().clone()
            base[editable] = rows.cpu()
            changed[name] = base
        model.lm_head.weight[editable] = orig
        with patch.multiple(trial, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            receipts = {
                r: trial.physical_copy(r, spec, {"lm_head.weight": w}, fit["dose"])
                for r, w in changed.items()
            }
            del model
            gc.collect()
            torch.cuda.empty_cache()
            candidate = trial.prior.load_model(Path(receipts["candidate"]["model"]["path"]), trial.prior.GPU)
            if sum(p.numel() for p in candidate.parameters()) != plan["parameters"]:
                raise ValueError("Persisted physical candidate changed parameter count")
            if not torch.equal(candidate.lm_head.weight.detach().cpu(), changed["candidate"]):
                raise ValueError("Persisted physical candidate changed BF16 readout")
            repeated, released = actual_gate(candidate, tok, plan, guard, origins, targets, author)
            if admit != repeated or raw != released:
                raise ValueError("Persisted candidate did not reproduce actual feasibility gate")
            io.write_json(
                REPORT / "reloaded_admission.json",
                repeated | {"candidate_receipt_sha256": io.sha(REPORT / "candidate.json")},
            )
            arms = {"candidate": trial.record("candidate", candidate, tok, plan, scorer)}
            del candidate
            gc.collect()
            torch.cuda.empty_cache()
            for arm, data in (("if_teacher", spec), ("shuffled", receipts["shuffled"]["model"])):
                model = trial.prior.load_model(Path(data["path"]), trial.prior.GPU)
                if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
                    raise ValueError("Persisted role changed parameter count")
                if arm == "shuffled" and not torch.equal(model.lm_head.weight.detach().cpu(), changed[arm]):
                    raise ValueError("Persisted control changed BF16 readout")
                arms[arm] = trial.record(arm, model, tok, plan, scorer)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            trial.analyze(
                arms,
                {
                    "fit_sha256": io.sha(REPORT / "fit.json"),
                    "admission_sha256": io.sha(REPORT / "reloaded_admission.json"),
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    action = parser.parse_args().action
    protocol = freeze()
    print("frozen", io.sha(LOCK), flush=True)
    if action == "run":
        run(protocol)
