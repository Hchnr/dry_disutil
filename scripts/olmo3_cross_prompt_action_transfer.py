"""Transfer previously certified readout actions across disjoint algorithm prompts."""

import argparse
import fcntl
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer
import torch
from transformers import GenerationConfig, StoppingCriteriaList

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_reciprocal_closed_body as closed
from scripts import olmo3_conditioned_teacher_body_transfer as conditioned
from scripts import olmo3_reciprocal_teacher_panel as old
from scripts import search_olmo3_reciprocal_teacher_paths as previous_search
from scripts.ifeval_run import sha, verify, write_json


REPORT = old.REPORT / "cross_prompt_action_transfer"
WORK = old.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
PROBE = WORK / "reused_actions.json"
RELEASES = WORK / "verified_releases.json"
OUTCOME_LOCK = REPORT / "holdout_registration.json"
ORIGINAL, PRIOR = "original_student", "prior_two_teacher"
L2, GUARDED = "family_l2", "family_guarded"
FAMILIES = ("carry", "residue")
STRATA = ("paraphrase", "substantive")
TEACHERS = ("math31", "think")
OLD_CASES = {
    "carry": "reciprocal-adapt-repeated_carry_count",
    "residue": "reciprocal-adapt-count_cross_residue_pairs",
}
READ = old.prior.READ


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    from scripts import olmo3_cross_prompt_transfer_variants as fixture

    past = old.freeze()
    prior_receipt = conditioned.REPORT / f"{old.JOINT}.json"
    prior = READ(prior_receipt)
    audit_receipt = conditioned.REPORT / "physical_audit.json"
    verify(prior_receipt, READ(audit_receipt)["model_receipt_sha256"])
    native = conditioned.WORK / "recertified_witnesses.json"
    verify(native, READ(conditioned.REPORT / "joint_fit.json")["recertified_raw_sha256"])
    witnesses = READ(native)["outcomes"]
    seed = {family: witnesses[key]["winning"]["competitive_steps"][0]["target"]
            for family, key in OLD_CASES.items()}
    tokenizer = Tokenizer.from_file(str(Path(prior["path"]) / "tokenizer.json"))
    suites = {}
    for subset, rows, group_size in (("support", fixture.SUPPORT, 2), ("holdout", fixture.HOLDOUT, 6)):
        suites[subset] = []
        for row in rows:
            item = {k: row[k] for k in ("id", "function", "tests", "heading", "family", "stratum")}
            ok, info = old.prior.CORE.panel.program_score(item, row["reference"])
            if not ok or len(set(item["tests"])) != 6:
                raise ValueError(f"Reference or assertions failed for {item['id']}: {info}")
            prompt = old.prior.code_prompt(row)
            suites[subset].append(item | {"prompt": prompt, "input_ids": tokenizer.encode(
                prompt, add_special_tokens=False).ids})
        for family in FAMILIES:
            for stratum in STRATA:
                if sum(q["family"] == family and q["stratum"] == stratum for q in suites[subset]) != group_size:
                    raise ValueError(f"Unbalanced family cohort {subset}/{family}/{stratum}")
    source_cases = {q["id"]: q for q in past["cases"]["adapt"]}
    protections = [source_cases[k] for k in OLD_CASES.values()]
    past_execution = old.prior.freeze()
    old_native = old.prior.REPORT / "native_oracles.json"
    repaired = {k for k, v in READ(old_native)["summary"].items() if v["dose"] is not None}
    protections += past_execution["old_repaired"] + [q for q in past_execution["cases"]["adapt"] if q["id"] in repaired]
    ids = [q["id"] for group in (*suites.values(), protections) for q in group]
    if len(ids) != len(set(ids)):
        raise ValueError("Support, holdout and old repair IDs overlap")
    sources = (Path(__file__), Path(fixture.__file__), old.LOCK, old.prior.LOCK, Path(closed.__file__),
               prior_receipt, audit_receipt, native, old_native, conditioned.REPORT / "joint_fit.json")
    plan = {"pins": {str(p): sha(p) for p in sources}, "sets": suites, "old_repairs": protections,
            "models": {ORIGINAL: past["baseline"], PRIOR: prior} | {k: past["models"][k] for k in TEACHERS},
            "batch": 4, "cap": 768, "teacher_cap": 384, "stops": past["stops"], "seed": seed,
            "dose_grid": [1, 2, 4, 8, 16, 32], "max_competitive": 8, "screen_cap": 256, "max_screened": 6,
            "discovery": "Only support. Try the exact old source action at the first body position (native "
                         "three-space prefix). For unresolved failures only, collect prefixed signatures "
                         "from both source teachers and test native release; no reference body as input.",
            "verification": "Freeze model receipts before any holdout rollout. Compare unchanged old action "
                            "transfer against original student, and same-witness L2 versus guarded norm fits.",
            "solver": {"margin": 0.25, "guard": 0.125, "max_rounds": 24, "row_relative_limit": 0.14,
                       "guard_covariance_weight": 16.0}}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


def open_model(plan, role, device):
    if role in TEACHERS:
        return old.open_role(plan, role, device)
    spec = plan["models"][role] if role in (ORIGINAL, PRIOR) else READ(REPORT / f"{role}.json")
    model = old.oracle.parent.open_model(spec, device)
    return model, Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))


def certify(model, tok, plan, case, natural, words, pivot, dose, donor, mode):
    original = natural["tokens"]
    if (pivot >= len(original) or pivot + dose > len(words) or
        old.oracle.common_prefix(original, words) != pivot or
        any(i >= previous_search.STUDENT_ALIAS_LIMIT for i in words[pivot:pivot+dose])):
        return None
    prefix = words[:pivot+dose]
    patcher = old.oracle.BranchPatch(case["input_ids"], original, prefix, pivot, dose)
    generated = old.oracle.generate(model, tok, case, plan, branch=patcher)[0]
    return {"source": donor, "mode": mode, "forced_count": dose, "first_different": pivot,
            "branch_words": prefix, "competitive_steps": patcher.steps, "generated": generated}


def eligible(witness, plan):
    return bool(witness and witness["generated"]["strict"] and
                0 < len(witness["competitive_steps"]) <= plan["max_competitive"])


def body_entry(case, tok, tokens):
    ending = re.compile(rf"(?m)^def\s+{re.escape(case['function'])}\s*\([^\n]*\):[ \t]*\n {{3}}\Z")
    for offset in range(1, min(len(tokens), 160)):
        if ending.search(tok.decode(tokens[:offset], skip_special_tokens=False)):
            return offset
    return None


@torch.inference_mode()
def probe(plan, device):
    model, tok = open_model(plan, PRIOR, device)
    for family, token in plan["seed"].items():
        expected = {"carry": " carry", "residue": " from"}[family]
        if tok.decode([token], skip_special_tokens=False) != expected:
            raise ValueError(f"Original teacher action changed for {family}")
    outcomes = {}
    for case in plan["sets"]["support"]:
        natural = old.oracle.generate(model, tok, case, plan)[0]
        row = {"native_single": natural, "entry": None, "seed_trial": None}
        if not natural["strict"]:
            native = natural["tokens"]
            pivot = body_entry(case, tok, native)
            row["entry"] = pivot
            if pivot is not None:
                token = plan["seed"][case["family"]]
                row["seed_trial"] = certify(model, tok, plan, case, natural, native[:pivot]+[token], pivot, 1,
                                             "math31" if case["family"] == "carry" else "think", "old_action")
        print(case["id"], "prior-pass", natural["strict"], "seed-pass", eligible(row["seed_trial"], plan), flush=True)
        outcomes[case["id"]] = row
    write_json(PROBE, {"protocol_sha256": sha(LOCK), "gpu": device.index, "outcomes": outcomes})


def remaining(plan):
    prior = READ(PROBE)
    verify(LOCK, prior["protocol_sha256"])
    return [q for q in plan["sets"]["support"] if not prior["outcomes"][q["id"]]["native_single"]["strict"]
            and not eligible(prior["outcomes"][q["id"]]["seed_trial"], plan)]


@torch.inference_mode()
def teacher(plan, role, device):
    path = WORK / f"source_{role}.json"
    cases = remaining(plan)
    rows = []
    if cases:
        model, tok = open_model(plan, role, device)
        pad = model.config.pad_token_id
        stops = set(plan["stops"])
        limits = GenerationConfig(max_new_tokens=plan["teacher_cap"], do_sample=False, pad_token_id=pad,
                                  eos_token_id=sorted(stops), use_cache=True)
        with olmo_layer_rope(model):
            for start in range(0, len(cases), plan["batch"]):
                part = cases[start:start+plan["batch"]]
                prefixes = [f"```python\n{q['heading']}\n" for q in part]
                ids = [tok.encode(q["prompt"]+"\n\n"+pre, add_special_tokens=False).ids
                       for q, pre in zip(part, prefixes, strict=True)]
                width = max(map(len, ids))
                inputs = [[pad]*(width-len(x))+x for x in ids]
                masks = [[0]*(width-len(x))+[1]*len(x) for x in ids]
                outputs = model.generate(input_ids=torch.tensor(inputs, device=device),
                    attention_mask=torch.tensor(masks, device=device), generation_config=limits,
                    stopping_criteria=StoppingCriteriaList([closed.ClosedFence(tok, width)])).tolist()
                for q, pre, inputs_row, out in zip(part, prefixes, inputs, outputs, strict=True):
                    if out[:width] != inputs_row:
                        raise ValueError("Native teacher changed its prefixed input")
                    suffix = out[width:]
                    end = next((i for i,t in enumerate(suffix) if t in stops or t == pad), None)
                    text = tok.decode(suffix[:end], skip_special_tokens=False)
                    fence = closed.ENDING.search(text)
                    ended = end is not None and suffix[end] in stops
                    code = pre + (text[:fence.end()] if fence else text)
                    good, _ = old.prior.CORE.panel.program_score(q, code)
                    rows.append({"id": q["id"], "strict": bool(good and (fence or ended)),
                                 "generated_tokens": len(suffix[:end]),
                                 "text": code, "eos": ended, "fence": bool(fence)})
    write_json(path, {"protocol_sha256": sha(LOCK), "probe_sha256": sha(PROBE), "role": role, "rows": rows})
    print(role, "valid bodies", sum(r["strict"] for r in rows), "of", len(rows), flush=True)


@torch.inference_mode()
def recertify(plan, device):
    model, tok = open_model(plan, PRIOR, device)
    outcomes = READ(PROBE)["outcomes"]
    donors = {}
    for role in TEACHERS:
        path = WORK / f"source_{role}.json"
        value = READ(path)
        verify(LOCK, value["protocol_sha256"])
        verify(PROBE, value["probe_sha256"])
        donors[role] = {r["id"]: r for r in value["rows"] if r["strict"]}
    result = {}
    for case in plan["sets"]["support"]:
        key = case["id"]
        item = outcomes[key]
        natural = item["native_single"]
        attempts = []
        winner = item["seed_trial"] if eligible(item["seed_trial"], plan) else None
        if not (winner or natural["strict"]):
            candidates = {}
            for role, collection in donors.items():
                if key not in collection:
                    continue
                teacher_ids = tok.encode(collection[key]["text"], add_special_tokens=False).ids
                words = conditioned.rebase_body(case, tok, natural["tokens"], teacher_ids)
                if words is None:
                    continue
                pivot = old.oracle.common_prefix(natural["tokens"], words)
                for dose in plan["dose_grid"]:
                    if pivot+dose <= len(words) and pivot < len(natural["tokens"]) and all(
                        i < previous_search.STUDENT_ALIAS_LIMIT for i in words[pivot:pivot+dose]
                    ):
                        prefix = tuple(words[:pivot+dose])
                        candidates.setdefault(prefix, {"branch_words": list(prefix), "pivot": pivot,
                                                        "dose": dose, "source": role})
            options = sorted(candidates.values(), key=lambda x: x["dose"])
            filtered = previous_search.prefill.screen(model, tok, case, options, plan, plan)
            for row in [x for x in options if x["dose"] == 1 or x in filtered]:
                trial = certify(model, tok, plan, case, natural, row["branch_words"], row["pivot"], row["dose"],
                                row["source"], "teacher_body")
                if trial is not None:
                    attempts.append(trial)
                if eligible(trial, plan):
                    winner = trial
                    break
        result[key] = {"native_single": natural, "seed_trial": item["seed_trial"], "attempts": attempts,
                       "winning": winner, "usable_teacher_bodies": [s for s in donors if key in donors[s]]}
        print(key, "certified", None if winner is None else (winner["source"], winner["mode"]), flush=True)
    write_json(RELEASES, {"protocol_sha256": sha(LOCK), "probe_sha256": sha(PROBE),
                          "outcomes": result, "sources": {r: sha(WORK/f"source_{r}.json") for r in TEACHERS}})
    summary = {k: {"prior_correct": r["native_single"]["strict"], "seed_attempt": r["seed_trial"] is not None,
                   "source_passes": r["usable_teacher_bodies"], "fallback_attempts": len(r["attempts"]),
                   "winner": {x: r["winning"][x] for x in ("source", "mode", "first_different", "competitive_steps")}
                             if r["winning"] else None} for k, r in result.items()}
    write_json(REPORT / "native_releases.json", {"protocol_sha256": sha(LOCK), "raw_sha256": sha(RELEASES),
                                                 "outcomes": summary})


def register():
    if OUTCOME_LOCK.exists():
        value = READ(OUTCOME_LOCK)
        for path, digest in value["pins"].items():
            verify(Path(path), digest)
        return value
    diagnosis = REPORT / "fitting.json"
    fit = READ(diagnosis)
    sealed = [REPORT / f"{role}.json" for role in fit["published"]]
    value = {"pins": {str(p): sha(p) for p in (LOCK, diagnosis, *sealed)},
             "roles": [ORIGINAL, PRIOR, *fit["published"]], "gpu": 2,
             "scope": "All fitted arms and controls fixed from support before reading holdout generations."}
    write_json(OUTCOME_LOCK, value)
    return value


def evaluate(plan, subset, device, roles):
    cases = plan["old_repairs"] if subset == "old_repairs" else plan["sets"][subset]
    for role in roles:
        path = WORK / f"{role}_{subset}.json"
        receipt = REPORT / path.name
        if receipt.exists():
            verify(path, READ(receipt)["raw_sha256"])
            if READ(receipt)["gpu"] != device.index:
                raise ValueError("Cannot silently pair generation from two devices")
            continue
        model, tokenizer = open_model(plan, role, device)
        rows = old.generate(model, tokenizer, cases, plan)
        del model
        data = {"protocol_sha256": sha(LOCK), "role": role, "subset": subset, "gpu": device.index}
        write_json(path, data | {"rows": rows})
        counts = {"strict": sum(r["strict"] for r in rows), "eos": sum(r["finish"] == "eos" for r in rows)}
        write_json(receipt, data | {"counts": counts, "raw_sha256": sha(path)})
        print(role, subset, counts, flush=True)


def compare(plan):
    registration = register()
    digest = sha(OUTCOME_LOCK)
    rng = np.random.default_rng(63732)
    summary = {}
    for subset in ("support", "holdout", "old_repairs"):
        cases = plan["old_repairs"] if subset == "old_repairs" else plan["sets"][subset]
        arms = {}
        device_ids = set()
        for role in registration["roles"]:
            path = WORK/f"{role}_{subset}.json"
            marker = READ(REPORT/path.name)
            verify(path, marker["raw_sha256"])
            value = READ(path)
            verify(LOCK, value["protocol_sha256"])
            device_ids.add(value["gpu"])
            arms[role] = value["rows"]
            if [x["id"] for x in arms[role]] != [x["id"] for x in cases]:
                raise ValueError("Frozen case IDs changed during evaluation")
        if len(device_ids) != 1:
            raise ValueError("Final comparison is not same-device paired")
        groups = {"all": list(range(len(cases)))}
        if subset != "old_repairs":
            for key, labels in (("family", FAMILIES), ("stratum", STRATA)):
                groups |= {name: [i for i, q in enumerate(cases) if q[key] == name] for name in labels}
            if subset == "holdout":
                groups |= {f"{f}_{s}": [i for i,q in enumerate(cases) if q["family"]==f and q["stratum"]==s]
                           for f in FAMILIES for s in STRATA}
        results = {}
        for group, subset_ids in groups.items():
            counts = {role: sum(rows[i]["strict"] for i in subset_ids) for role, rows in arms.items()}
            draws = rng.integers(len(subset_ids), size=(20_000, len(subset_ids)))
            contrasts = {}
            pairs = [(PRIOR, ORIGINAL)] + [(r, PRIOR) for r in registration["roles"][2:]]
            if len(registration["roles"]) == 4:
                pairs.append((GUARDED, L2))
            for a,b in pairs:
                delta = np.array([int(arms[a][i]["strict"]) - int(arms[b][i]["strict"]) for i in subset_ids])
                same = sum((arms[a][i]["tokens"], arms[a][i]["terminal"]) ==
                           (arms[b][i]["tokens"], arms[b][i]["terminal"]) for i in subset_ids)
                contrasts[f"{a}_vs_{b}"] = {"delta_pp": float(delta.mean()*100), "ci95_pp": (
                    np.quantile(100*delta[draws].mean(1), [.025, .975])).tolist(), "identical": same,
                    "wins": [cases[i]["id"] for i,d in zip(subset_ids,delta,strict=True) if d > 0],
                    "losses": [cases[i]["id"] for i,d in zip(subset_ids,delta,strict=True) if d < 0]}
            results[group] = {"n": len(subset_ids), "strict": counts,
                              "eos": {role: sum(rows[i]["finish"] == "eos" for i in subset_ids)
                                      for role, rows in arms.items()}, "contrasts": contrasts}
        summary[subset] = {"gpu": device_ids.pop(), "groups": results}
    write_json(REPORT/"paired.json", {"registration_sha256": digest, "results": summary})
    print({k: v["groups"]["all"]["strict"] for k,v in summary.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("freeze", "probe", "teacher", "certify", "register", "evaluate", "compare"))
    cli.add_argument("--role", choices=TEACHERS)
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--subset", choices=("support", "holdout", "old_repairs"))
    args = cli.parse_args()
    plan = freeze()
    if args.operation == "register":
        register()
    elif args.operation == "compare":
        compare(plan)
    elif args.operation != "freeze":
        with (old.prior.CORE.panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.operation == "probe":
                probe(plan, device)
            elif args.operation == "teacher":
                teacher(plan, args.role, device)
            elif args.operation == "certify":
                recertify(plan, device)
            else:
                evaluation = register()
                if args.subset == "holdout" and args.gpu != evaluation["gpu"]:
                    raise ValueError("Holdout must use the registered same-device setup")
                evaluate(plan, args.subset, device, evaluation["roles"])
