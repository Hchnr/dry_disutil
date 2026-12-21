"""Protect successful natural anchor phases while applying a fixed two-teacher update."""

import argparse
import gc
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import olmo31_outcome_window_writeback as prior

trial, io = prior.trial, prior.io
SEED = 202612210011
REPORT = prior.REPORT.parent / "phase_guarded_transfer"
WORK = prior.WORK.parent / "olmo31_phase_guarded_transfer"
LOCK = REPORT / "protocol.json"
PROGRAMS = (
    (
        "stable-third",
        "rovlen_everythird",
        "Visit each distinct integer in first occurrence order and return it only if its total frequency is a positive multiple of three.",
        [
            "assert rovlen_everythird([1,2,2,3,1,2,1,3]) == [1,2]",
            "assert rovlen_everythird([]) == []",
            "assert rovlen_everythird([4,4,4,4,4,4]) == [4]",
        ],
        "return [x for x in dict.fromkeys(xs) if xs.count(x)%3==0]",
    ),
    (
        "seesaw-sums",
        "peltin_seesaw",
        "Return a list with one value per pair of neighboring original entries. At even pair indices add its two entries; at odd pair indices subtract the second entry from the first.",
        [
            "assert peltin_seesaw([3,8,1,7]) == [11,7,8]",
            "assert peltin_seesaw([-2,-3,-1]) == [-5,-2]",
            "assert peltin_seesaw([9]) == []",
        ],
        "return [a-b if i%2 else a+b for i,(a,b) in enumerate(zip(xs,xs[1:]))]",
    ),
    (
        "mix-filter",
        "sovek_mixed_group",
        "Count strings with precisely two distinct lowercase ASCII letters and at least one decimal digit. Ignore all other characters.",
        [
            "assert sovek_mixed_group(['a9b','x!8y','aba','m7m','q0rs','1bc','A1bc']) == 4",
            "assert sovek_mixed_group(['aB1',' 7 ','abc9']) == 0",
            "assert sovek_mixed_group([]) == 0",
        ],
        "return sum(len({c for c in s if 'a'<=c<='z'})==2 and any('0'<=c<='9' for c in s) for s in xs)",
    ),
    (
        "positive-gap",
        "fremil_gap",
        "Given integers, find the smallest positive integer absent from the input. Ignore zero and negative values.",
        [
            "assert fremil_gap([2,4,0,1,1,-1]) == 3",
            "assert fremil_gap([]) == 1",
            "assert fremil_gap([3,2,1]) == 4",
        ],
        "n=1\n    while n in xs:\n        n+=1\n    return n",
    ),
    (
        "alternating-halves",
        "tavrik_interleave",
        "Split an even-length list into equal halves, and return the second half and first half interleaved starting with the second half. The empty list is valid.",
        [
            "assert tavrik_interleave([1,2,3,4,5,6]) == [4,1,5,2,6,3]",
            "assert tavrik_interleave([]) == []",
            "assert tavrik_interleave([9,-1]) == [-1,9]",
        ],
        "h=len(xs)//2\n    return [v for a,b in zip(xs[h:],xs[:h]) for v in (a,b)]",
    ),
    (
        "distinct-offset",
        "sarnov_payments",
        "For each positive integer in the original list, keep it only if the same list contains the integer minus two and does not contain the integer plus two. Preserve original order and duplicate occurrences.",
        [
            "assert sarnov_payments([-1,0,1,2,4,4,9]) == [1,4,4]",
            "assert sarnov_payments([0,2,4,6]) == [6]",
            "assert sarnov_payments([]) == []",
        ],
        "return [x for x in xs if x>0 and x-2 in xs and x+2 not in xs]",
    ),
    (
        "zero-floor-div",
        "karlen_floor",
        "Return the sum, for every adjacent pair with a nonzero second entry, of the first entry floor-divided by the second entry. Use Python floor-division semantics.",
        [
            "assert karlen_floor([7,2,0,-3,2,-2]) == 0",
            "assert karlen_floor([0,0,1]) == 0",
            "assert karlen_floor([-7,3]) == -3",
        ],
        "return sum(a//b for a,b in zip(xs,xs[1:]) if b)",
    ),
    (
        "prefix-greater",
        "veyrel_front_mean",
        "Return the indices from one onward where the current value is strictly greater than the arithmetic mean of all preceding values.",
        [
            "assert veyrel_front_mean([4,2,4,3,8]) == [2,4]",
            "assert veyrel_front_mean([-8,-7,-8]) == [1]",
            "assert veyrel_front_mean([]) == []",
        ],
        "return [i for i in range(1,len(xs)) if xs[i]*i>sum(xs[:i])]",
    ),
    (
        "tri-clamp",
        "bartven_clip",
        "For each consecutive triple, output the middle value clamped between the smaller and larger of the two outside values. Return one output per triple, so the length is two less when there are at least three entries.",
        [
            "assert bartven_clip([3,10,4,8,-1]) == [4,8,4]",
            "assert bartven_clip([-3,-9,-4]) == [-4]",
            "assert bartven_clip([2,1]) == []",
        ],
        "return [min(max(b,min(a,c)),max(a,c)) for a,b,c in zip(xs,xs[1:],xs[2:])]",
    ),
    (
        "odd-text",
        "monrel_skipruns",
        "For each string, retain it only if every maximal run of consecutive equal characters has odd length. The empty string qualifies. Preserve ordering.",
        [
            "assert monrel_skipruns(['','aba','abb','aaa','aaabcccd','xx']) == ['','aba','aaa','aaabcccd']",
            "assert monrel_skipruns(['zz','aa']) == []",
            "assert monrel_skipruns([]) == []",
        ],
        "out=[]\n    for s in xs:\n        i=0\n        good=True\n        while i<len(s):\n            j=i+1\n            while j<len(s) and s[i]==s[j]:\n                j+=1\n            good=good and (j-i)%2==1\n            i=j\n        if good:\n            out.append(s)\n    return out",
    ),
)


def freeze():
    previous = prior.freeze()
    if LOCK.exists():
        d = trial.read(LOCK)
        for p, h in d["pins"].items():
            io.verify(p, h)
        return d
    orig, long = trial.long.freeze()
    base = prior.old.freeze()
    ext = prior.old.external.freeze()
    token = Path(previous["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(token))
    previous_control = prior.REPORT / "candidate.json"
    control = trial.read(previous_control)
    prior_result = prior.REPORT / "results.json"
    branch_base = prior.old.external.REPORT.parents[2]
    train_math = branch_base / "rational_branch_scout/protocol.json"
    mref = trial.read(train_math)
    maths = Path("/tmp/dry_disutil_20261218/olmo31_rational_branch_scout/fixed_masked.json")
    prior_math_ids = {r["id"] for r in previous["train"]["math"]}
    candidate_math = {
        r["id"] for r in trial.read(maths)["rows"] if r["strict"] and 32 <= len(r["tokens"]) <= 1280
    }
    math_guard = prior.ordered(
        [r for r in mref["cases"] if r["id"] in candidate_math - prior_math_ids], "phase-guard-math"
    )[:6]
    archive = branch_base / "branch_transport/protocol.json"
    old_code = trial.read(archive)
    seed = Path(old_code["cohort_sources"]["seed"])
    fit = Path(old_code["cohort_sources"]["fit"])
    code_raw = [
        Path(f"/tmp/dry_disutil_20261218/olmo31_fusion_branch_transport/{k}_fusion.json")
        for k in ("seed", "fit")
    ]
    positive = {
        r["id"]
        for f in code_raw
        for r in trial.read(f)["rows"]
        if r["verdict"] == "pass" and 12 <= len(r["tokens"]) <= 255
    }
    allowed = trial.read(seed)["fit"] + trial.read(fit)["fit"]
    pres = set(r["id"] for r in previous["train"]["code"])
    code_guard = prior.ordered([r for r in allowed if r["id"] in positive - pres], "phase-guard-code")[:4]
    if len(math_guard) != 6 or len(code_guard) != 4:
        raise ValueError("Could not choose proven old author-training anchor successes")
    recent = list(prior.old.REF.REPORT.glob("if_*/protocol.json"))
    archived = (
        list(orig["dataset"]["math"])
        + list(ext["dataset"]["math"])
        + long["cases"]
        + base["holdout"]["math"]
        + previous["holdout"]["math"]
    )
    for file in recent:
        raw = trial.read(file)
        held = raw.get("holdout", {})
        held = held if isinstance(held, dict) else {}
        archived.extend(
            r
            for r in raw.get("math", []) + held.get("math", [])
            if isinstance(r, dict) and "/" in r.get("id", "") and "question" in r
        )
    held_math, p1 = trial.long.selection.fresh_math(
        tok, orig | {"dataset": orig["dataset"] | {"math": archived}}
    )
    more, p2 = trial.long.selection.fresh_math(
        tok, orig | {"dataset": orig["dataset"] | {"math": archived + held_math}}
    )
    held_code = []
    for key, func, desc, tests, body in PROGRAMS:
        sig = f"def {func}(xs):\n"
        if check(sig + "    " + body, tests) != "pass":
            raise ValueError(f"Fresh program reference failed: {key}")
        held_code.append(
            {
                "id": key,
                "question": desc,
                "prompt": f"# {desc}\n# Example: {tests[0]}\n" + sig,
                "tests": tests,
            }
        )
    guard = {"math": math_guard, "code": code_guard}
    panel = {"math": held_math + more[:4], "code": held_code}
    for queue in (guard, panel):
        for rows in queue.values():
            for r in rows:
                r["input_ids"] = tok.encode(r["prompt"], add_special_tokens=False).ids
    for role, spec in previous["models"].items():
        alt = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        for group in (guard, panel):
            for rows in group.values():
                for q in rows:
                    if alt.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]:
                        raise ValueError(f"Unequal prompt IDs for {role}")
    pins = (
        p1
        | p2
        | set(recent)
        | {
            Path(__file__),
            Path(prior.__file__),
            prior.LOCK,
            prior.REPORT / "fit.json",
            previous_control,
            train_math,
            maths,
            archive,
            seed,
            fit,
            *code_raw,
            token,
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
        }
    )
    out = {
        "pins": {str(k): io.sha(k) for k in sorted(pins)},
        "models": previous["models"],
        "physical_control": control["model"],
        "physical_control_receipt": str(previous_control),
        "anchor": previous["anchor"],
        "parameters": previous["parameters"],
        "seed": SEED,
        "stops": previous["stops"],
        "guard": guard,
        "holdout": panel,
        "previous_fit_examples": previous["train"],
        "unopened_prior_external": "Old output cases only contribute to exclusion and general rationale, never to fitting or dose.",
        "goal": "Use the fixed old positive two-expert update, guard naturally correct author math EOS and verified code trajectories at localized early, middle and final decisions, transfer in same four existing matrices by orthogonal constraint projection. Control is the same actual current teacher delta without new protection. Each tensor must match actual BF16 squared motion within 0.5%.",
        "admit": "At least three math and two program successes in the actual new calibration settings. Every certified protected author remains successful naturally, at least two of the former transferred author programs are naturally preserved as successes, selected anchor actions remain greedy up to .0625 tie tolerance on complete BF16 replay, and production parameter count unchanged. External data are never used to choose conditions or weight parameters.",
        "external": "New MATH and independently authored executable problems on the same three original models and guarded/unguarded actual physical students. Compare math exact+EOS and code execution with paired within-task bootstrap and best complete teacher selected per bootstrap. Report original utility and causal recovery separately.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, out)
    return out


def baseline(plan, roles, device):
    with torch.inference_mode():
        for role in roles:
            where = plan["physical_control"] if role == "unguarded" else plan["models"][role]
            model, tok = prior.old.load_model(where, device)
            for phase in ["guard", "holdout"] if role == "fixed_masked" else ["holdout"]:
                if phase == "holdout" and role == "unguarded" and not (REPORT / "admission.json").exists():
                    raise ValueError("The new control blind arm waits behind guarded admission")
                result = {}
                for d, items in plan[phase].items():
                    result[d] = prior.old.native(model, tok, plan, items, d, None)
                    print(
                        phase,
                        role,
                        d,
                        sum(x["pass"] for x in result[d].values()),
                        "/",
                        len(items),
                        flush=True,
                    )
                io.write_json(
                    WORK / f"{phase}_{role}.json",
                    {"protocol_sha256": io.sha(LOCK), "model_spec": where, "rows": result},
                )
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "baseline"))
    cli.add_argument("--device", default="cuda:4")
    cli.add_argument("--roles", nargs="+", default=["fixed_masked"])
    args = cli.parse_args()
    plan = freeze()
    print("frozen", io.sha(LOCK), flush=True)
    if args.action == "baseline":
        baseline(plan, args.roles, args.device)
