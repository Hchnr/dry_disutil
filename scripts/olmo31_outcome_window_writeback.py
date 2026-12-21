"""Prospective multi-teacher native window study for equal-size OLMo fusion."""

import argparse
import gc
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import olmo31_expert_branch_writeback as old

trial, io = old.support, old.io
SEED = 202612205923
REPORT = old.REPORT.parent / "outcome_window_writeback"
WORK = old.WORK.parent / "olmo31_outcome_window_writeback"
LOCK = REPORT / "protocol.json"
EDIT = (
    "model.layers.10.self_attn.o_proj",
    "model.layers.16.self_attn.o_proj",
    "model.layers.20.mlp.down_proj",
    "model.layers.26.mlp.down_proj",
)
CODES = (
    (
        "hinge-reset",
        "kalven_hinges",
        "Count segments separated by zeros that contain both a positive and a negative number. Ignore empty segments.",
        [
            "assert kalven_hinges([1,-1,0,2,3,0,-4,3,0,0,1,-2]) == 3",
            "assert kalven_hinges([0,1,0,-1,0]) == 0",
            "assert kalven_hinges([]) == 0",
        ],
        "total=0\n    plus=minus=False\n    for x in list(xs)+[0]:\n        if x==0:\n            total+=plus and minus\n            plus=minus=False\n        else:\n            plus=plus or x>0\n            minus=minus or x<0\n    return total",
    ),
    (
        "scale-jump",
        "nesmor_rise_window",
        "Return whether there exists a length-three consecutive window whose three integers form a strictly increasing arithmetic progression.",
        [
            "assert nesmor_rise_window([10,4,6,8,3])",
            "assert not nesmor_rise_window([8,6,4,9,9,9])",
            "assert not nesmor_rise_window([2,4])",
        ],
        "return any(0<b-a==c-b for a,b,c in zip(xs,xs[1:],xs[2:]))",
    ),
    (
        "reflect-two",
        "mavril_reflect",
        "If an integer occurs exactly twice, reverse the signs of both its occurrences. Leave all other integers and ordering unchanged.",
        [
            "assert mavril_reflect([2,-1,2,0,-1,3,3,3]) == [-2,1,-2,0,1,3,3,3]",
            "assert mavril_reflect([]) == []",
            "assert mavril_reflect([0,0,-4]) == [0,0,-4]",
        ],
        "return [-x if xs.count(x)==2 else x for x in xs]",
    ),
    (
        "odd-borders",
        "telmir_borders",
        "For each interior entry, include its index if the left and right adjacent entries are both odd and the entry itself is divisible by four.",
        [
            "assert telmir_borders([1,4,3,0,-1,6,3]) == [1,3]",
            "assert telmir_borders([4,3,-4,1,4]) == [2]",
            "assert telmir_borders([1,4]) == []",
        ],
        "return [i for i in range(1,len(xs)-1) if xs[i]%4==0 and xs[i-1]%2 and xs[i+1]%2]",
    ),
    (
        "next-long",
        "dervis_nextlong",
        "Return an array having one Boolean per string. At index i it indicates whether at least one string strictly longer than the current string occurs to its right.",
        [
            "assert dervis_nextlong(['a','bbb','cc','ddd']) == [True,False,True,False]",
            "assert dervis_nextlong(['abc','abc','a']) == [False,False,False]",
            "assert dervis_nextlong([]) == []",
        ],
        "return [any(len(y)>len(x) for y in xs[i+1:]) for i,x in enumerate(xs)]",
    ),
    (
        "cyclic-neighbors",
        "porvek_neighbors",
        "Keep every element whose two cyclic neighbors have different parity, preserving order. Lists shorter than three return the empty list.",
        [
            "assert porvek_neighbors([3,4,6,1]) == [3,4,6,1]",
            "assert porvek_neighbors([2,4,6]) == []",
            "assert porvek_neighbors([1,0]) == []",
        ],
        "return [x for i,x in enumerate(xs) if (xs[i-1]-xs[(i+1)%len(xs)])%2] if len(xs)>=3 else []",
    ),
    (
        "trim-leading-runs",
        "fanrel_fronts",
        "From each maximal consecutive run of the same value retain only its first item, and then retain that single item only when its original run had odd length.",
        [
            "assert fanrel_fronts([7,7,2,2,2,7,0,0,0,0,1]) == [2,7,1]",
            "assert fanrel_fronts([]) == []",
            "assert fanrel_fronts([5,5]) == []",
        ],
        "out=[]\n    i=0\n    while i<len(xs):\n        j=i+1\n        while j<len(xs) and xs[j]==xs[i]:\n            j+=1\n        if (j-i)%2:\n            out.append(xs[i])\n        i=j\n    return out",
    ),
    (
        "base-seven-mask",
        "levrun_sevens",
        "Given a list of nonnegative integers, keep numbers whose ordinary base-seven notation has exactly two nonzero digits. Return the numbers themselves in order.",
        [
            "assert levrun_sevens([0,7,8,50,57,56,49,10]) == [8,50,56,10]",
            "assert levrun_sevens([1,2,3]) == []",
            "assert levrun_sevens([48,55,400]) == [48,55]",
        ],
        "out=[]\n    for x in xs:\n        n=x\n        c=0\n        while n:\n            n,k=divmod(n,7)\n            c+=k!=0\n        if c==2:\n            out.append(x)\n    return out",
    ),
    (
        "mixed-edge",
        "vaskir_halves",
        "For each string of even positive length, retain it when its first half is different from its second and is a reversal of the second.",
        [
            "assert vaskir_halves(['abccba','abba','aaaa','abba','x','']) == ['abccba','abba','abba']",
            "assert vaskir_halves(['aa','ab','abc']) == []",
            "assert vaskir_halves([]) == []",
        ],
        "return [s for s in xs if len(s)>0 and len(s)%2==0 and s[:len(s)//2]!=s[len(s)//2:] and s==s[::-1]]",
    ),
    (
        "skip-then-sum",
        "irvan_deciles",
        "For each positive multiple of ten, include the integer quotient by 10 if no earlier positive multiple of ten had that quotient. Return a list in first appearance order.",
        [
            "assert irvan_deciles([10,21,30,10,-20,20,0,30]) == [1,3,2]",
            "assert irvan_deciles([]) == []",
            "assert irvan_deciles([-10,0,1]) == []",
        ],
        "return list(dict.fromkeys(x//10 for x in xs if x>0 and x%10==0))",
    ),
)


def ordered(values, namespace):
    return sorted(values, key=lambda q: hashlib.sha256(f"{SEED}/{namespace}/{q['id']}".encode()).digest())


def freeze():
    base = old.freeze()
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    orig, long = trial.long.freeze()
    formal = old.external.freeze()
    models = {k: base["models"][k] for k in ("fixed_masked", "math31", "code31")}
    token_file = Path(models["fixed_masked"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(token_file))
    offset = old.external.REPORT.parents[2]
    scout = offset / "rational_branch_scout/protocol.json"
    transport = offset / "branch_transport/protocol.json"
    transport_plan = trial.read(transport)
    seed_path = Path(transport_plan["cohort_sources"]["seed"])
    fit_path = Path(transport_plan["cohort_sources"]["fit"])
    approved_code = trial.read(seed_path)["fit"] + trial.read(fit_path)["fit"]
    code_targets = {"apps-train-03939", "apps-train-04018", "apps-train-02836"}
    code_train = [r for r in approved_code if r["id"] in code_targets]
    if {q["id"] for q in code_train} != code_targets:
        raise ValueError("All approved actual Code-only author supports are required")
    code_train += ordered([r for r in approved_code if r["id"] not in code_targets], "code-pilot")[:5]
    approved_math = trial.read(scout)["cases"]
    math_targets = {"math-train-algebra-0275", "math-train-number_theory-0358"}
    math_train = [r for r in approved_math if r["id"] in math_targets]
    if len(math_train) != len(math_targets):
        raise ValueError("Previously verified author math examples are unavailable")
    math_train += ordered([q for q in approved_math if q["id"] not in math_targets], "math-pilot")[:6]
    app = []
    for key, function, desc, tests, body in CODES:
        signature = f"def {function}(xs):\n"
        if check(signature + "    " + body, tests) != "pass":
            raise ValueError(f"A fresh reference implementation failed: {key}")
        text = f"# {desc}\n# Example: {tests[0]}\n" + signature
        app.append({"id": key, "question": desc, "prompt": text, "tests": tests})
    recent = list(older for older in old.REF.REPORT.glob("if_*/protocol.json"))
    excluded = (
        list(orig["dataset"]["math"])
        + list(formal["dataset"]["math"])
        + long["cases"]
        + base["holdout"]["math"]
    )
    for p in recent:
        v = trial.read(p)
        h = v.get("holdout", {})
        if not isinstance(h, dict):
            h = {}
        excluded.extend(
            r
            for r in v.get("math", []) + h.get("math", [])
            if isinstance(r, dict) and "/" in r.get("id", "") and "question" in r
        )
    pool, pins1 = trial.long.selection.fresh_math(
        tok, orig | {"dataset": orig["dataset"] | {"math": excluded}}
    )
    extra, pins2 = trial.long.selection.fresh_math(
        tok, orig | {"dataset": orig["dataset"] | {"math": excluded + pool}}
    )
    train = {"math": math_train, "code": code_train}
    held = {"math": pool + extra[:4], "code": app}
    for rows in [*train.values(), *held.values()]:
        for q in rows:
            q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
            for source in models.values():
                teacher = Tokenizer.from_file(str(Path(source["path"]) / "tokenizer.json"))
                if teacher.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]:
                    raise ValueError("Frozen common-prompt token identity fails")
    all_pins = (
        pins1
        | pins2
        | set(recent)
        | {
            Path(__file__),
            Path(old.__file__),
            old.LOCK,
            old.external.LOCK,
            scout,
            transport,
            seed_path,
            fit_path,
            token_file,
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
        }
    )
    plan = {
        "pins": {str(p): io.sha(p) for p in sorted(all_pins)},
        "models": models,
        "anchor": models["fixed_masked"],
        "parameters": formal["parameters"],
        "stops": formal["stops"],
        "train": train,
        "holdout": held,
        "batch": old.BATCH,
        "max_new": {"math": old.CAPS["math"], "code": old.CAPS["code"]},
        "source_order": {"math": ("math31", "code31"), "code": ("code31", "math31")},
        "seed": SEED,
        "intervention_depths": [4, 12],
        "actual_teachers": ["math31", "code31"],
        "fit": {
            "edit": EDIT,
            "state": "Select natural teacher-positive, anchor-negative pairs with equal raw input and actual shared history. After forcing 4 or 12 non-answer donor steps at that branch through the original cache, both anchor free continuations must naturally pass. Never let autonomous bare answers or supplied partial programs count.",
            "short_states": "First 16 route actions from distinct successful intervention continuations; all vocabulary log probability mean, two depths and teachers weighted equally. At most 3 routes per teacher. State columns include forced actions but the actual remaining continuation must be truly free and pass. Protected original naturally passing anchor output at a fixed 16-action launch window.",
            "writeback": "Compute full multi-position outcome gradients for four fixed weights V/down-independent; average directions separately by actual supplying role and supported depth, normalize four role-depth gradients jointly, add bounded guard component, take one fixed minimax local scale to target +.15 mean nats capped at .004 relative Frobenius per tensor. No per-target dynamic routing. Fixed permuted real BF16 dose comparator.",
            "admission": "At least one stable short-window route from each actual teacher. Do not cook a one-teacher entity if the other has no cross-depth support. New holdout is sealed and is then always scored on original anchor, both teachers, and both physical entities if admission holds.",
        },
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def baseline(plan, roles, device):
    with torch.inference_mode():
        for role in roles:
            model, tok = old.load_model(plan["models"][role], device)
            for phase in ("train", "holdout"):
                result = {}
                for domain, items in plan[phase].items():
                    result[domain] = old.native(model, tok, plan, items, domain, None)
                    print(
                        phase,
                        role,
                        domain,
                        sum(r["pass"] for r in result[domain].values()),
                        "/",
                        len(items),
                        flush=True,
                    )
                io.write_json(
                    WORK / f"{phase}_{role}.json",
                    {"protocol_sha256": io.sha(LOCK), "model_spec": plan["models"][role], "rows": result},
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
    frozen = freeze()
    print("frozen", io.sha(LOCK), flush=True)
    if args.action == "baseline":
        baseline(frozen, args.roles, args.device)
