"""Equal-size teacher writeback for exact actions shared by independent verified histories."""

import argparse
import gc
import hashlib
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check

from scripts import eval_olmo31_fusion_independent_domains as independent
from scripts import olmo31_phase_guarded_transfer as protected

prior, trial, io = protected.prior, protected.trial, protected.io
SEED = 202612210219
REPORT = protected.REPORT.parent / "shared_action_consensus"
WORK = protected.WORK.parent / "olmo31_shared_action_consensus"
LOCK = REPORT / "protocol.json"
MARGIN = 0.35
GROUPS = {
    "math": ("math-train-algebra-0275", "math-train-number_theory-0358"),
    "code": ("apps-train-03750", "apps-train-04100"),
}
NEW_PROGRAMS = (
    (
        "alternate-values",
        "tarsen_alternate_values",
        "Among values occurring exactly twice, return those whose occurrences have opposite index parity. Preserve first occurrence order.",
        [
            "assert tarsen_alternate_values([4,1,1,4,2,9,2]) == [4,1]",
            "assert tarsen_alternate_values([]) == []",
            "assert tarsen_alternate_values([1,1,1]) == []",
        ],
        "return [x for x in dict.fromkeys(xs) if xs.count(x)==2 and (xs.index(x)-len(xs)+1+xs[::-1].index(x))%2]",
    ),
    (
        "bounded-difference",
        "malkir_small_rises",
        "Return the list of positive differences of successive entries, retaining a difference only when it is less than or equal to five.",
        [
            "assert malkir_small_rises([2,8,12,10,15]) == [4,5]",
            "assert malkir_small_rises([4,4,1]) == []",
            "assert malkir_small_rises([]) == []",
        ],
        "return [b-a for a,b in zip(xs,xs[1:]) if 0<b-a<=5]",
    ),
    (
        "reverse-odd-run",
        "volkin_reverse_odd",
        "Reverse each longest consecutive run made entirely of odd integers, leaving all even entries in their original positions.",
        [
            "assert volkin_reverse_odd([9,3,2,5,7,11,4,1]) == [3,9,2,11,7,5,4,1]",
            "assert volkin_reverse_odd([]) == []",
            "assert volkin_reverse_odd([2,4]) == [2,4]",
        ],
        "out=list(xs)\n    i=0\n    while i<len(out):\n        j=i\n        while j<len(out) and out[j]%2:\n            j+=1\n        out[i:j]=out[i:j][::-1]\n        i=max(i+1,j)\n    return out",
    ),
    (
        "bounded-decimals",
        "mevrik_keep_decimals",
        "Keep exactly the negative integers whose units digit in their absolute value is either zero or one, preserving order and duplicates.",
        [
            "assert mevrik_keep_decimals([-21,-30,-11,0,-22,15,-30]) == [-21,-30,-11,-30]",
            "assert mevrik_keep_decimals([]) == []",
            "assert mevrik_keep_decimals([1,0,-2]) == []",
        ],
        "return [x for x in xs if x<0 and abs(x)%10 in (0,1)]",
    ),
    (
        "inner-strings",
        "farlen_ends_once",
        "Return all strings where the first character occurs only at the first position and the last character occurs only at the last position. A single-character string passes and an empty string fails.",
        [
            "assert farlen_ends_once(['','abca','abbc','f','oov','cbbd']) == ['abbc','f','cbbd']",
            "assert farlen_ends_once(['abc','aacc','aaa']) == ['abc']",
            "assert farlen_ends_once([]) == []",
        ],
        "return [s for s in xs if s and s.count(s[0])==1 and s.count(s[-1])==1]",
    ),
    (
        "three-inequality",
        "dolver_fall_then_fall",
        "Count length-four consecutive windows with strict decrease, then strict increase, then strict decrease between adjacent values.",
        [
            "assert dolver_fall_then_fall([3,1,4,2,5,3]) == 2",
            "assert dolver_fall_then_fall([5,5,5,5]) == 0",
            "assert dolver_fall_then_fall([]) == 0",
        ],
        "return sum(a>b<c>d for a,b,c,d in zip(xs,xs[1:],xs[2:],xs[3:]))",
    ),
    (
        "skip-tie",
        "nervek_after_valley",
        "Return one integer for each interior entry that is strictly smaller than both neighbors. The returned integer is the larger neighbor minus the entry.",
        [
            "assert nervek_after_valley([6,3,9,2,8,8,1,5]) == [6,7,7]",
            "assert nervek_after_valley([3,3,7]) == []",
            "assert nervek_after_valley([]) == []",
        ],
        "return [max(a,c)-b for a,b,c in zip(xs,xs[1:],xs[2:]) if a>b<c]",
    ),
    (
        "swap-two-rows",
        "vedrik_three_shift",
        "For each consecutive complete block of three values, rotate the block left by one position. Keep an incomplete trailing block unchanged.",
        [
            "assert vedrik_three_shift([1,2,3,4,5,6,7,8]) == [2,3,1,5,6,4,7,8]",
            "assert vedrik_three_shift([]) == []",
            "assert vedrik_three_shift([3,2]) == [3,2]",
        ],
        "out=list(xs)\n    for i in range(0,len(out)-2,3):\n        out[i:i+3]=out[i+1:i+3]+out[i:i+1]\n    return out",
    ),
)


def freeze():
    prior_plan = protected.freeze()
    original_expert = prior.old.freeze()
    old_main, long = trial.long.freeze()
    if LOCK.exists():
        plan = trial.read(LOCK)
        for p, sha in plan["pins"].items():
            io.verify(Path(p), sha)
        return plan
    exp = prior.old
    original_replay = exp.WORK / "mining.json"
    replay = trial.read(original_replay)["found"]
    discovered = {}
    for group, authors in GROUPS.items():
        items = {x["id"]: x for x in original_expert["train"][group]}
        for key in authors:
            r = replay[key]
            q = items[key]
            witness = r["raw"]
            if (
                len(r["input_ids"]) <= r["position"]
                or r["supplied_after"] != 1
                or not witness["pass"]
                or witness["finish"] != "eos"
            ):
                raise ValueError("Promoted readout support was not a fully released verified route")
            discovered[key] = {
                "id": key,
                "group": group,
                "teacher": r["teacher"],
                "target": r["positives"][0],
                "prior_anchor_competitor": r["negative"],
                "shared_context": r["input_ids"][: r["position"] + 1],
                "source_case": q,
                "teacher_completed": witness["finish"],
            }
        a, b = (discovered[k] for k in authors)
        if not a["target"] == b["target"] or a["shared_context"] == b["shared_context"]:
            raise ValueError("Expected same actual token across genuinely independent native contexts")
    formal = exp.external.freeze()
    tokens = Path(prior_plan["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokens))
    recent = list(path for path in exp.REF.REPORT.glob("if_*/protocol.json"))
    banned = (
        list(old_main["dataset"]["math"])
        + list(formal["dataset"]["math"])
        + long["cases"]
        + original_expert["holdout"]["math"]
        + prior.freeze()["holdout"]["math"]
        + prior_plan["holdout"]["math"]
    )
    blocked_ifeval = {q["key"] for q in original_expert["holdout"]["ifeval"]}
    for path in recent:
        old = trial.read(path)
        hold = old.get("holdout", {})
        hold = hold if isinstance(hold, dict) else {}
        banned += [
            q
            for q in old.get("math", []) + hold.get("math", [])
            if isinstance(q, dict) and "/" in q.get("id", "") and "question" in q
        ]
        for seq in (old.get("ifeval", []), old.get("ifeval_heldout", []), hold.get("ifeval", [])):
            blocked_ifeval.update(q["key"] for q in seq if isinstance(q, dict) and "key" in q)
    mbase = old_main | {"dataset": old_main["dataset"] | {"math": banned}}
    first, math_sources1 = trial.long.selection.fresh_math(tok, mbase)
    extra, math_sources2 = trial.long.selection.fresh_math(
        tok, mbase | {"dataset": mbase["dataset"] | {"math": banned + first}}
    )
    math = first + extra[:4]
    io.verify(independent.LBPP, independent.LBPP_SHA)
    old_external = independent.checked()
    used = {r["row"]["id"] for r in old_external["cohorts"]["code"]}
    lexical = trial.long.clock.geometry.terms
    known = {
        lexical(q["question"])
        for q in prior_plan["holdout"]["code"]
        + prior.freeze()["holdout"]["code"]
        + original_expert["holdout"]["code"]
        + original_expert["train"]["code"]
    }
    source_rows = pq.read_table(independent.LBPP).to_pylist()
    chosen = []
    ksort = lambda x: hashlib.sha256(f"{SEED}/{x}".encode()).digest()
    for raw in sorted(source_rows, key=lambda r: ksort(r["task_id"])):
        row_id = raw["task_id"]
        if row_id in used or row_id == "lbpp/python/042" or lexical(raw["instruction"].strip()) in known:
            continue
        q = independent.code_case(raw)
        if q is None:
            continue
        q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
        if len(q["input_ids"]) + exp.CAPS["code"] > 1536:
            continue
        chosen.append(q)
        if len(chosen) == 10:
            break
    lbpp_count = len(chosen)
    for key, function, text, tests, implementation in NEW_PROGRAMS:
        declaration = f"def {function}(xs):\n"
        reference = declaration + "    " + implementation
        if check(reference, tests) != "pass":
            raise ValueError(f"New independent author reference fails: {key}")
        prompt = f"# {text}\n# Example: {tests[0]}\n" + declaration
        chosen.append(
            {
                "id": key,
                "question": text,
                "prompt": prompt,
                "tests": tests,
                "input_ids": tok.encode(prompt, add_special_tokens=False).ids,
            }
        )
    io_cfg = trial.read(io.DIRECT_CONFIG)
    _, split = io.dataset_split(io_cfg["dataset"])
    raw_ifeval = Path(io_cfg["dataset"]["path"])
    pool = {r["key"]: r for r in map(__import__("json").loads, raw_ifeval.read_text().splitlines())}
    frozen_keys = sorted(set(split["holdout"]) - blocked_ifeval, key=lambda k: ksort(f"if/{k}"))[:12]
    instructions = [dict(pool[k], id=str(k)) for k in frozen_keys]
    for q in instructions:
        q["model_prompt"] = "Follow the instruction and give your response.\n\n" + q["prompt"] + "\n"
        q["input_ids"] = tok.encode(q["model_prompt"], add_special_tokens=False).ids
    panel = {"math": math, "code": chosen, "ifeval": instructions}
    for name, spec in original_expert["models"].items():
        alt = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        for queue in panel.values():
            for q in queue:
                if (
                    alt.encode(q.get("model_prompt", q["prompt"]), add_special_tokens=False).ids
                    != q["input_ids"]
                ):
                    raise ValueError(f"Model-native tokenizer mismatch: {name}")
    guard_capture = protected.WORK / "native_guard_capture.json"
    guard_preflight = protected.REPORT / "preflight.json"
    pins = (
        math_sources1
        | math_sources2
        | set(recent)
        | {
            Path(__file__),
            Path(exp.__file__),
            exp.LOCK,
            prior.LOCK,
            protected.LOCK,
            original_replay,
            tokens,
            guard_capture,
            guard_preflight,
            io.DIRECT_CONFIG,
            raw_ifeval,
            independent.LOCK,
            independent.LBPP,
            Path(independent.__file__),
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
        }
    )
    data = {
        "pins": {str(p): io.sha(p) for p in sorted(pins)},
        "seed": SEED,
        "models": original_expert["models"],
        "anchor": original_expert["anchor"],
        "parameters": original_expert["parameters"],
        "stops": original_expert["stops"],
        "holdout": panel,
        "group_targets": discovered,
        "independent_code_composition": {
            "previously_unscored_lbpp": lbpp_count,
            "new_authored": len(NEW_PROGRAMS),
        },
        "guard_source": {
            "capture": str(guard_capture),
            "preflight": str(guard_preflight),
            "items": prior_plan["guard"],
        },
        "edit": prior.EDIT,
        "target_margin": MARGIN,
        "method": "Linearized minimum norm on four existing O/down matrices. Across both contexts of an exact same real action, fix the same raw margin uplift (larger deficit needed for +.35). Preserve 30 real early/mid/EOS guard margins by zero change. Matched control solves individually varying minimum corrections for all four actions but no projection guards. Auditing actual BF16 required.",
        "stage": "On real BF16 prefill at least 3/4 shared valid targets become top including both groups; all 10 previously verified author successes still naturally succeed, and at least two verified author actions actually complete correctly/execute, with both math and code represented. Only then open new holdout. Use at most .004 relative Frobenius per tensor.",
        "scoring": "Fresh MATH strict correctness plus EOS, distinct formally unscored LBPP Python author tests, and strict published IFEval scoring under common bare four-model prompt. Primary macro MATH/code compared against max complete math/code/IF teacher per paired draw. Report IFEval protection.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, data)
    return data


def score(model, tok, plan, device, role):
    raw = trial.read(io.DIRECT_CONFIG)
    strict = io.prepare_scorer(raw["scorer"], raw["dataset"])
    result = {}
    with torch.inference_mode():
        for domain, queue in plan["holdout"].items():
            result[domain] = prior.old.native(model, tok, plan, queue, domain, strict)
            print(
                "holdout",
                role,
                domain,
                sum(x["pass"] for x in result[domain].values()),
                "/",
                len(queue),
                flush=True,
            )
    return result


def baselines(plan, roles, device):
    for role in roles:
        model, tok = prior.old.load_model(plan["models"][role], device)
        metrics = score(model, tok, plan, device, role)
        io.write_json(
            WORK / f"holdout_{role}.json",
            {"protocol_sha256": io.sha(LOCK), "model_spec": plan["models"][role], "rows": metrics},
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
        baselines(plan, args.roles, args.device)
