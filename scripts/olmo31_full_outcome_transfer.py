"""Freeze and generate true anchored near-misses and completed expert trajectories."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_shared_action_consensus as prior

exp, trial, io = prior.exp if hasattr(prior, "exp") else prior.protected, prior.trial, prior.io
SEED = 202612210431
REPORT = prior.REPORT.parent / "full_outcome_transfer"
WORK = prior.WORK.parent / "olmo31_full_outcome_transfer"
LOCK = REPORT / "protocol.json"
EDIT = (
    "model.layers.12.self_attn.o_proj",
    "model.layers.17.mlp.down_proj",
    "model.layers.23.self_attn.o_proj",
    "model.layers.26.mlp.down_proj",
)
AUTHORS = {
    "math-train-algebra-0275": "math31",
    "math-train-number_theory-0358": "math31",
    "apps-train-03939": "code31",
    "apps-train-02836": "code31",
    "apps-train-04018": "code31",
    "apps-train-04100": "if_teacher",
}
NEW_CODE = (
    (
        "fresh-excess",
        "lutrim_excess",
        "For each integer, return zero if it is between minus two and two inclusive; otherwise give its signed distance from the closest endpoint of that interval.",
        [
            "assert lutrim_excess([-5,-2,0,2,5]) == [-3,0,0,0,3]",
            "assert lutrim_excess([]) == []",
            "assert lutrim_excess([-1,3,-3]) == [0,1,-1]",
        ],
        "return [v-2 if v>2 else v+2 if v < -2 else 0 for v in xs]",
    ),
    (
        "fresh-island",
        "querdin_island",
        "Return indices of elements that are different from each available neighbor. An endpoint has one neighbor; the only element of a singleton always qualifies.",
        [
            "assert querdin_island([3,4,4,7,1,1,2]) == [0,3,6]",
            "assert querdin_island([]) == []",
            "assert querdin_island([0]) == [0]",
        ],
        "return [i for i,x in enumerate(xs) if (not i or xs[i-1]!=x) and (i+1==len(xs) or x!=xs[i+1])]",
    ),
    (
        "fresh-every-gap",
        "xenval_equal_gap",
        "Keep quantities divisible by three that have an equally distant multiple of three on both sides in the list. The distance must be positive. Preserve order and multiplicity of selected quantities.",
        [
            "assert xenval_equal_gap([9,12,15,15,21,27]) == [12,15,15,21]",
            "assert xenval_equal_gap([1,2,3,4]) == []",
            "assert xenval_equal_gap([]) == []",
        ],
        "a=set(v for v in xs if v%3==0)\n    return [v for v in xs if v in a and any(2*v-j in a for j in a if j<v)]",
    ),
    (
        "fresh-zip",
        "taurin_ziplength",
        "Return whether the lengths of consecutive strings in the input differ by exactly one everywhere. Lists with fewer than two elements satisfy the condition.",
        [
            "assert taurin_ziplength(['a','bc','a','bb','ccc'])",
            "assert not taurin_ziplength(['x','abc'])",
            "assert taurin_ziplength([])",
        ],
        "return all(abs(len(a)-len(b))==1 for a,b in zip(xs,xs[1:]))",
    ),
    (
        "fresh-largest-bucket",
        "nelvik_bucket",
        "Return the sorted indices whose input values are positive and tied for the largest positive value. Return an empty list if no input value is positive.",
        [
            "assert nelvik_bucket([0,9,8,9,-10]) == [1,3]",
            "assert nelvik_bucket([-1,0]) == []",
            "assert nelvik_bucket([]) == []",
        ],
        "return [i for i,x in enumerate(xs) if x>0 and x==max(xs)]",
    ),
    (
        "fresh-cyclic-middle",
        "ardven_cyclic_middle",
        "For lists with at least three entries, return every index whose value is the sum of the two cyclic neighbors. Shorter lists return no indices.",
        [
            "assert ardven_cyclic_middle([2,-1,3]) == [0]",
            "assert ardven_cyclic_middle([0,0,0]) == [0,1,2]",
            "assert ardven_cyclic_middle([0,0]) == []",
        ],
        "return [i for i,x in enumerate(xs) if x==xs[i-1]+xs[(i+1)%len(xs)]] if len(xs)>=3 else []",
    ),
    (
        "fresh-run-tally",
        "vulnar_run_tally",
        "Add the first value of each maximal consecutive run of equal numbers when the run has at least two elements.",
        [
            "assert vulnar_run_tally([7,7,6,1,1,1,7,7,-3,-3]) == 12",
            "assert vulnar_run_tally([]) == 0",
            "assert vulnar_run_tally([1,2,3]) == 0",
        ],
        "return sum(x for i,x in enumerate(xs[:-1]) if (i==0 or xs[i-1]!=x) and xs[i+1]==x)",
    ),
    (
        "fresh-case-toggle",
        "glevin_case_switch",
        "Retain strings that start with an uppercase ASCII letter and whose last character is a lowercase ASCII letter. Ignore empty strings and preserve the input order.",
        [
            "assert glevin_case_switch(['Apple','aBc','A9x','Z','', '1Az']) == ['Apple','A9x']",
            "assert glevin_case_switch([]) == []",
            "assert glevin_case_switch(['QQ','Aa']) == ['Aa']",
        ],
        "return [s for s in xs if s and 'A'<=s[0]<='Z' and 'a'<=s[-1]<='z']",
    ),
)


def freeze():
    previous = prior.freeze()
    guarded = prior.protected.freeze()
    seed = prior.prior.freeze()
    expert = prior.prior.old.freeze()
    p = prior.prior.old.external.freeze()
    legacy, recent = trial.long.freeze()
    if LOCK.exists():
        f = trial.read(LOCK)
        for name, sha in f["pins"].items():
            io.verify(name, sha)
        return f
    token_file = Path(previous["anchor"]["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(token_file))
    construction = {}
    for d in ("math", "code"):
        by_key = {r["id"]: r for r in expert["train"][d] + seed["train"][d]}
        construction[d] = [r for k, r in by_key.items() if k in AUTHORS]
    if {q["id"] for a in construction.values() for q in a} != set(AUTHORS):
        raise ValueError("Historical author-only seed inventory changed")
    denied = (
        list(p["dataset"]["math"])
        + list(legacy["dataset"]["math"])
        + recent["cases"]
        + expert["holdout"]["math"]
        + seed["holdout"]["math"]
        + guarded["holdout"]["math"]
        + previous["holdout"]["math"]
    )
    blocked_if = {r["key"] for r in previous["holdout"]["ifeval"] + expert["holdout"]["ifeval"]}
    recent_locks = list(prior.prior.old.REF.REPORT.glob("if_*/protocol.json"))
    for f in recent_locks:
        d = trial.read(f)
        hold = d.get("holdout", {})
        hold = hold if isinstance(hold, dict) else {}
        denied.extend(
            r
            for r in d.get("math", []) + hold.get("math", [])
            if isinstance(r, dict) and "/" in r.get("id", "") and "question" in r
        )
        for rows in (d.get("ifeval", []), d.get("ifeval_heldout", []), hold.get("ifeval", [])):
            blocked_if.update(r["key"] for r in rows if isinstance(r, dict) and "key" in r)
    orig = legacy | {"dataset": legacy["dataset"] | {"math": denied}}
    first, p1 = trial.long.selection.fresh_math(tok, orig)
    second, p2 = trial.long.selection.fresh_math(
        tok, orig | {"dataset": orig["dataset"] | {"math": denied + first}}
    )
    programs = []
    for name, fn, desc, tests, body in NEW_CODE:
        signature = f"def {fn}(xs):\n"
        if check(signature + "    " + body, tests) != "pass":
            raise ValueError(f"New external authored reference failed: {name}")
        q = f"# {desc}\n# Example: {tests[0]}\n" + signature
        programs.append({"id": name, "question": desc, "prompt": q, "tests": tests})
    config = trial.read(io.DIRECT_CONFIG)
    _, split = io.dataset_split(config["dataset"])
    raw_if = Path(config["dataset"]["path"])
    pool = {q["key"]: q for q in map(json.loads, raw_if.read_text().splitlines())}
    keys = sorted(
        set(split["holdout"]) - blocked_if, key=lambda x: hashlib.sha256(f"{SEED}/if/{x}".encode()).digest()
    )[:12]
    instructions = [
        dict(
            pool[k],
            id=str(k),
            model_prompt="Follow the instruction and give your response.\n\n" + pool[k]["prompt"] + "\n",
        )
        for k in keys
    ]
    holdout = {"math": first + second[:4], "code": programs, "ifeval": instructions}
    guard = guarded["guard"]
    models = previous["models"]
    for q in [r for g in (holdout, guard, construction) for rows in g.values() for r in rows]:
        q["input_ids"] = tok.encode(q.get("model_prompt", q["prompt"]), add_special_tokens=False).ids
    for role, spec in models.items():
        other = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        for group in (holdout, guard, construction):
            for rows in group.values():
                for q in rows:
                    if (
                        other.encode(q.get("model_prompt", q["prompt"]), add_special_tokens=False).ids
                        != q["input_ids"]
                    ):
                        raise ValueError(f"Common input mismatch: {role}/{q['id']}")
    pins = (
        p1
        | p2
        | set(recent_locks)
        | {
            Path(__file__),
            prior.LOCK,
            prior.protected.LOCK,
            prior.prior.LOCK,
            prior.prior.old.LOCK,
            token_file,
            io.DIRECT_CONFIG,
            raw_if,
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
        }
    )
    d = {
        "pins": {str(p): io.sha(p) for p in sorted(pins)},
        "seed": SEED,
        "models": models,
        "anchor": previous["anchor"],
        "parameters": previous["parameters"],
        "stops": previous["stops"],
        "construction": construction,
        "guard": guard,
        "holdout": holdout,
        "author_role": AUTHORS,
        "weights": EDIT,
        "objective": "True full teacher successful trajectory with actual EOS and actual anchor near-miss in matched input. Length-normalized full autoregressive likelihood, actual observed end action separately at .12 weight. No EOS is fabricated or assigned to truncated paths.",
        "writeback": "In four fixed internal tensors use a single minimum-norm local step to improve entire success-minus-near-miss likelihood at fixed .20 nats per teacher, with unchanged whole and terminal margins on 2 verified math and 2 verified code guard examples. Same support and actual equal BF16 per-matrix-dose positive-only matched control.",
        "gate": "At least two true expert roles represented and both domains; candidate keeps all successes among 10 original natural guard authors, recovers >=2 of the six source cases naturally, and full BF16 source gain is realized in both domains on the paired fixed trajectories. At most .004 relative Frobenius motion per tensor.",
        "blind": "No blind scores to select an update. New common bare instructions and same native model generation against complete Math/Code/IF; primary macro math strict EOS and executable code, max full source selected within each draw.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, d)
    return d


@torch.inference_mode()
def captured_run(model, tok, plan, rows, domain):
    n = prior.prior.old.CAPS[domain]
    context = ((max(len(r["input_ids"]) for r in rows) + n + 127) // 128) * 128
    result = {}
    with decoder_layer_rope():
        d = Decoder(model, batch=8, context=context)
        pre0, step0 = d.prefill, d.step
        witness = prior.prior.old.external.WitnessTokenizer(tok)
        for at in range(0, len(rows), 8):
            block = rows[at : at + 8]
            slots = {q["id"]: j for j, q in enumerate(block)}
            latest = [None] * 8

            def pre(prompt, active):
                scores = pre0(prompt, active)
                for s, x in zip(active, scores.argmax(-1).tolist(), strict=True):
                    latest[s] = x
                return scores

            def step(t, x):
                ret = step0(t, x)
                latest[:] = ret
                return ret

            d.prefill, d.step = pre, step
            try:
                items = [(q, q["input_ids"], n) for q in block]
                for q, text, length, finish in d.generate(items, plan["stops"], witness, lambda *_: False):
                    ids = list(witness.ids)
                    stop = latest[slots[q["id"]]] if finish == "eos" else None
                    if len(ids) != length or (stop is not None and stop not in plan["stops"]):
                        raise ValueError("Did not capture the exact native stop ID")
                    correct, remark = prior.prior.old.external.correct(domain, q, text)
                    strict = bool(correct and (domain != "math" or finish == "eos"))
                    result[q["id"]] = {
                        "id": q["id"],
                        "tokens": ids,
                        "text": text,
                        "finish": finish,
                        "actual_stop": stop,
                        "pass": strict,
                        "decoded_correct_without_eos": correct,
                        "answer_or_execution": remark,
                    }
            finally:
                del d.prefill, d.step
    return result


def run_baseline(plan, roles, device):
    d = trial.read(io.DIRECT_CONFIG)
    judge = io.prepare_scorer(d["scorer"], d["dataset"])
    for role in roles:
        net, tok = prior.prior.old.load_model(plan["models"][role], device)
        for phase in ("construction", "guard", "holdout"):
            vals = {}
            if phase == "guard" and role != "fixed_masked":
                continue
            for domain, items in plan[phase].items():
                if phase == "construction" and role != "fixed_masked":
                    items = [q for q in items if AUTHORS[q["id"]] == role]
                    if not items:
                        continue
                with torch.inference_mode():
                    if phase == "holdout":
                        vals[domain] = prior.prior.old.native(net, tok, plan, items, domain, judge)
                    else:
                        vals[domain] = captured_run(net, tok, plan, items, domain)
                print(
                    role,
                    phase,
                    domain,
                    sum(q["pass"] for q in vals[domain].values()),
                    "/",
                    len(items),
                    flush=True,
                )
            io.write_json(
                WORK / f"{phase}_{role}.json",
                {"protocol_sha256": io.sha(LOCK), "model_spec": plan["models"][role], "rows": vals},
            )
        del net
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
        run_baseline(plan, args.roles, args.device)
