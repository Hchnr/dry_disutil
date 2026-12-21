"""Sealed original arithmetic pairs with identical facts and varied fact distance."""

import argparse
import fcntl
import runpy
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from scripts import calibrate_olmo31_qk_plane_exchange as development
from scripts import eval_olmo31_independent_compact_code as code36
from scripts import eval_olmo31_near_margin_arithmetic_holdout as sixth
from scripts import eval_olmo31_tail5098_qk_repair as qk
from scripts import eval_olmo31_tail5098_qk_three_arms as exchange
from scripts.ifeval_run import sha, verify, write_json

native, fifth, READ = sixth.native, sixth.fifth, sixth.READ
REPORT = fifth.REPORT.with_name("olmo31_distance_arithmetic_holdout")
WORK = fifth.WORK.with_name(REPORT.name)
LOCK, ROWS, AUTHOR = REPORT / "protocol.json", WORK / "cases.json", WORK / "author.py"
ACTION = "action_exchange_5098"
BASE = "pristine_5098"
LARGER = "same_head_1612"
OUTPUT = "output_stage_5098"
REFERENCES = (ACTION, BASE, LARGER)
FAMILY_UNITS = {
    "paired_clearing_balances": "credits",
    "mixed_receipt_count_recovery": "packets",
    "summed_flows_in_query_window": "liters",
    "shared_overhead_private_net_cost": "cents",
}
OLD = (
    *sixth.OLDER,
    (sixth.ROWS, sixth.LOCK, "105e0d5cca038101ac8e3b1ee10d8bf8e51f503f10d98eb8008bb97ecf2eed33"),
)
PINS = {
    qk.LOCK: exchange.PARENT_SHA,
    exchange.LOCK: "4774b7c2f5fedb6530ba711409699d684854a32776983ab02d4f094bf2efb74a",
    exchange.REPORT / "repair_5098.json": "d27583d48a5c43bdd877162165a734c0cdc076b0d28bfb13b74f2a6f5843f2e1",
    development.LOCK: "7864bce37b01c7d58bde1c0044b2cc55e23213b449935922259e3775e1d3fd6f",
}
VIEWS = dict(zip(native.GROUPS, ("near", "far"), strict=True))
COMPARISONS = (
    (ACTION, BASE),
    (ACTION, LARGER),
    (BASE, LARGER),
    (OUTPUT, ACTION),
    (OUTPUT, BASE),
    (OUTPUT, LARGER),
)


def fixed_models():
    base = READ(qk.LOCK)
    proof = READ(exchange.REPORT / "repair_5098.json")
    verify(exchange.LOCK, proof["protocol_sha256"])
    verify(proof["source_receipt"], proof["source_receipt_sha256"])
    swap = proof["physical_audit"]
    vote = proof["model"]
    if (
        swap["exact_output_head_sha256"] != base["exact_bf16_head_sha256"]
        or proof["dose"]["joint_rope_plane_swaps"] != 256
    ):
        raise ValueError("The fixed action model has the wrong exact head or prior repair dose")
    models = {ACTION: vote, BASE: base["references"][qk.BASE], LARGER: base["references"][qk.LARGER]}
    if (
        models[BASE]["parameters"] != models[ACTION]["parameters"]
        or any(native.model_record(model) != model for model in models.values())
        or len({model["metadata"]["tokenizer.json"] for model in models.values()}) != 1
    ):
        raise ValueError("A frozen candidate, exact budget or tokenizer identity changed")
    return models, {proof["source_receipt"]: proof["source_receipt_sha256"]}


def fact_gap(encoded, prompt, fact, ask):
    fact_end = prompt.index(fact) + len(fact)
    ask_start = prompt.rindex(ask)
    fact_index = max(i for i, (a, end) in enumerate(encoded.offsets) if a < fact_end <= end)
    ask_index = min(i for i, (a, end) in enumerate(encoded.offsets) if a <= ask_start < end)
    return ask_index - fact_index - 1


def make_bank(tok, baseline):
    tasks = fifth.second.ordered_tasks(runpy.run_path(str(AUTHOR))["fixtures"]())
    counts = Counter(row[0] for row in tasks)
    if counts != {family: 12 for family in FAMILY_UNITS} or len({t[1] for t in tasks}) != 48:
        raise ValueError("Expected four fixed mechanisms each with 12 independent underlying IDs")
    banks, seen, lengths, gaps = {g: [] for g in native.GROUPS}, set(), [], []
    for family, ident, facts, decoy, ask, answer in tasks:
        if type(answer) is not int or FAMILY_UNITS[family] not in ask:
            raise ValueError("The independent oracle or exact requested unit does not match")
        pair = []
        for group, order in zip(native.GROUPS, ((decoy, facts), (facts, decoy)), strict=True):
            question = "\n\n".join((*order, ask))
            prompt = native.TEMPLATES[0].format(question=question)
            encoded = tok.encode(prompt, add_special_tokens=False)
            ids = tuple(encoded.ids)
            if not ids or len(ids) > baseline["shape"][group]["prompt_width"] or ids in seen:
                raise ValueError("Prompt width, original-input uniqueness or matched exact prefix failed")
            seen.add(ids)
            gap = fact_gap(encoded, prompt, facts, ask)
            row = {
                "family": family,
                "id": ident,
                "question": question,
                "answer": str(answer),
                "prompt": prompt,
                "input_ids": list(ids),
                "fact_to_question_gap_tokens": gap,
                "unit": FAMILY_UNITS[family],
            }
            for value in (answer - 1, answer, answer + 1):
                judged = native.native.official.judge(group, row, f"Answer: {value}")
                if judged["correct"] != (value == answer) or judged["explicit_answer"] != str(value):
                    raise ValueError("Original exact grader rejected an oracle witness")
            banks[group].append(row)
            pair.append((len(ids), gap))
        (n0, near), (n1, far) = pair
        if n0 != n1 or near > 2 or far - near < 48:
            raise ValueError(
                "A paired prompt changes token budget or lacks the prescribed fact distance contrast"
            )
        lengths.append(n0)
        gaps.append(far - near)
    return (
        banks,
        counts,
        {
            "input_token_count_range": [min(lengths), max(lengths)],
            "additional_fact_distance_tokens_range": [min(gaps), max(gaps)],
            "equal_full_token_counts": len(lengths),
        },
    )


def exclude(banks, tok):
    with patch.object(fifth, "OLDER", OLD):
        prior, counts = fifth.check_novelty(banks, tok)
    extended, others = sixth.extra_exclusions(banks, tok)
    verify(development.INPUTS, READ(development.LOCK)["input_sha256"])
    extraction = READ(development.INPUTS)
    actual = {tuple(row["ids"][: row["prompt_count"]]) for cases in extraction.values() for row in cases}
    seen = {tuple(r["input_ids"]) for bank in banks.values() for r in bank}
    ids = {row["id"] for bank in banks.values() for row in bank}
    if actual & seen or {sha256(key.encode()).hexdigest() for key in ids} & {
        row["source_id_sha256"] for cases in extraction.values() for row in cases
    }:
        raise ValueError("A fresh instance overlaps the actual Q/K construction or development audit")
    joint = [(qk.code.LOCK, qk.code.ROWS), (code36.LOCK, code36.ROWS)]
    extra = {
        str(development.INPUTS): READ(development.LOCK)["input_sha256"],
    }
    number = {"actual_qk_calibration_and_audit": sum(len(rows) for rows in extraction.values())}
    for lock, path in joint:
        protocol = READ(lock)
        verify(path, protocol["rows_sha256"])
        old = [row for group in READ(path).values() for row in group]
        if ids & {row["id"] for row in old} or seen & {tuple(row["input_ids"]) for row in old}:
            raise ValueError("A fresh input overlaps a served code case")
        extra |= {str(lock): sha(lock), str(path): protocol["rows_sha256"]}
        number[lock.parent.name] = len(old)
    return prior | extended | extra, counts | others | number


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if LOCK.exists():
            plan = READ(LOCK)
            for path, digest in plan["pins"].items():
                verify(path, digest)
            verify(ROWS, plan["rows_sha256"])
            return plan

        for file, digest in PINS.items():
            verify(file, digest)
        verify(fifth.LOCK, qk.prior_fifth.ORIGINAL_SHA)
        baseline = READ(fifth.LOCK)
        models, sources = fixed_models()
        tokenizer = Path(models[ACTION]["path"]) / "tokenizer.json"
        verify(tokenizer, models[ACTION]["metadata"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(tokenizer))
        banks, counts, distance = make_bank(tok, baseline)
        exclusions, number = exclude(banks, tok)
        fields = ("batch", "shape", "stops", "groups", "draws", "noninferiority_lower_pp")
        if (
            baseline["batch"] != 8
            or baseline["noninferiority_lower_pp"] != -5
            or any(
                shape != {"prompt_width": 192, "cap": 2048, "context": 2304}
                for shape in baseline["shape"].values()
            )
        ):
            raise ValueError("Use the complete native physical Fifth B8 prefix/cap and original -5 gate")
        evidence = (Path(__file__), Path(native.__file__), Path(fifth.__file__), Path(sixth.__file__), AUTHOR)
        native.PRIVATE_WRITE(ROWS, banks)
        proof = {key: baseline[key] for key in fields} | {
            "pins": {str(path): h for path, h in PINS.items()}
            | baseline["pins"]
            | sources
            | exclusions
            | {str(path): sha(path) for path in evidence},
            "rows_sha256": sha(ROWS),
            "models": baseline["models"] | models,
            "reference_roles": list(REFERENCES),
            "pending_output_role": OUTPUT,
            "families": {
                name: {"tasks": size, "exact_unit": FAMILY_UNITS[name]} for name, size in counts.items()
            },
            "approved_template": native.TEMPLATES[0],
            "wording_distance_roles": VIEWS,
            "distance_and_length_checks": distance,
            "exclusion_counts": number,
            "n_underlying_tasks": 48,
            "n_deliveries_per_model": 96,
            "seed": 916432,
            "paired_comparisons": [list(pair) for pair in COMPARISONS],
            "scope": "New original problems, with no model or prior scores used in authoring. For each "
            "fixed problem use identical two paragraphs and question; swap their order so only the "
            "necessary packet's position relative to the question changes. Every prompt pair has identical "
            "token count. Both use the original Fifth canonical prefix and unchanged native physical B8/2048. "
            "Require an exact integer in the requested unit with natural EOS. Pair the two wordings inside "
            "each underlying ID on all 48 tasks. Score fixed physical three arms, plus one reserved output-stage "
            "checkpoint for which all action-body weights and configs outside LM-head data match. Use direct "
            "action versus same-width pristine, and action versus exact 1.612 same-head for the -5 point "
            "noninferiority gate. Later output-stage reports both exact-width and 1.612 comparisons. Compare "
            "near/far differences as a diagnostic, without conditioning on labels or prompt-length drift.",
        }
        write_json(LOCK, proof)
        return proof


def register(plan, receipt_path, receipt_sha, key):
    path = Path(receipt_path).resolve(strict=True)
    verify(path, receipt_sha)
    proof = READ(path)
    model = native.model_record(proof["models"][key])
    old = plan["models"][ACTION]
    if model["parameters"] != old["parameters"] or model["metadata"] != old["metadata"]:
        raise ValueError("The reserved output stage must keep the exact original action-body configuration")
    before, after = qk.tensor_digests(old), qk.tensor_digests(model)
    if (
        before.keys() != after.keys()
        or any(before[k] != after[k] for k in before if k != qk.KEY)
        or before[qk.KEY][:2] != after[qk.KEY][:2]
    ):
        raise ValueError("The reserved output stage may alter only BF16 output-head weights")
    native.register(plan, OUTPUT, path, receipt_sha, key, model["parameters"])
    print(OUTPUT, sha(REPORT / OUTPUT / "model.json"), flush=True)


def compare(plan, roles):
    banks = READ(ROWS)
    ids = [row["id"] for row in banks[native.GROUPS[0]]]
    if len(ids) != plan["n_underlying_tasks"] or any(
        [r["id"] for r in banks[g]] != ids for g in native.GROUPS
    ):
        raise ValueError("Both distance conditions must retain all original paired task IDs and order")
    values, receipts = {}, {}
    for role in roles:
        values[role], proof = fifth.gather(plan, role, ids)
        receipts.update(proof)
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    counts = {}
    for role, a in values.items():
        counts[role] = {
            "strict": int(a.sum()),
            "both_positions": int(a.all(axis=0).sum()),
            "by_distance": {VIEWS[g]: int(a[i].sum()) for i, g in enumerate(native.GROUPS)},
            "near_only": int((a[0] > a[1]).sum()),
            "far_only": int((a[1] > a[0]).sum()),
        }
    effects = {}
    for left, right in COMPARISONS:
        if not {left, right} <= values.keys():
            continue
        diff = values[left] - values[right]
        task = 100 * diff.mean(axis=0)
        interval = np.quantile(task[draws].mean(axis=1), [0.025, 0.975]).tolist()
        interaction = 100 * (diff[1] - diff[0])
        result = {
            "delta_pp": float(task.mean()),
            "ci95_pp": interval,
            "gains_losses_by_distance": {
                VIEWS[g]: [int((d > 0).sum()), int((d < 0).sum())]
                for g, d in zip(native.GROUPS, diff, strict=True)
            },
            "far_minus_near_effect_pp": float(interaction.mean()),
            "far_minus_near_effect_ci95_pp": np.quantile(
                interaction[draws].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        }
        if right == LARGER:
            result["passes_same_head_1612_minus_five_floor"] = interval[0] >= plan["noninferiority_lower_pp"]
        effects[f"{left}_vs_{right}"] = result
    output = {
        "protocol_sha256": sha(LOCK),
        "counts": counts,
        "paired": effects,
        "n_underlying_tasks": len(ids),
        "n_deliveries_per_model": len(ids) * len(native.GROUPS),
        "packets": receipts,
    }
    path = REPORT / ("comparison_with_output.json" if OUTPUT in roles else "comparison.json")
    qk.factorial.write_once(path, output)
    print(path, sha(path), counts, effects, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("freeze")
    enrollment = sub.add_parser("register-output")
    enrollment.add_argument("receipt")
    enrollment.add_argument("sha256")
    enrollment.add_argument("key")
    score = sub.add_parser("run")
    score.add_argument("role", choices=(*REFERENCES, OUTPUT))
    score.add_argument("group", choices=native.GROUPS)
    score.add_argument("--gpu", type=int, required=True)
    paired = sub.add_parser("compare")
    paired.add_argument("--with-output", action="store_true")
    args = parser.parse_args()
    plan = freeze()
    with patch.multiple(native, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
        if args.mode == "run":
            lease = native.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
            with lease.open("a") as resource:
                fcntl.flock(resource, fcntl.LOCK_EX)
                native.run(plan, args.role, args.group, args.gpu)
        elif args.mode == "register-output":
            register(plan, args.receipt, args.sha256, args.key)
        elif args.mode == "compare":
            compare(plan, (*REFERENCES, OUTPUT) if args.with_output else REFERENCES)
        else:
            print(LOCK, sha(LOCK), plan["distance_and_length_checks"], flush=True)
