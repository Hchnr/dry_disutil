"""Freeze disjoint output-order roles with paired and paraphrased instructions."""

import argparse
import random
from pathlib import Path

from tokenizers import Tokenizer

from drydistill import generation
from scripts import eval_olmo31_sorting_gate_transport as earlier
from scripts.ifeval_run import sha, write_json

study = earlier.study
REPORT = earlier.REPORT / "order_role_contrast"
WORK = earlier.fit.WORK / "order_role_contrast"
LOCK = REPORT / "cases_protocol.json"
MODELS = ("fixed_masked", "code31", "math31")

# Each ranking is stable. Every fixture includes data for which input and processing order differ.
SOURCE = (
    ("rank_booking_queue", "-rows[i][0]", "rows[i][1] >= cut"),
    ("rank_shift_payments", "rows[i][1]", "rows[i][0] < cut"),
    ("rank_station_load", "(rows[i][0], -rows[i][1])", "rows[i][1] != cut"),
    ("rank_log_priority", "(-rows[i][1], rows[i][0])", "rows[i][0] <= cut"),
    ("rank_supply_slots", "rows[i][0] - rows[i][1]", "rows[i][0] + rows[i][1] >= cut"),
    ("rank_dispatch_window", "abs(rows[i][1] - cut)", "rows[i][0] > 0"),
    ("rank_pickup_batches", "rows[i][0] + rows[i][1]", "rows[i][1] < cut"),
    ("rank_file_deadline", "(-rows[i][0], -rows[i][1])", "rows[i][1] > cut"),
    ("rank_delivery_tags", "abs(rows[i][0])", "rows[i][1] != cut"),
    ("rank_warehouse_order", "(rows[i][1], -rows[i][0])", "rows[i][0] != cut"),
    ("rank_locker_items", "-rows[i][0] - rows[i][1]", "rows[i][1] <= cut"),
    ("rank_offer_audit", "rows[i][1] - rows[i][0]", "rows[i][0] >= cut"),
)
HELD = (
    ("select_lab_samples", "-rows[i][1]", "rows[i][0] != cut"),
    ("select_event_tickets", "rows[i][0]", "rows[i][1] <= cut"),
    ("select_gallery_tags", "(rows[i][1], rows[i][0])", "rows[i][0] >= cut"),
    ("select_active_leases", "(abs(rows[i][0] - cut), rows[i][1])", "rows[i][1] != 0"),
    ("select_lake_readings", "(-rows[i][1], -rows[i][0])", "rows[i][0] > cut"),
    ("select_help_tickets", "-(rows[i][0] + rows[i][1])", "rows[i][0] <= cut"),
    ("select_pallet_lots", "abs(rows[i][1])", "rows[i][0] > cut"),
    ("select_inspection_cards", "rows[i][0] - 2 * rows[i][1]", "rows[i][1] > cut"),
    ("select_clinic_charts", "(rows[i][0], rows[i][1])", "rows[i][0] + rows[i][1] > cut"),
    ("select_station_orders", "abs(rows[i][0] + rows[i][1])", "rows[i][1] >= cut"),
    ("select_freight_checks", "rows[i][0] * rows[i][1]", "rows[i][0] < cut"),
    ("select_school_forms", "(-rows[i][1], rows[i][0])", "rows[i][1] + rows[i][0] <= cut"),
    ("select_cargo_permits", "rows[i][1] + 2 * rows[i][0]", "rows[i][1] != cut"),
    ("select_meter_samples", "(abs(rows[i][0]), -rows[i][1])", "rows[i][0] - rows[i][1] > cut"),
    ("select_incident_labels", "rows[i][0] // 2", "rows[i][1] <= cut"),
    ("select_team_requests", "abs(rows[i][1] + cut)", "rows[i][0] < 0"),
)
WORDS = {
    "source": (
        ("Return the accepted indices in ascending numeric index order.",
         "Return the accepted indices in the order in which they were processed."),
        ("The final list restores the input ordering of the selected records.",
         "The final list retains the key-based iteration ordering of the selected records."),
    ),
    "held": (
        ("Read the input from left to right when listing the retained positions.",
         "List the retained positions as they occur during the priority scan."),
        ("Present the retained positions from the earliest slot in rows to the latest.",
         "Present the retained positions in scan sequence, with the first examined accepted record first."),
    ),
}


def native_ids(tokenizers, prompt):
    ids = [t.encode(prompt, add_special_tokens=False).ids for t in tokenizers]
    if any(query != ids[0] for query in ids[1:]):
        raise ValueError("The teacher and fusion tokenizers disagree on a registered prompt")
    return ids[0]


def build(split, families, tokenizers):
    rng = random.Random(202612205 if split == "source" else 202612206)
    data = []
    for pos, (name, ranking, predicate) in enumerate(families):
        head = f"def {name}(rows, cut):\n"
        body_rank = f"sorted(range(len(rows)), key=lambda i: {ranking})"
        expr = f"[i for i in {body_rank} if {predicate}]"
        oracle = eval(compile(f"lambda rows, cut: {expr}", "<frozen-order-role-oracle>", "eval"))
        examples = [([], 0), ([(2, 1)], 0), ([(2, 5), (2, 5), (2, 5)], 2)]
        for _ in range(1000):
            rows = [(rng.randint(-6, 6), rng.randint(-6, 6)) for _ in range(rng.randint(5, 10))]
            cut = rng.randint(-4, 4)
            correct = oracle(rows, cut)
            if correct != sorted(correct) and (rows, cut) not in examples:
                examples.append((rows, cut))
            if len(examples) == 9:
                break
        if len(examples) != 9:
            raise ValueError(f"Counterfactual output orders insufficiently distinct: {name}")
        # The held panel also changes the syntax of the canonical prefix.
        var = ("selected", "matches", "chosen")[pos % 3] if split == "source" else ("hits", "eligible", "kept")[pos % 3]
        prefix = (f"    {var} = {expr}\n    return" if split == "source" else
                  f"    {var} = []\n    for i in {body_rank}:\n        if {predicate}:\n"
                  f"            {var}.append(i)\n    return")
        instructions = (f"rows is a list of integer pairs. Use zero-based index i. Process candidate "
                        f"indices by the stable increasing Python key {ranking}. "
                        f"Accept exactly indices for which {predicate}. Return a list of the accepted indices.")
        for style, flags in enumerate(WORDS[split]):
            for phase, extra in zip(("index", "scan"), flags, strict=True):
                content = f"{instructions} {extra}" if style == 0 else f"{extra} {instructions}"
                start = f'{head}    """{content}"""\n'
                query = start + prefix
                base_ids = native_ids(tokenizers, query)
                alternatives = (f" sorted({var})\n", f" {var}\n")
                target_ids = []
                for tail in alternatives:
                    ids = native_ids(tokenizers, query + tail)
                    if ids[:len(base_ids)] != base_ids or len(ids) <= len(base_ids):
                        raise ValueError(f"Cannot isolate alternative token after return for {name}")
                    target_ids.append(ids[len(base_ids)])
                if target_ids[0] == target_ids[1]:
                    raise ValueError(f"The reference actions share an initial token for {name}")
                assertions = []
                for input_rows, cut in examples:
                    value = oracle(input_rows, cut)
                    exact = sorted(value) if phase == "index" else value
                    assertions.append(f"assert {name}({input_rows!r}, {cut!r}) == {exact!r}")
                task = {"id": f"{split}-{name}-{style}-{phase}", "family": name, "style": style, "mode": phase,
                        "category": phase, "task": "humaneval", "question": query, "input_ids": base_ids,
                        "free_prompt": start, "free_ids": native_ids(tokenizers, start), "tests": assertions,
                        "choice_ids": target_ids}
                right, wrong = alternatives if phase == "index" else alternatives[::-1]
                if not generation.score(task, right)["correct"] or generation.score(task, wrong)["correct"]:
                    raise ValueError(f"Order contrast assertions do not identify both alternatives in {name}")
                data.append(task)
    return data


def freeze():
    if LOCK.exists():
        return study.leases.pinned(LOCK)
    source = study.freeze()
    paths = [Path(source["models"][role]["path"]) / "tokenizer.json" for role in MODELS]
    tok = [Tokenizer.from_file(str(p)) for p in paths]
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    refs = [Path(__file__), study.LOCK, *paths]
    plan = {}
    for name, items in (("source", SOURCE), ("held", HELD)):
        data = build(name, items, tok)
        file = REPORT / f"{name}_cases.json"
        write_json(file, data)
        refs.append(file)
        plan[name] = str(file)
    plan |= {"pins": {str(p): sha(p) for p in refs}, "probe_batch": 4, "anchored_cap": 80, "free_cap": 320,
             "models": MODELS,
             "scope": "Same structured task paired across two answer-order roles and two paraphrases. "
                      "Independently named held families use two new phrasings, new variable names, and loop rather "
                      "than comprehension in the anchored prefix. Freeze independently before teacher probes or fit. "
                      "Anchored tests fix selection computation by construction; free tests leave the entire body open."}
    write_json(LOCK, plan)
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze",))
    parser.parse_args()
    print(freeze()["pins"], flush=True)
