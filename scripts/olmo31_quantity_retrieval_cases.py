"""Freeze fact-position pairs for early attention retrieval in the OLMo 3.1 fusion."""

import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from scripts import audit_olmo31_role_pair_geometry as previous
from scripts import fit_olmo31_role_digit_writeback as digit
from scripts.ifeval_run import sha, verify, write_json

REPORT = previous.BASE.REPORT / "quantity_retrieval_query_transport"
WORK = previous.BASE.WORK / "quantity_retrieval_query_transport"
LOCK = REPORT / "protocol.json"
MODELS = ("fixed_masked", "code31", "math31")
LAYERS = (12, 16, 20, 24)
BASE_ROLE = ("base", "base_reworded")
NUMBERS = re.compile(r"\d+")
RECORD = re.compile(r"The (untouched|amended) entry records (\d+)")
HEADS = 8
DOSES = (.25, .50, 1.0)
PHYSICAL_LIMIT = .035
HELD_FAMILIES = (
    ("telescope lenses", "a telescope builder's lens cabinet", "inventory snapshot", "inspection return"),
    ("theatre badges", "the previous collection from a stage crew", "first handover", "live register"),
    ("harbor floats", "a harbour worker's mooring equipment", "delivery slip", "repair tally"),
    ("music folders", "sheet music packs at a rehearsal room", "packing receipt", "room count"),
    ("orchid batches", "a nursery's sale-ready orchid batches", "initial catalogue", "dispatch card"),
    ("map cases", "trail map cases at a visitor desk", "delivery docket", "replacement ledger"),
    ("machine collars", "shaft collars for an assembly line", "opening docket", "verified balance"),
    ("concert cables", "boxes of equipment cable at a concert", "loading manifest", "crew inventory"),
    ("color labels", "boxes of printed labels at a warehouse", "stock intake", "checked balance"),
    ("canal meter sets", "meter sets at a waterworks workshop", "intake certificate", "maintenance total"),
    ("screening forms", "sets of forms at a clinic's paperwork desk", "copy for records", "sign-off sheet"),
    ("bicycle pumps", "portable bicycle pumps from a rental depot", "opening stock", "settled count"),
)


def relevant_tokens(encoded, span):
    at = [i for i, (left, right) in enumerate(encoded.offsets) if left < span[1] and right > span[0]]
    if not at:
        raise ValueError(f"No token covered the registered fact span {span}")
    return at


def row_for(tokenizers, prompt, spans, gold, foil, identifier, family, query, split):
    enc = tokenizers["fixed_masked"].encode(prompt, add_special_tokens=False)
    if any(t.encode(prompt, add_special_tokens=False).ids != enc.ids for t in tokenizers.values()):
        raise ValueError(f"Same-tokenizer contract failed for {identifier}")
    target = tokenizers["fixed_masked"].encode(str(gold), add_special_tokens=False).ids
    rival = tokenizers["fixed_masked"].encode(str(foil), add_special_tokens=False).ids
    if not target or not rival or target[0] == rival[0]:
        raise ValueError(f"Indistinguishable first digit at {identifier}")
    return {"id": identifier, "pair": identifier.rsplit("/", 1)[0], "family": family, "role": query, "panel": split,
            "input_ids": enc.ids, "positions": {k: relevant_tokens(enc, span) for k, span in spans.items()},
            "gold": str(gold), "foil": str(foil), "target_id": target[0], "foil_id": rival[0], "prompt": prompt}


def original_span(prompt):
    return {("base" if q.group(1) == "untouched" else "net"): q.span(2) for q in RECORD.finditer(prompt)}


def source_rows(plan, tokenizers):
    source, anchors = [], []
    for q in plan["splits"]["source"]:
        for role in previous.QUERIES:
            facts = q["role_inputs"][role]
            prompt = tokenizers["fixed_masked"].decode(facts["input_ids"], skip_special_tokens=False)
            key = "net" if role == "net" else "base"
            other = "base" if key == "net" else "net"
            if tokenizers["fixed_masked"].encode(prompt, add_special_tokens=False).ids != facts["input_ids"]:
                raise ValueError(f"Prompt decoding was not reversible on {q['id']}")
            spans = original_span(prompt)
            source.append(row_for(tokenizers, prompt, spans, q[key], q[other], f"{q['id']}/{role}",
                                  q["family"], role, "source"))
            if role != key:
                continue
            label = "The untouched entry records" if role == "base" else "The amended entry records"
            # The donor sees which line to read; it never sees an answer outside the same ledger.
            anchored = (
                f"{q['ledger']}\n\nCopy the number immediately following the words \"{label}\"."
                "\nGive only that number.\nNumber: "
            )
            anchors.append(row_for(tokenizers, anchored, original_span(anchored), q[key], q[other],
                                   f"{q['id']}/{role}", q["family"], role, "anchor"))
    return source, anchors


def held_rows(tokenizers):
    rng = random.Random(219643719)
    rows, used = [], set()
    for i,(family, context, old, new) in enumerate(HELD_FAMILIES):
        for pattern in range(2):
            while True:
                base, net = rng.sample(range(11, 99), 2)
                if (base // 10 != net // 10 and abs(base - net) >= 5 and
                    tuple(sorted((base, net))) not in used):
                    used.add(tuple(sorted((base, net))))
                    break
            if pattern ^ (i % 2):
                base, net = max(base, net), min(base, net)
            else:
                base, net = min(base, net), max(base, net)
            clauses = [f"{old.capitalize()}: {base} units", f"{new.capitalize()}: {net} units"]
            if (pattern + i // 2) % 2:
                clauses.reverse()
            entry = " | ".join(clauses)
            statements = (f"These two archived figures concern {context}. The record caption "
                          f"'{old}' was written at intake. '{new}' records the later outcome.")
            prompts = {
                "base": f"Recover the intake reading, even if it was superseded.\n{entry}\n{statements}",
                "net": f"Report the outcome after the figures were reconciled.\n{entry}\n{statements}",
                "base_reworded": f"{statements}\n{entry}\nHow many were on hand straight from the initial delivery?",
            }
            for role in previous.QUERIES:
                prompt = prompts[role] + "\nReply with the requested count alone.\nCount = "
                left, right = prompt.index(entry), prompt.index(entry) + len(entry)
                spans = {"base" if int(item.group()) == base else "net": item.span()
                         for item in NUMBERS.finditer(prompt, left, right)}
                gold, foil = (net, base) if role == "net" else (base, net)
                rows.append(row_for(tokenizers, prompt, spans, gold, foil, f"held-{i:02d}-{pattern}/{role}",
                                    family, role, "held"))
    return rows


def regression_guards(previous_plan):
    code = digit.history.prior.code
    code_plan = digit.history.PILOT.READ(code.LOCK)
    code_rows = code.cases(code_plan, "fit")
    history = {r["id"]: r for r in previous.data.read(digit.history.prior.CODE_ACTIVATIONS)["rows"]}
    guards = []
    for q in [q for q in code_rows if history[q["id"]]["correct"]][:12]:
        tokens = history[q["id"]]["tokens"]
        for length in (0, 1, 4, 12):
            if set(tokens[:length]) & set(previous_plan["stops"]):
                continue
            guards.append({"id": f"{q['id']}/{length}", "input_ids": q["input_ids"] + tokens[:length]})
    return guards, [code.LOCK, digit.history.prior.CODE_ACTIVATIONS]


def freeze():
    if LOCK.exists():
        plan = previous.data.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    before = previous.freeze()
    models = {k: before["models"][k] for k in MODELS}
    vocab = {k: Path(v["path"]) / "tokenizer.json" for k, v in models.items()}
    tokenizers = {k: Tokenizer.from_file(str(path)) for k, path in vocab.items()}
    source, anchors = source_rows(before, tokenizers)
    held = held_rows(tokenizers)
    guards, code_paths = regression_guards(before)
    assert len(source) == len(held) == 72 and len(anchors) == 48
    assert not {r["family"] for r in source} & {r["family"] for r in held}
    assert all(int(q["gold"]) < 10 for q in source) and all(int(q["gold"]) > 10 for q in held)
    reports = {}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    for split, rows in (("source", source), ("anchor", anchors), ("held", held), ("guard", guards)):
        path = REPORT / f"{split}_cases.json"
        write_json(path, rows)
        reports[split] = {"file": str(path), "sha256": sha(path), "rows": len(rows),
                          "tokens": sum(len(q["input_ids"]) for q in rows)}
    refs = (Path(__file__), previous.LOCK, *vocab.values(), *code_paths)
    plan = {
        "pins": {str(p): sha(p) for p in refs}, "models": models, "cases": reports,
        "layers": list(LAYERS), "head_budget": HEADS, "doses": list(DOSES), "relative_physical_limit": PHYSICAL_LIMIT,
        "batch": 6, "cap": 64, "stops": before["stops"],
        "method": "Native calculation and same-fact explicit-line donors. Screen registered L12, L16, L20, L24 "
                  "by source interventions to amplify the initial-quantity versus final-quantity key competition "
                  "only in both-teacher-supported heads. Fit a static rank-bounded Q map with native student "
                  "features, across explicit initial-role paraphrases plus whole delayed-prefix guards. Compare "
                  "a receiver-only pooled-head map and a genuine opposite-role Q map matched in realized BF16 "
                  "dose. Frozen two-digit, new-caption, independently worded cases are read only after map "
                  "registration. No answer-row, terminal, or inference-time modifications are allowed.",
    }
    write_json(LOCK, plan)
    print({k: (v["rows"], v["tokens"]) for k,v in reports.items()}, sha(LOCK), flush=True)
    return plan


def load_cases(plan, split):
    ref = plan["cases"][split]
    path = Path(ref["file"])
    verify(path, ref["sha256"])
    rows = previous.data.read(path)
    if len(rows) != ref["rows"]:
        raise ValueError(f"Wrong case count for {split}")
    return rows


def pairs(rows):
    result = defaultdict(dict)
    for q in rows:
        result[q["pair"]][q["role"]] = q
    return dict(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    freeze()
