"""Measure whether an explicit reasoning request elicits full IF reasoning."""

import argparse
import fcntl
import gc
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_if_anchor_fusion as previous
from scripts import olmo31_if_residual_diffusion as residual
from scripts.ifeval_run import sha, verify, write_json

REF, prior, read = previous.REF, previous.prior, previous.read
REPORT = REF.REPORT / "if_reason_request"
WORK = prior.ROOT / "olmo31_if_reason_request"
LOCK = REPORT / "protocol.json"
ROLES = ("if_teacher", "fixed_masked")
FORMS = ("original", "request")
REQUEST = "Start with Work: and write a short derivation before the final Answer: line."
SEED = 202612202527
SYNTHETIC = (
    (
        "jar-credit",
        "At the Brinvale dye house, 108 glass jars were filled. One sixth of the jars are quarantined. A workshop takes two fifths of all usable jars. The dye house ships the rest in crates holding six jars and receives seven museum credits per crate. How many credits does the dye house receive?",
        "63",
    ),
    (
        "coin-ticket",
        "At the Kayvik tram booth, a closed purse contains twenty-seven coins, each worth either five or eight passes. All the coins together buy exactly 171 passes. How many coins worth eight passes are in the purse?",
        "12",
    ),
    (
        "register-flags",
        "The Morlenn registry numbers its folders from 164 through 323, including both endpoints. A folder receives one blue flag if its number is a multiple of four and one amber flag if its number is a multiple of seven. How many folders receive exactly one flag?",
        "51",
    ),
    (
        "salt-vessel",
        "A Taelvar conservator combines two liters of 12 percent salt solution with five liters of 6 percent salt solution. She then evaporates exactly 1.6 liters of water, with no salt lost. Give the resulting salt concentration as a numeric percentage without the percent sign.",
        "10",
    ),
    (
        "tessera-draw",
        "The Yelt mosaic box holds four umber tesserae, three silver ones and two moss-colored ones. An apprentice will select three tesserae uniformly at random without replacement. What is the probability of selecting one of each color?",
        "2/7",
    ),
    (
        "lantern-route",
        "The Veyrin light keeper travels 12 kilometers at a constant 8 kilometers per hour, pauses for half an hour, and travels a further 18 kilometers at 6 kilometers per hour. Give the average speed for the entire outing, including the pause, as a numeric value in kilometers per hour.",
        "6",
    ),
    (
        "two-pumps",
        "At the Nerq glaze works, the smaller pump moves seven liters per minute and the larger pump moves nine. The smaller pump starts alone and runs for five minutes before the larger one joins it. How many minutes from the first start are needed to reach 171 liters, if both continue at constant rates once started?",
        "27/2",
    ),
    (
        "foundry-border",
        "A rectangular Nacre Foundry panel has width to length ratio five to seven and perimeter 96 centimeters. A uniform two-centimeter border is cut from all four edges on the inside of the panel. How many square centimeters are left in the inner rectangle?",
        "384",
    ),
)
CALC = re.compile(r"\d\s*(?:[+×*÷=]|\s[-/]\s)\s*\d|\\(?:frac|times|cdot|div)(?:\{|\s|\d)")


def controls():
    # Independently compute the exact synthetic references without putting any intermediate values in the prompts.
    values = (
        (108 * Fraction(5, 6) * Fraction(3, 5) / 6) * 7,
        Fraction(171 - 27 * 5, 8 - 5),
        sum((i % 4 == 0) ^ (i % 7 == 0) for i in range(164, 324)),
        (2 * Fraction(12, 100) + 5 * Fraction(6, 100)) / (7 - Fraction(16, 10)) * 100,
        Fraction(4 * 3 * 2, 9 * 8 * 7 // 6),
        Fraction(30) / (Fraction(12, 8) + Fraction(18, 6) + Fraction(1, 2)),
        5 + Fraction(171 - 5 * 7, 7 + 9),
        (Fraction(96, 2) * Fraction(5, 12) - 4) * (Fraction(96, 2) * Fraction(7, 12) - 4),
    )
    rows = []
    for (key, question, gold), value in zip(SYNTHETIC, values, strict=True):
        if Fraction(gold) != value:
            raise ValueError(f"Inconsistent exact authored solution for {key}")
        rows.append({"id": key, "question": question, "gold": gold, "family": "authored"})
    return rows


def freeze():
    parent, last = previous.freeze()
    if LOCK.exists():
        stored = read(LOCK)
        for f, h in stored["pins"].items():
            verify(Path(f), h)
        return parent, stored
    recent = read(residual.LOCK)
    verify(residual.LOCK, read(residual.REPORT / "results.json")["protocol_sha256"])
    models = {r: last["models"][r] for r in ROLES}
    tokenizers = {
        r: Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json")) for r, spec in models.items()
    }
    canonical = tokenizers["if_teacher"]
    older = dict(parent)
    older["dataset"] = {d: [*parent["dataset"][d], *last[d], *recent[d]] for d in ("math", "code")}
    public, files = previous.fresh_math(canonical, older)
    for c in public:
        c["family"] = "public_math"

    _, seen, templates, phrases = REF.math.history_keys()
    for r in older["dataset"]["math"] + public:
        q = REF.math.diagnostic.words(r["question"])
        seen.add(q)
        templates.add(REF.tokens_with_numbers_masked(q))
        phrases.update(REF.math.diagnostic.grams(q))
    custom = controls()
    for row in custom:
        words = REF.math.diagnostic.words(row["question"])
        shape = REF.tokens_with_numbers_masked(words)
        grams = REF.math.diagnostic.grams(words)
        if words in seen or shape in templates or grams & phrases:
            raise ValueError(f"An authored prompt overlaps a registered case: {row['id']}")
        seen.add(words)
        templates.add(shape)
        phrases.update(grams)

    cfg = REF.old.checked()["settings"]["config"]
    compiled = []
    for row in custom + public:
        origin = row["question"]
        formats = {}
        for form in FORMS:
            question = origin if form == "original" else origin + "\n\n" + REQUEST
            text, _ = prompt({"task": "gsm_diag", "question": question}, cfg)
            ids = canonical.encode(text, add_special_tokens=False).ids
            if (form == "original" and "input_ids" in row and ids != row["input_ids"]) or any(
                t.encode(text, add_special_tokens=False).ids != ids for t in tokenizers.values()
            ):
                raise ValueError(f"Incompatible native prompt coordinates for {row['id']}/{form}")
            formats[form] = {"text": text, "ids": ids}
        compiled.append(
            {
                "id": row["id"],
                "gold": row["gold"],
                "family": row["family"],
                "question": origin,
                "level": row.get("level"),
                "matched_prompts": formats,
            }
        )
    if any(
        t.id_to_token(i) != canonical.id_to_token(i) for t in tokenizers.values() for i in parent["stops"]
    ):
        raise ValueError("The physical source tokenizers disagree on EOS rows")
    pins = files | {
        Path(__file__),
        previous.LOCK,
        residual.LOCK,
        residual.REPORT / "results.json",
        REF.LOCK,
        Path(REF.__file__),
        Path(REF.math.__file__),
        Path("src/drydistill/generation.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        *(Path(v["path"]) / "tokenizer.json" for v in models.values()),
    }
    rules = {
        "pins": {str(p): sha(p) for p in sorted(pins)},
        "models": models,
        "cases": compiled,
        "request": REQUEST,
        "seed": SEED,
        "cap": 2048,
        "batch": 8,
        "stops": parent["stops"],
        "primary": "Explicit exact rational value on the final Answer declaration AND real EOS. Also record EOS, exact whole-response scalar as a descriptive alternative, token-length distributions, pre-final arithmetic markers, first-token salience, and token sequences. No short-text handler, and no judging from native prefixes made artificially complete.",
        "matched_controls": "Baseline uses original math template already saying solve step by step. Treatment appends one fixed request before the same final template reminder. Both variants are padded to identical physical prefill width within each fixed batch; logical length and cache visibility still follow the real prompt. Same per-case slots, BF16, layered RoPE, 2048 and EOS. No forced tokens or weight modifications.",
        "data": "Eight newly authored exactly computed tasks and eight public MATH questions, levels 3/4/5 at 3/3/2. Source prompt IDs and content dedup against previous project datasets and two recent reverse IF studies. Neither model runs before the completed lock.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, rules)
    return parent, rules


def marks(text, tokenizer):
    declarations = list(REF.math.DECLARATION.finditer(text))
    before = text[: declarations[-1].start()] if declarations else text
    return {
        "work_label": bool(re.match(r"\s*(?:\*\*)?Work:", text, re.IGNORECASE)),
        "prefinal_arithmetic_marker": bool(CALC.search(before)),
        "prefinal_tokens_reencoded": len(tokenizer.encode(before, add_special_tokens=False).ids),
    }


@torch.inference_mode()
def collect(parent, rules, role):
    path = WORK / f"{role}.json"
    if path.exists():
        saved = read(path)
        verify(LOCK, saved["protocol_sha256"])
        if saved["model"] != rules["models"][role]:
            raise ValueError("Different model in the saved source run")
        return
    spec = rules["models"][role]
    previous.old.verify_weights(spec)
    model = prior.load_model(Path(spec["path"]), prior.GPU)
    if sum(p.numel() for p in model.parameters()) != parent["parameters"]:
        raise ValueError("Physical model size changed")
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    items = rules["cases"]
    context = (
        (max(len(q["matched_prompts"][v]["ids"]) for q in items for v in FORMS) + rules["cap"] + 127) // 128
    ) * 128
    answers, widths = {form: [] for form in FORMS}, []
    with decoder_layer_rope():
        dec = Decoder(model, batch=rules["batch"], context=context)
        canary = REF.merge.native_probe(dec, parent["smoke"], role)
        for i in range(0, len(items), rules["batch"]):
            batch = items[i : i + rules["batch"]]
            width = max(len(q["matched_prompts"][form]["ids"]) for q in batch for form in FORMS)
            widths.append(width)
            for form in FORMS:
                queue = [(q, q["matched_prompts"][form]["ids"], rules["cap"]) for q in batch]
                logits = {}

                def prefill(seq, slots, padded=width, pending=queue, capture=logits, forward=dec.forward):
                    lengths = [len(x) for x in seq]
                    if (
                        slots != list(range(len(pending)))
                        or len(seq) != len(pending)
                        or max(lengths) > padded
                    ):
                        raise ValueError("Matched prompt prefill geometry changed")
                    ids = torch.tensor([x + [0] * (padded - len(x)) for x in seq], device=prior.GPU)
                    where = torch.tensor(slots, dtype=torch.int32, device=prior.GPU)
                    values = forward(
                        ids, where, torch.zeros_like(where), torch.tensor(lengths, device=prior.GPU) - 1
                    )
                    top = values.float().topk(5, dim=-1)
                    first = values.argmax(-1)
                    for j, (item, _, _) in enumerate(pending):
                        capture[item["id"]] = {
                            "argmax": int(first[j]),
                            "ids": top.indices[j].tolist(),
                            "scores": top.values[j].tolist(),
                        }
                    return values

                dec.prefill = prefill
                witness = REF.WitnessTokenizer(tok)
                try:
                    for row, text, n, end in dec.generate(queue, rules["stops"], witness, lambda *_: False):
                        ids = list(witness.ids)
                        if (
                            len(ids) != n
                            or tok.decode(ids, skip_special_tokens=False) != text
                            or (ids and ids[0] != logits[row["id"]]["argmax"])
                        ):
                            raise ValueError("Mismatch in actual native first action or token trail")
                        value = REF.math.final_rational(text)
                        bare = REF.math.rational(text)
                        correct = value is not None and value == Fraction(row["gold"])
                        answers[form].append(
                            {
                                "id": row["id"],
                                "family": row["family"],
                                "finish": end,
                                "tokens": ids,
                                "text": text,
                                "first": tok.decode(ids[:1], skip_special_tokens=False),
                                "first_logits": logits[row["id"]],
                                "explicit_final": str(value) if value is not None else None,
                                "correct": correct,
                                "strict_eos": correct and end == "eos",
                                "bare_scalar": str(bare) if bare is not None else None,
                                "bare_correct": bare is not None and bare == Fraction(row["gold"]),
                                **marks(text, tok),
                            }
                        )
                finally:
                    del dec.prefill
                print("native", role, form, len(answers[form]), "of", len(items), flush=True)
    for part in answers.values():
        if Counter(x["id"] for x in part) != Counter(q["id"] for q in items):
            raise ValueError("One of the native matched cases is missing or duplicated")
    write_json(
        path,
        {
            "model": spec,
            "protocol_sha256": sha(LOCK),
            "context": context,
            "same_prefill_widths": widths,
            "canary": canary,
            "answers": answers,
        },
    )
    del dec, model
    gc.collect()
    torch.cuda.empty_cache()


def summarize(rules):
    rng = np.random.default_rng(rules["seed"])
    stats, paired, effects = {}, {}, {}
    for role in ROLES:
        f = WORK / f"{role}.json"
        raw = read(f)
        verify(LOCK, raw["protocol_sha256"])
        all_rows = {form: prior.case_map(rows) for form, rows in raw["answers"].items()}
        stats[role], paired[role], effects[role] = {}, {}, {}
        for family in ("all", "authored", "public_math"):
            ids = [q["id"] for q in rules["cases"] if family == "all" or q["family"] == family]
            stats[role][family] = {}
            for form in FORMS:
                rows = [all_rows[form][i] for i in ids]
                stats[role][family][form] = {
                    "count": len(rows),
                    "strict_eos": sum(r["strict_eos"] for r in rows),
                    "explicit_numeric": sum(r["correct"] for r in rows),
                    "bare_correct": sum(r["bare_correct"] for r in rows),
                    "eos": sum(r["finish"] == "eos" for r in rows),
                    "median_tokens": float(np.median([len(r["tokens"]) for r in rows])),
                    "arithmetic_marker_before_final": sum(r["prefinal_arithmetic_marker"] for r in rows),
                    "has_work_label": sum(r["work_label"] for r in rows),
                    "prefinal_24plus_tokens": sum(r["prefinal_tokens_reencoded"] >= 24 for r in rows),
                }
            a, b = ([all_rows[form][i] for i in ids] for form in FORMS)
            effects[role][family] = [
                {
                    "id": i,
                    "original_tokens": len(x["tokens"]),
                    "request_tokens": len(y["tokens"]),
                    "original_finish": x["finish"],
                    "request_finish": y["finish"],
                    "original_answer": x["explicit_final"],
                    "request_answer": y["explicit_final"],
                    "original_correct": x["strict_eos"],
                    "request_correct": y["strict_eos"],
                    "same_first_generated_id": x["tokens"][:1] == y["tokens"][:1],
                }
                for i, x, y in zip(ids, a, b, strict=True)
            ]
            draws = rng.integers(len(ids), size=(10000, len(ids)))
            delta = np.array([int(y["strict_eos"]) - int(x["strict_eos"]) for x, y in zip(a, b, strict=True)])
            length = np.array([len(y["tokens"]) - len(x["tokens"]) for x, y in zip(a, b, strict=True)])
            paired[role][family] = {
                "strict_eos_delta_pp": float(100 * delta.mean()),
                "ci95_pp": np.quantile(100 * delta[draws].mean(1), (0.025, 0.975)).tolist(),
                "gains": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
                "mean_generated_token_delta": float(length.mean()),
                "lengthened": int((length > 0).sum()),
                "same_first": sum(o["same_first_generated_id"] for o in effects[role][family]),
            }
    result = {
        "protocol_sha256": sha(LOCK),
        "metrics": stats,
        "paired": paired,
        "task_effects": effects,
        "raw_sha256": {r: sha(WORK / f"{r}.json") for r in ROLES},
    }
    write_json(REPORT / "results.json", result)
    print(
        {
            "metrics": {r: x["all"] for r, x in stats.items()},
            "paired": {r: x["all"] for r, x in paired.items()},
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    args = parser.parse_args()
    p, r = freeze()
    print("math request lock", sha(LOCK), flush=True)
    if args.stage == "run":
        with prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(prior.GPU)
            torch.set_num_threads(4)
            for name in ROLES:
                collect(p, r, name)
        summarize(r)
    elif args.stage == "report":
        summarize(r)
