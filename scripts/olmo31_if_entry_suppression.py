"""Test whether a native non-Okay first action carries any transferable IF gain."""

import argparse
import fcntl
import gc
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import ifeval_run as official
from scripts import olmo31_if_value_transport as earlier
from scripts.ifeval_run import sha, verify, write_json

REF, prior = earlier.REF, earlier.prior
REPORT = REF.REPORT / "if_entry_suppression"
WORK = prior.ROOT / "olmo31_if_entry_suppression"
LOCK = REPORT / "protocol.json"
read = earlier.read
GROUPS = ("json", "quote", "title", "dual")
PROMPTS = {
    "fit": {
        "json": (
            "Archive a desk specimen as a JSON object. Its label is Ilex, its texture is matte, and its count is 7. Return JSON only.",
            "Describe the Verdal reading lamp in valid JSON. It is green and it has two brightness levels. No headings or introduction.",
            "The bridge sensor is Pell, its voltage is 5, and its case is gray. Respond with a valid JSON object containing these facts.",
            "Convert an inventory note to JSON: sample name Harven, quantity 9, rack B. The whole response must parse as JSON.",
        ),
        "quote": (
            "Imagine a librarian at a winter harbor. Say one thing the librarian could tell a visitor. Put the entire response in double quotation marks and use no commas.",
            "Offer one brief line of advice to the keeper of a moth garden. The whole answer should be enclosed in double quotes. Avoid commas.",
            "Invent a welcome for the desert kite museum. Surround the whole response with double quotes. Do not use a comma.",
            "Describe what a tiny clock can teach a fox. Put double quotation marks around the full answer. Include no commas.",
        ),
        "title": (
            "Tell a fable about a teapot carried downstream on a raft. Put a title in double angle brackets. Write fewer than 25 words total.",
            "Write a microstory about a glass seed found on a lighthouse stair. Give it a title between double angle brackets and use under 25 words in total.",
            "Write a tiny story about an onion that keeps a diary. Use a title surrounded by double angle brackets, and keep the entire reply below 25 words.",
            "Invent a tiny tale about a paper beetle. Put the title between double angle brackets and write fewer than 25 words.",
        ),
        "dual": (
            "Answer in two different ways: should the moonlit bakery ring its bell at dawn? Separate the responses by a line that contains six asterisks. Include exactly two responses.",
            "Give two different meanings for the name Velvet Channel. Separate the two responses with exactly six asterisks on a line by itself.",
            "Describe two approaches to repairing a kite with a torn tail. Provide two distinct responses separated by a line of six asterisks.",
            "Offer two contrasting pitches for a museum of wooden locks. Divide the two responses with a separate line containing six asterisks.",
        ),
    },
    "shadow": {
        "json": (
            "Encode a visit to the quill shop as a single valid JSON object: buyer Otmar, purchase six quills, currency shells. Do not surround it with prose.",
            "From the note 'blue dye, 12 jars, shelf four', produce one valid JSON object. The response should contain just that JSON.",
        ),
        "quote": (
            "Give a very short epitaph for a famous compass. Put the full response in double quotes. Commas are forbidden.",
            "Write a full line a wooden puppet might say to a lantern. Enclose every word of the response in double quotation marks. Use no commas.",
        ),
        "title": (
            "Write a short story about a salt merchant who trades a shadow. Include a title between double angle brackets and keep the whole answer under 25 words.",
            "Tell a tiny tale about a lost shoelace. Title the tale with double angle brackets and write fewer than twenty-five words altogether.",
        ),
        "dual": (
            "Give two separate answers to this question: what could a moss-covered key open? Put a line of exactly six asterisks between the two responses.",
            "Describe two different uses for a broken weather vane. Have separate responses divided by a line with six asterisks and nothing else.",
        ),
    },
}


def make_cases(split):
    specs = {
        "json": (["detectable_format:json_format"], [{}]),
        "quote": (["startend:quotation", "punctuation:no_comma"], [{}, {}]),
        "title": (
            ["detectable_format:title", "length_constraints:number_words"],
            [{}, {"relation": "less than", "num_words": 25}],
        ),
        "dual": (["combination:two_responses"], [{}]),
    }
    offset = 70000 if split == "fit" else 71000
    return [
        {
            "key": offset + 32 * j + i,
            "family": family,
            "prompt": text,
            "instruction_id_list": specs[family][0],
            "kwargs": specs[family][1],
        }
        for j, family in enumerate(GROUPS)
        for i, text in enumerate(PROMPTS[split][family])
    ]


def freeze():
    parent, last = earlier.freeze()
    if LOCK.exists():
        rules = read(LOCK)
        for name, digest in rules["pins"].items():
            verify(Path(name), digest)
        return parent, rules
    cfg = read(official.DIRECT_CONFIG)
    _, split = official.dataset_split(cfg["dataset"])
    population = {
        row["key"]: row for row in map(json.loads, Path(cfg["dataset"]["path"]).read_text().splitlines())
    }
    previous = {x["key"] for x in last["ifeval_heldout"]}
    independent = sorted(
        set(split["holdout"]) - previous,
        key=lambda k: hashlib.sha256(f"olmo-if-natural-clock-v1/{k}".encode()).digest(),
    )[:12]
    suite = {k: make_cases(k) for k in ("fit", "shadow")}
    orig = [row["prompt"] for row in population.values()] + [q["prompt"] for q in last["format_heldout"]]
    orig += [q for pair in last["fit_pairs"] for q in pair]
    old = {earlier.terms(x) for x in orig}
    old_grams = set().union(*(earlier.shingles(x) for x in old))
    forbidden = old | {earlier.terms(q["prompt"]) for q in suite["shadow"]}
    for row in suite["fit"]:
        words = earlier.terms(row["prompt"])
        if words in forbidden or earlier.shingles(words) & old_grams:
            raise ValueError("An authored construction prompt overlaps an existing evaluation")
    protect = {d: {"fit": rows[:4], "shadow": rows[4:]} for d, rows in last["guards"].items()}
    data = {
        "pins": {
            str(p): sha(p)
            for p in (
                Path(__file__),
                Path(earlier.__file__),
                earlier.LOCK,
                earlier.REPORT / "results.json",
                REF.LOCK,
                official.DIRECT_CONFIG,
                Path(cfg["dataset"]["path"]),
                Path("src/drydistill/olmo_decode.py"),
            )
        },
        "models": {k: last["models"][k] for k in ("if_teacher", "fixed_masked")},
        "fit": suite["fit"],
        "shadow": suite["shadow"],
        "ifeval": [population[k] for k in independent],
        "guard": protect,
        "math_code": {k: [r["id"] for r in v[8:16]] for k, v in parent["dataset"].items()},
        "native": {
            "batch": 8,
            "context": 1536,
            "cap": 512,
            "official_cap": 1024,
            "stops": cfg["generation"]["stop_ids"],
        },
        "criteria": {
            "entry_text": "Okay",
            "minimum_support": 2,
            "minimum_support_families": 2,
            "max_relative_output_row_change": 0.15,
            "ridge": 0.025,
            "margin_target": 0.25,
            "seed": 2026122013,
            "dose_error_max": 0.005,
        },
        "construction": "Compare actual IF and anchor outcomes on fresh authored instruction checks. For each strict IF success, anchor failure and anchor Okay with a different natural IF first token, independently force a single teacher-first or the anchor's actual second-choice token. Only use the latter for fitting if it has a strict valid real-EOS suffix. Fit one existing Okay row within the orthogonal complement of actual successful Math/code states by minimum-norm ridge. Use a fixed random protected direction at the same rounded BF16 dose. Evaluate only independent cases after freezing the chosen mechanism.",
        "scope": "Raw entry salience, forced causal controls, natural global metrics separate. No official outputs or scores choose composition. Without enough causally supported demotions across two format families, stop before checkpoint fabrication.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, data)
    return parent, data


def prompts(items):
    cfg = read(official.DIRECT_CONFIG)
    return official.prompts(items, cfg["tokenizer"], cfg["generation"])[1]


@torch.no_grad()
def native_batch(model, decoder, tokenizer, items, data, scorer, *, forced=None):
    before = decoder.prefill
    received = []
    top_rows = {}
    call_count = 0

    def capture(_, args):
        received.append(args[0].detach().clone())

    def prefill(seq, slots):
        nonlocal call_count
        call_count += 1
        scores = before(seq, slots)
        if forced is not None:
            revised = scores.clone()
            for i, (r, _, _) in enumerate(items):
                t = forced.get(r["key"])
                if t is not None:
                    revised[i, t] = torch.inf
            scores_to_use = revised
        else:
            scores_to_use = scores
        ranks = scores.float().topk(8, dim=-1)
        native = scores.argmax(-1)
        other = scores.float().clone()
        other[:, tokenizer.token_to_id("Okay")] = -torch.inf
        runner = other.argmax(-1)
        for i, (r, _, _) in enumerate(items):
            top_rows[r["key"]] = {
                "argmax": int(native[i]),
                "ids": ranks.indices[i].tolist(),
                "logits": ranks.values[i].tolist(),
                "okay_score": float(scores[i, tokenizer.token_to_id("Okay")]),
                "non_okay_argmax": int(runner[i]),
                "non_okay_score": float(other[i, runner[i]]),
            }
        return scores_to_use

    old_rows = decoder.prefill
    decoder.prefill = prefill
    handle = model.lm_head.register_forward_pre_hook(capture)
    baseline = prior.external.WitnessTokenizer(tokenizer)
    cfg = read(official.DIRECT_CONFIG)
    rows = []
    try:
        for item, text, n, end in decoder.generate(
            items, data["native"]["stops"], baseline, lambda *_: False
        ):
            raw = list(baseline.ids)
            if len(raw) != n or tokenizer.decode(raw, skip_special_tokens=False) != text:
                raise ValueError("Native inference changed the recorded continuation")
            final, _ = official.final_response(
                text, cfg["tokenizer"]["answer_marker"], True, cfg["tokenizer"]["prefill_suffix"]
            )
            score = official.score(item, final, scorer, cfg["generation"]["seed"])
            rows.append(
                {
                    "key": item["key"],
                    "family": item.get("family", "official"),
                    "first": raw[0] if raw else None,
                    "tokens": raw,
                    "text": text,
                    "strict": score["strict"],
                    "finish": end,
                    "strict_eos": score["strict"] and end == "eos",
                    "entry": top_rows[item["key"]],
                }
            )
    finally:
        decoder.prefill = old_rows
        handle.remove()
    if call_count != 1 or len(rows) != len(items) or not received:
        raise ValueError("Each fixed cohort must be prefetched exactly once")
    if any(
        r["first"] is not None and r["first"] != (forced or {}).get(r["key"], r["entry"]["argmax"])
        for r in rows
    ):
        raise ValueError("A first-token causal control did not replay the planned entry")
    return rows, {item["key"]: received[0][i].cpu() for i, (item, _, _) in enumerate(items)}


def native(model, tokenizer, cases, data, scorer, forced=None, official_cases=False):
    native_cfg = data["native"]
    cap = native_cfg["official_cap"] if official_cases else native_cfg["cap"]
    all_items = [(r, ids, cap) for r, ids, _ in prompts(cases)]
    receipt, results = {}, []
    with decoder_layer_rope():
        dec = Decoder(model, batch=native_cfg["batch"], context=native_cfg["context"])
        for start in range(0, len(all_items), native_cfg["batch"]):
            items = all_items[start : start + native_cfg["batch"]]
            rows, states = native_batch(model, dec, tokenizer, items, data, scorer, forced=forced)
            results.extend(rows)
            receipt.update(states)
    return results, receipt


@torch.inference_mode()
def protected(model, data, part):
    seqs = []
    for groups in data["guard"].values():
        for item in groups[part]:
            width = len(item["completion"])
            for i in dict.fromkeys((0, 1, 8, 32, width // 2, width)):
                if i <= width:
                    seqs.append(item["context"] + item["completion"][:i])
    vectors, logits = [], []
    with decoder_layer_rope():
        dec = Decoder(model, batch=data["native"]["batch"], context=data["native"]["context"])
        handle = model.lm_head.register_forward_pre_hook(lambda _, s: vectors.append(s[0].float().clone()))
        try:
            for i in range(0, len(seqs), data["native"]["batch"]):
                batch = seqs[i : i + data["native"]["batch"]]
                logits.append(dec.prefill(batch, list(range(len(batch)))).float().clone())
        finally:
            handle.remove()
    return torch.cat(vectors), torch.cat(logits), sum(map(len, seqs))


def load(spec):
    earlier.verify_weights(spec)
    return prior.load_model(Path(spec["path"]), prior.GPU)


def realized_sham(w, g, goal, seed):
    v = torch.randn(w.numel(), generator=torch.Generator().manual_seed(seed)).to(prior.GPU)
    v = earlier.remove(v[None, :], g)[0]
    v = torch.nn.functional.normalize(v, dim=0)
    lo, hi, best = 0.0, 2 * goal**0.5, None
    for _ in range(18):
        s = (lo + hi) / 2
        end = (w.float() + s * v).to(torch.bfloat16)
        e = earlier.energy(w, end)
        error = abs(e / goal - 1)
        if best is None or error < best[0]:
            best = (error, end, e)
        if e < goal:
            lo = s
        else:
            hi = s
    return best


def export(model, data, role, scale, count):
    root = WORK / role
    root.mkdir(exist_ok=False)
    for f in Path(data["models"]["fixed_masked"]["path"]).iterdir():
        if f.suffix in (".json", ".jinja", ".txt") and f.name not in ("source.json", "fusion.json"):
            shutil.copyfile(f, root / f.name)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if sum(v.numel() for v in state.values()) != count:
        raise ValueError("Unexpected physical checkpoint count")
    file = root / "model.safetensors"
    save_file(state, file, metadata={"format": "pt"})
    rec = {
        "protocol_sha256": sha(LOCK),
        "physical_parameters": count,
        "dose": scale,
        "model": {"path": str(root), "shards": {file.name: sha(file)}},
    }
    write_json(REPORT / f"{role}.json", rec)
    return rec["model"]


@torch.no_grad()
def native_math_code(model, tokenizer, plan, data):
    scores = {}
    witness = prior.external.WitnessTokenizer(tokenizer)
    for domain, ids in data["math_code"].items():
        wanted = set(ids)
        queue = [(r, r["input_ids"], plan["max_new"][domain]) for r in plan["dataset"][domain]]
        context = ((max(len(p) + cap for _, p, cap in queue) + 127) // 128) * 128
        with decoder_layer_rope():
            dec = Decoder(model, batch=plan["batch"][domain], context=context)
            rows = []
            for case, text, n, end in dec.generate(queue, plan["stops"], witness, lambda *_: False):
                if case["id"] not in wanted:
                    continue
                tokens = list(witness.ids)
                if len(tokens) != n or tokenizer.decode(tokens, skip_special_tokens=False) != text:
                    raise ValueError("Original native source IDs changed")
                valid, value = REF.correct(domain, case, text)
                rows.append(
                    {
                        "id": case["id"],
                        "tokens": tokens,
                        "finish": end,
                        "correct": valid,
                        "answer_or_verdict": value,
                    }
                )
                if len(rows) == len(wanted):
                    break
        if {r["id"] for r in rows} != wanted:
            raise ValueError("Incomplete parallel math/code diagnostic")
        scores[domain] = rows
    return scores


def run(plan, data):
    cfg = read(official.DIRECT_CONFIG)
    scorer = official.prepare_scorer(cfg["scorer"], cfg["dataset"])
    token = Tokenizer.from_file(str(Path(data["models"]["fixed_masked"]["path"]) / "tokenizer.json"))
    okay = token.token_to_id(data["criteria"]["entry_text"])
    teacher = load(data["models"]["if_teacher"])
    teacher_rows, _ = native(teacher, token, data["fit"], data, scorer)
    teacher_shadow, _ = native(teacher, token, data["shadow"], data, scorer)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    model = load(data["models"]["fixed_masked"])
    anchor, inputs = native(model, token, data["fit"], data, scorer)
    anchor_shadow, _ = native(model, token, data["shadow"], data, scorer)
    by_teacher = {x["key"]: x for x in teacher_rows}
    examples = {x["key"]: x for x in data["fit"]}
    good = [
        r
        for r in anchor
        if not r["strict_eos"]
        and r["entry"]["argmax"] == okay
        and by_teacher[r["key"]]["strict_eos"]
        and by_teacher[r["key"]]["first"] not in (None, okay)
    ]
    alternatives = {r["key"]: r["entry"]["non_okay_argmax"] for r in good}
    teacher_first = {r["key"]: by_teacher[r["key"]]["first"] for r in good}
    forced_teacher, native_alternatives = [], []
    if good:
        # Preserve the same locked native batch shapes in every arm.
        forced_teacher, _ = native(model, token, data["fit"], data, scorer, forced=teacher_first)
        native_alternatives, _ = native(model, token, data["fit"], data, scorer, forced=alternatives)
    supports = [r["key"] for r in native_alternatives if r["key"] in alternatives and r["strict_eos"]]
    families = {examples[i]["family"] for i in supports}
    fit = {
        "protocol_sha256": sha(LOCK),
        "okay": okay,
        "teacher": teacher_rows,
        "anchor": anchor,
        "teacher_shadow": teacher_shadow,
        "anchor_shadow": anchor_shadow,
        "teacher_first": forced_teacher,
        "anchor_second": native_alternatives,
        "eligible": list(alternatives),
        "fit_support": supports,
        "support_families": sorted(families),
        "natural_teacher_input_tokens": sum(len(ids) for _, ids, _ in prompts(data["fit"] + data["shadow"])),
    }
    write_json(REPORT / "entry_causal_audit.json", fit)
    print("causal support", len(good), len(supports), sorted(families), flush=True)
    rules = data["criteria"]
    if len(supports) < rules["minimum_support"] or len(families) < rules["minimum_support_families"]:
        return
    guards, _, fit_cost = protected(model, data, "fit")
    _, before, shadow_cost = protected(model, data, "shadow")
    basis = earlier.orth(torch.nn.functional.normalize(guards, dim=-1))
    matrix = torch.stack([inputs[i] for i in supports]).float().to(prior.GPU)
    design = earlier.remove(matrix, basis)
    values = {r["key"]: r["entry"] for r in good}
    target = torch.tensor(
        [values[i]["okay_score"] - values[i]["non_okay_score"] + rules["margin_target"] for i in supports],
        device=prior.GPU,
    )
    gram = design @ design.T
    regression = design.T @ torch.linalg.solve(
        gram + rules["ridge"] * gram.diag().mean() * torch.eye(len(gram), device=prior.GPU), target
    )
    weight = model.lm_head.weight[okay]
    original = weight.detach().clone()
    cap = rules["max_relative_output_row_change"] * original.float().norm()
    factor = (cap / regression.norm()).clamp(max=1.0)
    candidate = (original.float() - factor * regression).to(torch.bfloat16)
    target_e = earlier.energy(original, candidate)
    if target_e <= 0:
        raise ValueError("The closed-form edit is entirely below actual BF16 precision")
    error, random, dose = realized_sham(original, basis, target_e, rules["seed"])
    if error > rules["dose_error_max"]:
        raise ValueError("The random control does not match rounded model dose")
    report = {
        "protocol_sha256": sha(LOCK),
        "guard_rank": len(basis),
        "fit_guard_positions": len(guards),
        "forward_input_tokens": {"guard_fit": fit_cost, "guard_shadow": shadow_cost},
        "guarded_residual_fraction": float(design.norm() / matrix.norm()),
        "scale": float(factor),
        "actual_bf16_row_doses": {"entry": target_e, "control": dose},
        "relative_dose_error": error,
        "rows": {},
    }
    for role, w, e in zip(("entry", "control"), (candidate, random), (target_e, dose), strict=True):
        with torch.no_grad():
            weight.copy_(w)
        artifact = export(model, data, role, e, plan["parameters"])
        _, after, _ = protected(model, data, "shadow")
        ref = before.log_softmax(-1)
        kl = float((ref.exp() * (ref - after.log_softmax(-1))).sum(-1).mean())
        top = int((before.argmax(-1) == after.argmax(-1)).sum())
        synthetic_shadow, _ = native(model, token, data["shadow"], data, scorer)
        iveval, _ = native(model, token, data["ifeval"], data, scorer, official_cases=True)
        report["rows"][role] = {
            "guard_positions": len(before),
            "guard_top1_preserved": top,
            "guard_kl": kl,
            "shadow": synthetic_shadow,
            "ifeval": iveval,
            "model": artifact,
        }
        write_json(REPORT / "physical_and_ifeval.json", report)
        report["rows"][role]["math_code"] = native_math_code(model, token, plan, data)
        write_json(REPORT / "physical_and_ifeval.json", report)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    native_refs = {}
    for role in ("fixed_masked", "if_teacher"):
        fresh = load(data["models"][role])
        native_refs[role], _ = native(fresh, token, data["ifeval"], data, scorer, official_cases=True)
        del fresh
        gc.collect()
        torch.cuda.empty_cache()
    report["reference_ifeval"] = native_refs
    report["reference_math_code"] = {
        role: {d: [REF.evidence(plan, role, d)[i] for i in ids] for d, ids in data["math_code"].items()}
        for role in ("fixed_masked", "code31", "math31")
    }
    write_json(REPORT / "physical_and_ifeval.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    p, d = freeze()
    print("native entry study frozen", sha(LOCK), flush=True)
    if args.stage == "run":
        with prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.set_num_threads(4)
            torch.cuda.set_device(prior.GPU)
            run(p, d)
