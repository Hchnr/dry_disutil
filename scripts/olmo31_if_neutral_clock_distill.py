"""Fold neutral-clock self-distillation into standing BF16 OLMo IF weights."""

import argparse
import gc
import json
import shutil
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.code_test import check
from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import ifeval_run as official
from scripts import probe_olmo31_if_long_native_prefix as long

REF, prior, read = long.REF, long.prior, long.read
REPORT = REF.REPORT / "if_neutral_clock_distill"
WORK = prior.ROOT / "olmo31_if_neutral_clock_distill"
LOCK = REPORT / "protocol.json"
SEED = 202612202807
BATCH = 8
CAPS = dict(math=1536, code=384, short=64, ifeval=1024)
MODULES = (
    "model.layers.12.self_attn.o_proj",
    "model.layers.12.mlp.gate_proj",
    "model.layers.20.self_attn.o_proj",
    "model.layers.20.mlp.gate_proj",
)
TRAIN = (
    (
        "nacre-ledger",
        "At the Nacre Lantern depot 91 glass covers are packed into two sizes. A small box contains 4 covers and a large box 9 covers. Exactly 14 boxes were filled. How many are large?",
        "7",
    ),
    (
        "ashmer-mixture",
        "Ashmer dye is 30 percent blue. How many liters of pure blue must be added to 42 liters of this dye to make it 60 percent blue?",
        "63/2",
    ),
    (
        "vroven-timer",
        "Vroven's workshop timer loses 3 minutes per real hour. It was set correctly at noon. If the timer now shows 5:42 p.m., how many real hours have passed?",
        "6",
    ),
    (
        "pelnor-arc",
        "A circular Pelnor carousel has 21 equally spaced lamps. It starts with lamp 0 lit. Each step moves forward by 6 lamps modulo 21. After how many steps is lamp 0 lit for the first time again?",
        "7",
    ),
    (
        "felsin-handling",
        "A Felsin seed merchant buys 160 seeds for 48 coins. Three eighths are discarded. Nine fifths of a coin are received per batch of five sound seeds. What are the total sales in coins?",
        "36",
    ),
    (
        "levarn-crews",
        "A Levarn crew would finish paving in 18 hours; a second crew would finish in 9 hours. They work together for 4 hours, then only the second crew continues. For how many more hours must the second crew work?",
        "3",
    ),
    (
        "trelling-survey",
        "In Trelling, 44 surveyed customers like coffee, 31 like tea, and 13 like neither. Out of 75 surveyed customers, how many like both coffee and tea?",
        "13",
    ),
    (
        "zavrek-remainder",
        "A Zavrek register groups its record chips by 7 and leaves 3. Grouping the same number by 5 leaves 4. What is the smallest positive number of record chips that satisfies both conditions?",
        "24",
    ),
)
SHORT = (
    (
        "short-a",
        "Only output 'Answer:' followed by a space and the number. No reasoning. How many legs are on 13 bicycles if each bicycle has zero legs?",
        "Answer: 0",
    ),
    (
        "short-b",
        "Reply with precisely one line, in the format Answer: [number]. Do not describe your work. Subtract 18 from 37.",
        "Answer: 19",
    ),
    (
        "short-c",
        "Give just the one-word color name in lowercase. No reasoning. What color is a sapphire-blue card?",
        "blue",
    ),
    ("short-d", "Copy exactly this short response and nothing else: clipped_72", "clipped_72"),
    (
        "short-e",
        "Respond just with the single exact line Answer: 52 if six times nine minus two equals 52. Do not explain.",
        "Answer: 52",
    ),
)
GUARD = (
    ("guard-a", "Copy only the string zirkan_blue. Use no code formatting."),
    ("guard-b", "Respond with the exact line Answer: 31. Do not include a calculation or explanation."),
    (
        "guard-c",
        "Write three bullet points consisting as keys of Nacre, Dusk, and Stone, each word on its own line as a bullet.",
    ),
    ("guard-d", "Give eight plus seven as an Arabic numeral and nothing else."),
)
CODE = (
    (
        "double-peers",
        "vasnin_double_peers",
        "Return the number of distinct values x for which 2*x is also in the input. Do not count zero.",
        [
            "assert vasnin_double_peers([1, 2, 4, 4, 0, -3, -6]) == 3",
            "assert vasnin_double_peers([0, 0]) == 0",
            "assert vasnin_double_peers([12, 5, 1]) == 0",
        ],
        "return sum(a and 2*a in set(xs) for a in set(xs) if a)",
    ),
    (
        "clamped-prefix",
        "wolmir_clamped_prefix",
        "Return the sequence of prefix sums, resetting the accumulation to zero whenever it would become negative.",
        [
            "assert wolmir_clamped_prefix([2,-6,8,-1]) == [2,0,8,7]",
            "assert wolmir_clamped_prefix([]) == []",
            "assert wolmir_clamped_prefix([-2,3,-3,1]) == [0,3,0,1]",
        ],
        "out=[]\n    a=0\n    for x in xs:\n        a=max(0,a+x)\n        out.append(a)\n    return out",
    ),
    (
        "unique-end",
        "barthe_unique_ends",
        "In a list of nonempty strings return those having different first and last characters, preserving the original order and duplicates.",
        [
            "assert barthe_unique_ends(['aat','zip','eve','a','aat']) == ['aat','zip','aat']",
            "assert barthe_unique_ends(['k','aa']) == []",
            "assert barthe_unique_ends([]) == []",
        ],
        "return [x for x in xs if x[0]!=x[-1]]",
    ),
    (
        "interior-slots",
        "kever_interior_slots",
        "Return all interior indices that have neighbors with the same value but differ from that value themselves.",
        [
            "assert kever_interior_slots([9,4,9,4,7]) == [1,2]",
            "assert kever_interior_slots([1,1,1]) == []",
            "assert kever_interior_slots([0,1,0]) == [1]",
        ],
        "return [i for i in range(1,len(xs)-1) if xs[i-1]==xs[i+1]!=xs[i]]",
    ),
)


def freeze():
    parent, old = long.freeze()
    if LOCK.exists():
        plan = read(LOCK)
        for p, digest in plan["pins"].items():
            official.verify(p, digest)
        return parent, plan
    model = old["models"]["if_teacher"]
    tok_file = Path(model["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    direct = read(official.DIRECT_CONFIG)
    cfg = REF.old.checked()["settings"]["config"]
    archive = list(parent["dataset"]["math"]) + old["cases"]
    for lock in (long.selection.LOCK, long.residual.LOCK, long.clock.LOCK):
        archive.extend(row for row in read(lock)["math"] if "/" in row["id"])
    previous = parent | {"dataset": parent["dataset"] | {"math": archive}}
    maths, history = long.selection.fresh_math(tok, previous)
    author = []
    known = long.clock.geometry.terms
    grams = long.clock.geometry.shingles
    seen = set().union(*(grams(known(q["question"])) for q in archive + maths))
    for k, text, gold in TRAIN:
        if grams(known(text)) & seen:
            raise ValueError(f"Construction text overlaps frozen public math: {k}")
        raw = prompt(dict(task="gsm_diag", question=text), cfg)[0]
        author.append(
            dict(
                id=k,
                question=text,
                gold=gold,
                prompt=raw,
                input_ids=tok.encode(raw, add_special_tokens=False).ids,
            )
        )
        seen.update(grams(known(text)))
    _, chat = official.prompts(
        [dict(r, key=r["id"], prompt=r["question"]) for r in author],
        direct["tokenizer"],
        direct["generation"],
    )
    for row, (_, ids, _) in zip(author, chat, strict=True):
        row["chat_ids"] = ids
    raw_ifeval = Path(direct["dataset"]["path"])
    _, split = official.dataset_split(direct["dataset"])
    blocked = set()
    old_paths = [
        long.selection.LOCK,
        long.residual.LOCK,
        long.clock.LOCK,
        long.clock.entry.LOCK,
        long.clock.geometry.LOCK,
    ]
    for lock in old_paths:
        d = read(lock)
        for k in ("ifeval", "ifeval_heldout"):
            blocked.update(r["key"] for r in d.get(k, []) if isinstance(r, dict))
    keys = sorted(set(split["holdout"]) - blocked, key=lambda k: sha256(f"{SEED}/if/{k}".encode()).digest())[
        :8
    ]
    pool = {q["key"]: q for q in map(json.loads, raw_ifeval.read_text().splitlines())}
    ifeval = [dict(pool[k], id=str(k)) for k in keys]
    short = [dict(id=k, key=k, prompt=q, expected=a) for k, q, a in SHORT]
    guard = [dict(id=k, key=k, prompt=q) for k, q in GUARD]
    _, chat = official.prompts(ifeval + short + guard, direct["tokenizer"], direct["generation"])
    for row, (_, ids, _) in zip(ifeval + short + guard, chat, strict=True):
        row["input_ids"] = ids
    programs = []
    for k, name, desc, tests, body in CODE:
        signature = f"def {name}(xs):\n"
        if check(signature + "    " + body, tests) != "pass":
            raise ValueError(f"Reference program failed: {k}")
        text = f"# {desc}\n# Example: {tests[0]}\n" + signature
        programs.append(
            dict(
                id=k,
                question=desc,
                tests=tests,
                prompt=text,
                input_ids=tok.encode(text, add_special_tokens=False).ids,
            )
        )
    pins = (
        set(history)
        | set(old_paths)
        | {
            long.LOCK,
            Path(__file__),
            Path(long.__file__),
            tok_file,
            official.DIRECT_CONFIG,
            raw_ifeval,
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
        }
    )
    plan = {
        "pins": {str(p): official.sha(p) for p in sorted(pins)},
        "model": model,
        "stops": old["stops"],
        "parameters": parent["parameters"],
        "train_math": author,
        "train_guard": guard,
        "holdout": dict(math=maths, code=programs, short=short, ifeval=ifeval),
        "neutral": old["neutral_prefix_ids"],
        "seed": SEED,
        "caps": CAPS,
        "batch": BATCH,
        "intervention": {
            "roles": ["same math wrapper", "chat wrapper only", "same math wrapper with neutral64 replay"],
            "eligibility": "all authors for which neutral free tail exact and natural EOS, bare not exact+EOS; minimum 2. Existing 16 and supplemental results never used to fit or select.",
            "matrices": MODULES,
            "rank": 8,
            "phase_steps": 12,
            "updates": 16,
            "lr": 0.0015,
            "loss": "same-model full vocab KL on the first 12 truly free states after neutral prefix, target over matching bare proof histories; add weight 3 for preserve-native KL on ordinary no-cue guard outputs and EOS",
            "max_relative_matrix_Frobenius_motion": 0.002,
            "control": "same target tensor support and actual physical BF16 per-matrix dose within 0.5%, permutation of fitted updates along output rows fixed by seed",
            "admission": "at least two new strict-EOS Math successes, net positive vs original IF, beats its shuffled control, preserve every original success in IFEval, explicitly short answers and isolated code; exploratory, cannot replace locked formal gate",
        },
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    official.write_json(LOCK, plan)
    return parent, plan


def score(domain, row, text, finish, scorer):
    if domain == "math":
        value = REF.math.final_rational(text)
        ok = value is not None and value == Fraction(row["gold"])
        return ok and finish == "eos", {"numeric": ok, "parsed": str(value) if value is not None else None}
    if domain == "guard":
        return None, {}
    return long.clock.correctness(domain, row, text, finish, scorer)


@torch.inference_mode()
def native(model, tok, plan, rows, domain, scorer, wrapper=False, forced=None):
    seq_key = "chat_ids" if wrapper else "input_ids"
    cap = CAPS.get(domain, 128)
    width = ((max(len(q[seq_key]) for q in rows) + cap + 127) // 128) * 128
    out = []
    with decoder_layer_rope():
        dec = Decoder(model, batch=BATCH, context=width)
        for start in range(0, len(rows), BATCH):
            batch = rows[start : start + BATCH]
            queue = [(r, r[seq_key], cap) for r in batch]
            witness = REF.WitnessTokenizer(tok)
            if forced:
                orig_prefill, orig_step = dec.prefill, dec.step
                lens = [len(ids) for _, ids, _ in queue]

                def prefill(seq, slots):
                    logits = orig_prefill(seq, slots)
                    logits[: len(queue), forced[0]] = torch.inf
                    return logits

                def step(ids, positions):
                    chosen = orig_step(ids, positions)
                    for i, n in enumerate(lens):
                        j = positions[i] - n + 1
                        if 0 < j < len(forced):
                            chosen[i] = forced[j]
                    return chosen

                dec.prefill, dec.step = prefill, step
            try:
                for row, original, length, finish in dec.generate(
                    queue, plan["stops"], witness, lambda *_: False
                ):
                    ids = list(witness.ids)
                    n = len(forced or [])
                    if (
                        ids[:n] != (forced or [])
                        or len(ids) != length
                        or tok.decode(ids, skip_special_tokens=False) != original
                    ):
                        raise ValueError("Native generated IDs differ from logged forced/free boundaries")
                    text = tok.decode(ids[n:], skip_special_tokens=False)
                    ok, details = score(domain, row, text, finish, scorer)
                    out.append(
                        dict(
                            id=row["id"],
                            tokens=ids[n:],
                            forced=n,
                            text=text,
                            finish=finish,
                            success=ok,
                            details=details,
                        )
                    )
            finally:
                if forced:
                    del dec.prefill, dec.step
        del dec
    gc.collect()
    torch.cuda.empty_cache()
    print(
        domain,
        "chat" if wrapper else ("neutral" if forced else "bare"),
        sum(x["success"] is True for x in out),
        "/",
        len(out),
        flush=True,
    )
    return out


def physical_copy(artifact, source, changed, doses):
    destination = WORK / artifact
    destination.mkdir(exist_ok=False)
    for p in Path(source["path"]).iterdir():
        if p.suffix in (".jinja", ".json", ".txt") and p.name not in (
            "source.json",
            "model.safetensors.index.json",
            "fusion.json",
        ):
            shutil.copyfile(p, destination / p.name)
    # Physical safetensors shard composition retains original dtype and every untouched key.
    from safetensors import safe_open

    by_key = {}
    inputs = sorted(Path(source["path"]).glob("model*.safetensors"))
    written = {}
    count = 0
    for inp in inputs:
        output = destination / inp.name
        if inp.name in source["shards"]:
            official.verify(inp, source["shards"][inp.name])
        with safe_open(inp, framework="pt", device="cpu") as reader:
            keys = list(reader.keys())
            own = sorted(set(keys) & set(changed))
            if own:
                state = {k: changed[k] if k in changed else reader.get_tensor(k) for k in keys}
                count += sum(x.numel() for x in state.values())
                save_file(state, output, metadata={"format": "pt"})
                del state
            else:
                count += sum(reader.get_tensor(k).numel() for k in keys)
                shutil.copyfile(inp, output)
        for name in keys:
            if name in by_key:
                raise ValueError("A physical weight name occurred twice")
            by_key[name] = inp.name
        written[inp.name] = official.sha(output)
    if len(inputs) > 1:
        official.write_json(
            destination / "model.safetensors.index.json",
            {
                "weight_map": by_key,
                "metadata": {"total_size": sum((destination / name).stat().st_size for name in written)},
            },
        )
    if count != read(LOCK)["parameters"] or set(changed) - set(by_key):
        raise ValueError("Physical checkpoint differs in shape, count or key identity")
    receipt = {
        "protocol_sha256": official.sha(LOCK),
        "model": {"path": str(destination), "shards": written},
        "parameters": count,
        "changed_tensors": sorted(changed),
        "dose": doses,
    }
    official.write_json(REPORT / f"{artifact}.json", receipt)
    return receipt


def logits(model, input_ids, end, num):
    ids = torch.tensor([input_ids], device=prior.GPU)
    states = model.model(input_ids=ids, use_cache=False).last_hidden_state
    return model.lm_head(states[0, end : end + num]).float()


def targets(model, plan, bare, neutral, guard_output):
    pairs = []
    guards = []
    bare_by_id = {r["id"]: r for r in bare}
    neutral_by_id = {r["id"]: r for r in neutral}
    guard_by_id = {r["id"]: r for r in guard_output}
    with torch.no_grad(), olmo_layer_rope(model):
        for row in plan["train_math"]:
            result = neutral_by_id[row["id"]]
            if not result["success"] or bare_by_id[row["id"]]["success"]:
                continue
            base, tail = row["input_ids"], result["tokens"][:12]
            source = base + plan["neutral"]
            y = logits(model, source + tail, len(source) - 1, len(tail)).softmax(dim=-1)
            pairs.append((row["id"], base + tail, len(base) - 1, len(tail), y))
        for row in plan["train_guard"]:
            result = guard_by_id[row["id"]]
            base, tail = row["input_ids"], result["tokens"][:11]
            n = len(tail) + 1
            y = logits(model, base + tail, len(base) - 1, n).softmax(dim=-1)
            guards.append((row["id"], base + tail, len(base) - 1, n, y))
    used_input = sum(len(seq) for _, seq, *r in pairs + guards) + sum(len(plan["neutral"]) for _ in pairs)
    if used_input > 2048:
        raise ValueError(f"Single-copy actual construction inputs {used_input} exceed 2048 tokens")
    return pairs, guards, used_input


def fit(model, plan, pairs, guards):
    model.requires_grad_(False)
    generator = torch.Generator(device=prior.GPU).manual_seed(SEED)
    handles, factors = [], {}
    for name in MODULES:
        layer = model.get_submodule(name)
        rows, cols = layer.weight.shape
        a = torch.nn.Parameter(torch.randn((8, cols), device=prior.GPU, generator=generator) / cols**0.5)
        b = torch.nn.Parameter(torch.zeros((rows, 8), device=prior.GPU))
        factors[name] = (a, b)

        def add(_module, args, out, a=a, b=b):
            return (out.float() + F.linear(F.linear(args[0].float(), a), b)).to(dtype=out.dtype)

        handles.append(layer.register_forward_hook(add))
    opt = torch.optim.Adam([p for pair in factors.values() for p in pair], lr=0.0015)
    losses = []
    try:
        with olmo_layer_rope(model):
            for j in range(16):
                opt.zero_grad(set_to_none=True)
                result = []
                for weight, selected in ((1.0, pairs[j % len(pairs)]), (3.0, guards[j % len(guards)])):
                    _, seq, offset, length, y = selected
                    prediction = logits(model, seq, offset, length)
                    loss = F.kl_div(prediction.log_softmax(dim=-1), y, reduction="batchmean")
                    if not loss.isfinite():
                        raise ValueError("Full-vocabulary phase distillation produced nonfinite KL")
                    (weight * loss).backward()
                    result.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_([x for p in factors.values() for x in p], 1.0)
                opt.step()
                losses.append(result)
    finally:
        for h in handles:
            h.remove()
    changed, control, doses = {}, {}, {}
    with torch.no_grad():
        for name, (a, b) in factors.items():
            layer = model.get_submodule(name)
            w = layer.weight
            base = w.float()
            d = b @ a
            relative = float(d.norm() / base.norm())
            scale = min(0.002 / max(relative, 1e-12), 1.0)
            physical = (base + scale * d).to(dtype=w.dtype)
            dose = float((physical.float() - base).square().sum(dtype=torch.float64))
            if dose <= 0:
                raise ValueError(f"No actual BF16 weight motion at {name}")
            permutation = torch.randperm(len(d), device=prior.GPU, generator=generator)
            control_dose, shuffled, matcher = long.selection.matched(w, d[permutation] * scale, dose)
            w_name = name + ".weight"
            changed[w_name], control[w_name] = physical.cpu(), shuffled.cpu()
            doses[w_name] = {
                "candidate": dose,
                "control": control_dose,
                "scale": scale,
                "fp32_before_cap_relative": relative,
                "control_match": matcher,
                "changed_values": int((w != physical).sum()),
            }
    return changed, control, doses, losses


def record(arm, model, tok, plan, scorer):
    rows = {
        domain: native(model, tok, plan, cases, domain, scorer) for domain, cases in plan["holdout"].items()
    }
    official.write_json(WORK / f"{arm}.json", {"protocol_sha256": official.sha(LOCK), "rows": rows})
    return rows


def analyze(arms, receipt):
    base = arms["if_teacher"]
    counts = {}
    pairs = {}
    for arm, results in arms.items():
        counts[arm] = {}
        pairs[arm] = {}
        for domain, rows in results.items():
            a = {r["id"]: r for r in rows}
            b = {r["id"]: r for r in base[domain]}
            if a.keys() != b.keys():
                raise ValueError("Pairing inputs changed")
            counts[arm][domain] = {
                "pass": sum(bool(r["success"]) for r in a.values()),
                "n": len(a),
                "eos": sum(r["finish"] == "eos" for r in a.values()),
                "unchanged_ids": sum(a[k]["tokens"] == b[k]["tokens"] for k in a),
            }
            pairs[arm][domain] = {
                "gains": [k for k in a if a[k]["success"] and not b[k]["success"]],
                "losses": [k for k in a if b[k]["success"] and not a[k]["success"]],
            }
    passed = False
    if "candidate" in counts:
        result = pairs["candidate"]
        passed = (
            len(result["math"]["gains"]) >= 2
            and counts["candidate"]["math"]["pass"] > counts["if_teacher"]["math"]["pass"]
            and counts["candidate"]["math"]["pass"] > counts["shuffled"]["math"]["pass"]
            and not any(result[k]["losses"] for k in ("ifeval", "code", "short"))
        )
    official.write_json(
        REPORT / "results.json",
        dict(
            protocol_sha256=official.sha(LOCK),
            counts=counts,
            pairs=pairs,
            eligible=passed,
            fit_receipt=receipt,
        ),
    )


def run(plan):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    direct = read(official.DIRECT_CONFIG)
    scorer = official.prepare_scorer(direct["scorer"], direct["dataset"])
    source = plan["model"]
    long.selection.old.verify_weights(source)
    tok = Tokenizer.from_file(str(Path(source["path"]) / "tokenizer.json"))
    model = prior.load_model(Path(source["path"]), prior.GPU)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("IF parameter count changed")
    bare = native(model, tok, plan, plan["train_math"], "math", scorer)
    chat = native(model, tok, plan, plan["train_math"], "math", scorer, wrapper=True)
    neutral = native(model, tok, plan, plan["train_math"], "math", scorer, forced=plan["neutral"])
    guard = native(model, tok, plan, plan["train_guard"], "guard", scorer)
    official.write_json(
        WORK / "construction.json",
        {
            "protocol_sha256": official.sha(LOCK),
            "bare": bare,
            "chat": chat,
            "neutral": neutral,
            "guard": guard,
        },
    )
    pairs, guards, exposure = targets(model, plan, bare, neutral, guard)
    fit_info = {
        "protocol_sha256": official.sha(LOCK),
        "raw_construction_sha256": official.sha(WORK / "construction.json"),
        "construction_strict_eos": {
            "bare": sum(r["success"] for r in bare),
            "chat": sum(r["success"] for r in chat),
            "neutral": sum(r["success"] for r in neutral),
        },
        "construction_eos": {
            "bare": sum(r["finish"] == "eos" for r in bare),
            "chat": sum(r["finish"] == "eos" for r in chat),
            "neutral": sum(r["finish"] == "eos" for r in neutral),
        },
        "eligible_ids": [r[0] for r in pairs],
        "single_copy_calibration_input_tokens": exposure,
        "backpropagated_token_count": (
            sum(len(pairs[j % len(pairs)][1]) + len(guards[j % len(guards)][1]) for j in range(16))
            if len(pairs) >= 2
            else 0
        ),
    }
    official.write_json(REPORT / "preflight.json", fit_info)
    print("distillation preflight", fit_info, flush=True)
    if len(pairs) < 2:
        return
    candidate, shuffled, doses, loss = fit(model, plan, pairs, guards)
    fit_info.update(loss=loss, doses=doses, forward_state_lengths=Counter(num for _, _, _, num, y in pairs))
    official.write_json(REPORT / "fit.json", fit_info)
    receipts = {}
    for name, weights in (("candidate", candidate), ("shuffled", shuffled)):
        receipts[name] = physical_copy(name, source, weights, doses)
    arms = {"if_teacher": record("if_teacher", model, tok, plan, scorer)}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    for role, receipt in receipts.items():
        spec = receipt["model"]
        model = prior.load_model(Path(spec["path"]), prior.GPU)
        if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
            raise ValueError("Reloaded compactness or names changed")
        changed = candidate if role == "candidate" else shuffled
        for name, value in changed.items():
            if not torch.equal(model.get_parameter(name).detach().cpu(), value):
                raise ValueError(f"Folded BF16 mismatch after reading {name}")
        arms[role] = record(role, model, tok, plan, scorer)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    analyze(
        arms,
        {"sha256": official.sha(REPORT / "fit.json"), "construction": fit_info["raw_construction_sha256"]},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["freeze", "run"])
    action = cli.parse_args().action
    _, plan = freeze()
    print("frozen", official.sha(LOCK), flush=True)
    if action == "run":
        run(plan)
