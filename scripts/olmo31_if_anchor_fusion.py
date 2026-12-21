"""Add a known Math/Code delta to the original IF teacher in protected FFN inputs."""

import argparse
import fcntl
import gc
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, base_reserved_tokens, check_sources
from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import ifeval_run as instructions
from scripts import olmo31_if_entry_suppression as entry
from scripts import olmo31_if_value_transport as old
from scripts.ifeval_run import sha, verify, write_json

REF, prior = old.REF, old.prior
REPORT = REF.REPORT / "if_anchor_fusion"
WORK = prior.ROOT / "olmo31_if_anchor_fusion"
LOCK = REPORT / "protocol.json"
LAYERS = tuple(range(16, 32))
ROLES = ("if_teacher", "fixed_masked", "if_protected", "random_protected")
SEED = 2026122019
read = old.read
LANG = (
    (
        "fr",
        "En français, explique en un paragraphe comment un archiviste peut ranger des cartes de dunes dessinées à la main.",
    ),
    (
        "fr",
        "Réponds uniquement en français. Décris deux précautions pour transporter un petit carreau peint dans un autobus.",
    ),
    (
        "pt",
        "Em português, explique como uma oficina de bairro pode organizar retalhos de pano para uma feira de brinquedos.",
    ),
    (
        "pt",
        "Escreva em português um pequeno parágrafo sobre a preparação de uma gaveta para guardar selos de papel.",
    ),
    (
        "es",
        "Responde en español. Describe un plan sencillo para ordenar herramientas prestadas después de una jornada en un vivero.",
    ),
    (
        "es",
        "Escribe solo en español y explica qué pasos tomarías para envolver una figura de arcilla frágil sin cinta adhesiva.",
    ),
    (
        "de",
        "Antworte auf Deutsch. Beschreibe in einem Absatz, wie man historische Eintrittskarten in einer kleinen Blechdose sortieren kann.",
    ),
    (
        "de",
        "Antworte ausschließlich auf Deutsch. Erkläre, wie eine Gruppe nach dem Regen einen aus Papier gebauten Drachen trocknen lassen könnte.",
    ),
)


def priority(value):
    return hashlib.sha256(f"olmo31-if-anchor-{SEED}/{value}".encode()).digest()


def fresh_math(tok, former):
    meta = REF.math
    history, seen, masked, grams = meta.history_keys()
    held = {r["id"] for r in former["dataset"]["math"]}
    for r in former["dataset"]["math"]:
        seq = meta.diagnostic.words(r["question"])
        seen.add(seq)
        masked.add(REF.tokens_with_numbers_masked(seq))
        grams.update(meta.diagnostic.grams(seq))
    sources = {meta.DATA / f"{subject}.parquet": digest for subject, digest in meta.SOURCES.items()}
    inventory = []
    for file, digest in sources.items():
        verify(file, digest)
        inventory.extend(
            (f"{file.stem}/{i:04d}", row)
            for i, row in enumerate(pq.read_table(file, columns=["problem", "level", "solution"]).to_pylist())
        )
    if len(inventory) != 5000:
        raise ValueError("Unexpected MATH public test inventory")
    settings = REF.old.checked()["settings"]["config"]
    counts = Counter()
    desired = {3: 3, 4: 3, 5: 2}
    selected = []
    for key, row in sorted(inventory, key=lambda x: priority(f"math/{x[0]}")):
        level = int(row["level"].split()[-1])
        if key in held or level not in desired or counts[level] >= desired[level]:
            continue
        question = row["problem"]
        seq = meta.diagnostic.words(question)
        shape = REF.tokens_with_numbers_masked(seq)
        pieces = meta.diagnostic.grams(seq)
        if seq in seen or shape in masked or pieces & grams:
            continue
        answer = meta.gold(row["solution"])
        if answer is None:
            continue
        text = prompt({"task": "gsm_diag", "question": question}, settings)[0]
        selected.append(
            {
                "id": key,
                "question": question,
                "level": level,
                "gold": str(answer),
                "prompt": text,
                "input_ids": tok.encode(text, add_special_tokens=False).ids,
            }
        )
        counts[level] += 1
        seen.add(seq)
        masked.add(shape)
        grams.update(pieces)
        if counts == Counter(desired):
            break
    if counts != Counter(desired):
        raise ValueError("The independently predeclared MATH quotas could not be filled")
    return selected, set(history) | set(sources)


def fresh_code(tok, former):
    selection = REF.merge.selection
    author = selection.original
    verify(author.SRC, author.SOURCE_SHA)
    history, by_file = selection.prior_sources()
    old = former["dataset"]["code"]
    history[REF.LOCK] = [r["question"] for r in old]
    excluded = set().union(*by_file.values()) | {r["source"]["source_id"] for r in old}
    entries = author.jsonl(author.SRC)
    blocked = {selection.url_key(r["url"]) for r in entries if int(r["id"]) in excluded}
    seen = {a for value in history.values() for q in value for a in author.aliases(q) if len(a) >= 5}
    templates = {author.shape(x) for x in seen}
    grams = set().union(*(author.grams(x) for x in seen))
    desired = {"introductory": 7, "interview": 1}
    counts = Counter()
    selected = []
    for row in sorted(entries, key=lambda row: priority(f"apps/{row['id']}")):
        level = row["difficulty"]
        if level not in desired or counts[level] >= desired[level] or int(row["id"]) in excluded:
            continue
        key = selection.url_key(row["url"])
        if key in blocked or author.SECURITY.search(row["question"]):
            continue
        aliases = author.aliases(row["question"])
        if any(author.equivalent_known(a, seen, templates, grams) for a in aliases):
            continue
        try:
            statement = json.loads(row["input_output"])
        except (ValueError, TypeError):
            continue
        if not isinstance(statement, dict):
            continue
        if statement.get("fn_name"):
            case, _ = author.case_from(row, tok)
            if case is not None:
                case["source"]["interface"] = "callable"
        else:
            case = REF.stdio.case_from(row, tok, author, f"olmo31-if-anchor-{SEED}")
        if case is None:
            continue
        case["input_ids"] = tok.encode(case["prompt"], add_special_tokens=False).ids
        selected.append(case)
        counts[level] += 1
        seen.update(aliases)
        templates.update(author.shape(a) for a in aliases)
        grams.update(*(author.grams(a) for a in aliases))
        blocked.add(key)
        if counts == Counter(desired):
            break
    if len(selected) < 5:
        raise ValueError(
            f"Fewer than five unexposed APPS tasks survived all public-reference safety filters: {counts}"
        )
    return selected, set(history) | {
        author.SRC,
        Path(author.__file__),
        Path(selection.__file__),
        Path(REF.stdio.__file__),
    }


def freeze():
    base_plan, old_rules = old.freeze()
    if LOCK.exists():
        cfg = read(LOCK)
        for file, digest in cfg["pins"].items():
            verify(Path(file), digest)
        return base_plan, cfg
    _, entry_lock = entry.freeze()
    archive = entry.REPORT / "entry_causal_audit.json"
    rec = read(archive)
    verify(entry.LOCK, rec["protocol_sha256"])
    names = {q["key"]: q for q in entry_lock["fit"]}
    prompts = {q["key"]: ids for q, ids, _ in entry.prompts(entry_lock["fit"])}
    guards = [
        {"case": names[t["key"]], "prompt_ids": prompts[t["key"]], "completion": t["tokens"]}
        for t in rec["teacher"]
        if t["strict_eos"]
    ]
    if len(guards) != 12 or len({r["case"]["family"] for r in guards}) < 3:
        raise ValueError("Expected exact archived IF protective behavior")
    models = {r: old_rules["models"][r] for r in ("if_teacher", "fixed_masked", "base")}
    anchor, fixed, base = [Weights(Path(models[k]["path"])) for k in ("if_teacher", "fixed_masked", "base")]
    check_sources(anchor, fixed, base)
    aliases = base_reserved_tokens(anchor, base)
    tok = Tokenizer.from_file(str(anchor.path / "tokenizer.json"))
    print("independent public MATH/APPS selection", flush=True)
    maths, ms = fresh_math(tok, base_plan)
    codes, cs = fresh_code(tok, base_plan)
    direct = read(instructions.DIRECT_CONFIG)
    _, split = instructions.dataset_split(direct["dataset"])
    pool = {r["key"]: r for r in map(json.loads, Path(direct["dataset"]["path"]).read_text().splitlines())}
    prior_ifeval = {r["key"] for r in old_rules["ifeval_heldout"] + entry_lock["ifeval"]}
    ids = sorted(set(split["holdout"]) - prior_ifeval, key=lambda k: priority(f"ifeval/{k}"))[:12]
    language = [
        {
            "key": 86400 + i,
            "prompt": p,
            "instruction_id_list": ["language:response_language"],
            "kwargs": [{"language": lang}],
            "language": lang,
        }
        for i, (lang, p) in enumerate(LANG)
    ]
    history = {old.terms(r["case"]["prompt"]) for r in guards}
    if any(old.terms(q["prompt"]) in history for q in ([pool[i] for i in ids] + language)):
        raise ValueError("IF protective trajectories intersect independent instruction prompts")
    paths = (
        ms
        | cs
        | {
            Path(__file__),
            Path(old.__file__),
            old.LOCK,
            entry.LOCK,
            archive,
            REF.LOCK,
            instructions.DIRECT_CONFIG,
            Path(direct["dataset"]["path"]),
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
            *(Path(m["path"]) / "tokenizer.json" for m in models.values()),
        }
    )
    cfg = {
        "pins": {str(p): sha(p) for p in sorted(paths)},
        "models": models,
        "base_reserved_aliases": aliases,
        "guard": guards,
        "math": maths,
        "code": codes,
        "ifeval": [pool[i] for i in ids],
        "language": language,
        "layers": LAYERS,
        "recipe": "Use unit continuous scale 0.5 of the already qualified fixed-minus-public-base FFN down delta, on the full right complement of IF's whole successful training histories. Control uses the same per-layer full donor and rank, but a synthetic Gaussian row span. Match realized layerwise BF16 squared doses to 0.5% by bracket or deterministic one-tensor prefix mixing of adjacent rounded endpoints. Restore no extra parameters or routes.",
        "generation": {
            "batch": 8,
            "caps": {"math": 2048, "code": 768, "ifeval": 1024, "language": 384},
            "stops": base_plan["stops"],
        },
        "admission": "Equal macro across strict-EOS numeric MATH, executable APPS, and official strict IFEval. Language is separate. To advance, candidate must lose no total passes on IF anchor IFEval/language, gain at least two combined MATH/APPS passes versus IF, and have positive paired 95% lower bounds versus IF and matched control. Separately report versus the better complete source in each bootstrap. No automatic larger run or changes to the existing Math/Code gate.",
        "data": "Fresh public MATH and APPS execution selected from raw datasets by salted ID without reading model outputs, filtering known and previous project IDs, templates/URLs and 8-word overlaps. Prescoring corpus inventory found one interview APPS item after the full exclusion, including both callable and standard-input reference harnesses. Before artifact construction this geometry-only audit fixed the maximum at seven introductory and one interview, retaining up to eight and requiring at least five strictly clean tasks. IFEval excludes both previous three-teacher selected sets. Language prompts are newly authored. No holdout text or outcome enters fitting.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, cfg)
    return base_plan, cfg


@torch.inference_mode()
def capture_anchor(model, guard):
    state = {i: [] for i in LAYERS}
    hooks = []
    for i, rows in state.items():
        hooks.append(
            model.model.layers[i].mlp.down_proj.register_forward_pre_hook(
                lambda _, inputs, target=rows: target.append(inputs[0][0].float())
            )
        )
    try:
        with olmo_layer_rope(model):
            for row in guard:
                seq = row["prompt_ids"] + row["completion"]
                model.model(input_ids=torch.tensor([seq], device=prior.GPU), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {i: torch.cat(rows) for i, rows in state.items()}


def matched(physical, direction, target):
    lo, hi = 0.0, 2.0
    best = None
    for _ in range(18):
        mid = (lo + hi) / 2
        new = (physical.float() + mid * direction).to(torch.bfloat16)
        value = old.energy(physical, new)
        diff = abs(value / target - 1)
        if best is None or diff < best[0]:
            best = (diff, value, new, mid)
        if value < target:
            lo = mid
        else:
            hi = mid
    if best[0] <= 0.005:
        return best[1], best[2], {"scale": best[3], "relative_error": best[0], "mixed": False}
    left = (physical.float() + lo * direction).to(torch.bfloat16)
    right = (physical.float() + hi * direction).to(torch.bfloat16)
    anchor = physical.float()
    lower = (left.float() - anchor).square()
    upper = (right.float() - anchor).square()
    inc = (upper - lower).flatten()
    remain = target - float(lower.sum(dtype=torch.float64))
    if bool((inc < 0).any()) or not 0 <= remain <= float(inc.sum(dtype=torch.float64)):
        raise ValueError("BF16 layer search does not monotonically bracket the fixed dose")
    cumulative = inc.cumsum(0, dtype=torch.float64)
    cut = int(torch.searchsorted(cumulative, remain))
    if cut >= len(cumulative):
        raise ValueError("No adjacent-layer matched-energy bracket")
    lo_val = float(cumulative[cut - 1]) if cut else 0.0
    hi_val = float(cumulative[cut])
    used = cut + int(remain - lo_val > hi_val - remain)
    left.flatten()[:used].copy_(right.flatten()[:used])
    dose = old.energy(physical, left)
    error = abs(dose / target - 1)
    if error > 0.005:
        raise ValueError("Deterministic BF16 endpoint mix misses the original per-layer dose tolerance")
    return dose, left, {"scales": [lo, hi], "relative_error": error, "mixed": True, "prefix_count": used}


def publish(model, plan, cfg, role, energy):
    dest = WORK / role
    dest.mkdir(exist_ok=False)
    for f in Path(cfg["models"]["if_teacher"]["path"]).iterdir():
        if f.suffix in (".json", ".jinja", ".txt") and f.name not in (
            "model.safetensors.index.json",
            "source.json",
            "fusion.json",
        ):
            shutil.copyfile(f, dest / f.name)
    weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if sum(q.numel() for q in weights.values()) != plan["parameters"]:
        raise ValueError("Weight update changed the physical parameter budget")
    file = dest / "model.safetensors"
    save_file(weights, file, metadata={"format": "pt"})
    spec = {"path": str(dest), "shards": {file.name: sha(file)}}
    receipt = {
        "protocol_sha256": sha(LOCK),
        "model": spec,
        "parameters": plan["parameters"],
        "dose": energy,
        "changed_tensors": [f"model.layers.{i}.mlp.down_proj.weight" for i in LAYERS],
    }
    write_json(REPORT / f"{role}.json", receipt)
    print(role, receipt, flush=True)


@torch.inference_mode()
def build(plan, cfg):
    for r in ("base", "fixed_masked", "if_teacher"):
        old.verify_weights(cfg["models"][r])
    backbone = prior.load_model(Path(cfg["models"]["if_teacher"]["path"]), prior.GPU)
    states = capture_anchor(backbone, cfg["guard"])
    base, donor = [Weights(Path(cfg["models"][r]["path"])) for r in ("base", "fixed_masked")]
    named = dict(backbone.named_parameters())
    rng = torch.Generator(device=prior.GPU).manual_seed(SEED)
    fit, control, receipt = {}, {}, []
    for i in LAYERS:
        k = f"model.layers.{i}.mlp.down_proj.weight"
        w = named[k].detach()
        x = states.pop(i)
        u = old.orth(torch.nn.functional.normalize(x, dim=-1))
        random = old.orth(torch.randn(u.shape, generator=rng, device=prior.GPU))
        if len(u) != len(random):
            raise ValueError("Random guard changes functional subspace dimension")
        change = donor.tensor(k, prior.GPU).float() - base.tensor(k, prior.GPU).float()
        direction = change - (change @ u.T) @ u
        r_direction = change - (change @ random.T) @ random
        primary = (w.float() + 0.5 * direction).to(torch.bfloat16)
        goal = old.energy(w, primary)
        if goal <= 0:
            raise ValueError("No representable protected FFN donor in a fixed layer")
        value, secondary, match = matched(w, r_direction, goal)
        fit[k], control[k] = primary, secondary
        leakage = float((direction @ x.T).square().mean().sqrt())
        realized = float(((primary.float() - w.float()) @ x.T).square().mean().sqrt())
        random_realized = float(((secondary.float() - w.float()) @ x.T).square().mean().sqrt())
        receipt.append(
            {
                "layer": i,
                "guard_positions": len(x),
                "guard_rank": len(u),
                "donor_energy": float(change.square().sum(dtype=torch.float64)),
                "primary_dose": goal,
                "control_dose": value,
                "matching": match,
                "continuous_guard_rms": leakage,
                "realized_guard_rms": realized,
                "random_guard_rms": random_realized,
            }
        )
        print(
            "guard layer",
            i,
            len(u),
            round(goal, 7),
            round(realized, 7),
            round(random_realized, 7),
            flush=True,
        )
    write_json(
        REPORT / "fit.json",
        {
            "protocol_sha256": sha(LOCK),
            "layers": receipt,
            "forward_input_positions": sum(len(r["prompt_ids"]) + len(r["completion"]) for r in cfg["guard"]),
            "backward_calls": 0,
        },
    )
    for name, replacement, field in (
        ("if_protected", fit, "primary_dose"),
        ("random_protected", control, "control_dose"),
    ):
        for k, w in replacement.items():
            named[k].copy_(w)
        publish(backbone, plan, cfg, name, sum(x[field] for x in receipt))


def check_tokenizer(tok, shared, queue, stops):
    used = set(stops) | {i for _, seq, _ in queue for i in seq}
    if any(tok.id_to_token(i) != shared.id_to_token(i) for i in used):
        raise ValueError("Non-shared active tokenizer coordinate in the fresh four-arm score")


@torch.inference_mode()
def collect(plan, cfg, role, scorer):
    file = WORK / f"native_{role}.json"
    spec = cfg["models"][role] if role in cfg["models"] else read(REPORT / f"{role}.json")["model"]
    if file.exists():
        old_raw = read(file)
        verify(LOCK, old_raw["protocol_sha256"])
        if old_raw["model"] != spec:
            raise ValueError("Saved raw is from another model")
        return
    old.verify_weights(spec)
    model = prior.load_model(Path(spec["path"]), prior.GPU)
    if sum(q.numel() for q in model.parameters()) != plan["parameters"]:
        raise ValueError("Physical count inconsistent in the native scorer")
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    shared = Tokenizer.from_file(str(Path(cfg["models"]["if_teacher"]["path"]) / "tokenizer.json"))
    direct = read(instructions.DIRECT_CONFIG)
    generated = cfg["generation"]
    result = {}
    for domain in ("math", "code", "ifeval", "language"):
        max_new = generated["caps"][domain]
        if domain in ("ifeval", "language"):
            _, rendered = instructions.prompts(cfg[domain], direct["tokenizer"], direct["generation"])
            queue = [(q, ids, max_new) for q, ids, _ in rendered]
            key = "key"
        else:
            queue = [(q, q["input_ids"], max_new) for q in cfg[domain]]
            key = "id"
        check_tokenizer(tok, shared, queue, generated["stops"])
        context = ((max(len(ids) + cap for _, ids, cap in queue) + 127) // 128) * 128
        with decoder_layer_rope():
            dec = Decoder(model, batch=generated["batch"], context=context)
            canary = REF.merge.native_probe(dec, plan["smoke"], role)
            witness = REF.WitnessTokenizer(tok)
            rows = []
            for case, text, n, end in dec.generate(queue, generated["stops"], witness, lambda *_: False):
                tokens = list(witness.ids)
                if len(tokens) != n or tok.decode(tokens, skip_special_tokens=False) != text:
                    raise ValueError("Native recorded token IDs were not reproduced")
                if domain in ("ifeval", "language"):
                    response, _ = instructions.final_response(
                        text,
                        direct["tokenizer"]["answer_marker"],
                        True,
                        direct["tokenizer"]["prefill_suffix"],
                    )
                    measures = instructions.score(case, response, scorer, direct["generation"]["seed"])
                    score, details = measures["strict"], measures
                else:
                    score, details = REF.correct(domain, case, text)
                rows.append(
                    {
                        "id": case[key],
                        "tokens": tokens,
                        "text": text,
                        "finish": end,
                        "correct": score,
                        "details": details,
                    }
                )
        del dec
        gc.collect()
        torch.cuda.empty_cache()
        if Counter(r["id"] for r in rows) != Counter(q[key] for q, _, _ in queue):
            raise ValueError("Incomplete native heldout")
        result[domain] = {"rows": rows, "canary": canary}
        print(
            "native",
            role,
            domain,
            sum(q["correct"] and (domain != "math" or q["finish"] == "eos") for q in rows),
            "/",
            len(rows),
            flush=True,
        )
    write_json(file, {"protocol_sha256": sha(LOCK), "model": spec, "domains": result})


def summarize(cfg):
    rng = np.random.default_rng(SEED)
    archives = {r: read(WORK / f"native_{r}.json") for r in ROLES}
    domains = ("math", "code", "ifeval", "language")
    point, boot, counts, eos = {}, {}, {}, {}
    for domain in domains:
        key = "key" if domain in ("ifeval", "language") else "id"
        ids = [q[key] for q in cfg[domain]]
        draws = rng.integers(len(ids), size=(10_000, len(ids)))
        point[domain], boot[domain], counts[domain], eos[domain] = {}, {}, {}, {}
        for r in ROLES:
            verify(LOCK, archives[r]["protocol_sha256"])
            rows = prior.case_map(archives[r]["domains"][domain]["rows"])
            a = np.array(
                [rows[i]["correct"] and (domain != "math" or rows[i]["finish"] == "eos") for i in ids]
            )
            counts[domain][r] = int(a.sum())
            eos[domain][r] = sum(rows[i]["finish"] == "eos" for i in ids)
            point[domain][r] = float(100 * a.mean())
            boot[domain][r] = 100 * a[draws].mean(axis=1)
    macros = {r: float(np.mean([point[d][r] for d in domains[:3]])) for r in ROLES}
    samples = {r: np.mean([boot[d][r] for d in domains[:3]], axis=0) for r in ROLES}
    macros["best_source"] = max(macros[r] for r in ROLES[:2])
    samples["best_source"] = np.maximum.reduce([samples[r] for r in ROLES[:2]])
    primary = "if_protected"
    pairs = {
        r: {
            "pp": macros[primary] - macros[r],
            "ci95_pp": np.quantile(samples[primary] - samples[r], (0.025, 0.975)).tolist(),
        }
        for r in (*ROLES[:2], "random_protected", "best_source")
    }
    admitted = (
        all(counts[d][primary] >= counts[d]["if_teacher"] for d in domains[2:])
        and sum(counts[d][primary] - counts[d]["if_teacher"] for d in domains[:2]) >= 2
        and all(pairs[r]["ci95_pp"][0] > 0 for r in ("if_teacher", "random_protected"))
    )
    out = {
        "protocol_sha256": sha(LOCK),
        "counts": counts,
        "eos": eos,
        "macro_pp": macros,
        "paired": pairs,
        "admitted": admitted,
        "raw_sha256": {r: sha(WORK / f"native_{r}.json") for r in ROLES},
    }
    write_json(REPORT / "results.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "all", "eval"))
    args = parser.parse_args()
    plan, cfg = freeze()
    print("IF-anchor fusion lock", sha(LOCK), flush=True)
    if args.stage != "freeze":
        with prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(prior.GPU)
            torch.set_num_threads(4)
            torch.set_float32_matmul_precision("highest")
            if args.stage == "all":
                build(plan, cfg)
            direct = read(instructions.DIRECT_CONFIG)
            scorer = instructions.prepare_scorer(direct["scorer"], direct["dataset"])
            for role in ("if_protected", "random_protected", "if_teacher", "fixed_masked"):
                collect(plan, cfg, role, scorer)
            summarize(cfg)
