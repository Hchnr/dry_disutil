"""Transfer IF value updates on matched format states inside a fixed Math/Code merge."""

import argparse
import fcntl
import gc
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, base_reserved_tokens, check_sources
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import ifeval_run as instructions
from scripts import olmo31_attention_terminal_transport as prior
from scripts.ifeval_run import sha, verify, write_json

REF = prior.external
REPORT = REF.REPORT / "if_value_transport"
WORK = prior.ROOT / "olmo31_if_value_transport"
LOCK = REPORT / "protocol.json"
LAYERS = (7, 13, 19, 25)
ARMS = ("if_projected", "if_rotated")
BASELINES = ("code31", "math31", "fixed_masked", "if_teacher")
read = prior.READ

PAIR_TEXT = (
    (
        "The ticket code is vroma-17 and its color is ochre.",
        "Answer in one exact JSON object with keys code and hue. No prose.",
    ),
    (
        "The return bin is rindle and the owner is mora.",
        "Render as two lines starting with BIN= then OWNER=. No other text.",
    ),
    ("The berries are named qualm and trabe.", "Join both values with a slash. Do not add spaces or words."),
    (
        "The two signals are amber and loop.",
        "Print each value in its own XML element named signal, adjacent, no surrounding text.",
    ),
    (
        "The room label is pekar and its zone is zeld.",
        "Return one compact JSON list with both values in their written order.",
    ),
    (
        "The artifact weighs 17 and its mark is dolm.",
        "Use exactly the form mark|weight, using the given values, without explanation.",
    ),
    (
        "The animal tag is zorvin and the stall tag is frelt.",
        "Place each value on its own line. Label them animal: and stall: in lowercase.",
    ),
    (
        "The short code is novad and its priority is five.",
        "Put only the values inside one pair of square brackets, divided by one semicolon.",
    ),
)
EXACT = (
    (
        "Dispatch item jervik belongs to crate omber. Output only item and crate separated by two ASCII colons.",
        "jervik::omber",
    ),
    (
        "The red exemplar is vesh and the blue exemplar is noxel. Return exactly two lines, first RED= then BLUE=, filling in the values and adding nothing else.",
        "RED=vesh\nBLUE=noxel",
    ),
    (
        "Put the token vinlora inside the XML element ref. Emit only that element, no additional whitespace inside it.",
        "<ref>vinlora</ref>",
    ),
    (
        "Copy the gate marker sutrel, then a caret, then the lane marker domvel. Do not include a heading or any surrounding punctuation.",
        "sutrel^domvel",
    ),
    (
        "Convert clerven and astrel to a single ordered Python tuple of strings. Use double quotes and exactly one space after the comma. Give no extra text.",
        '("clerven", "astrel")',
    ),
    (
        "Mark tag plexan and bay imdrel. The response must be a line beginning TAG: then its value, then one space and BAY: followed by its value. No other text.",
        "TAG:plexan BAY:imdrel",
    ),
    (
        "Output the label malsor inside braces, followed immediately by the label priven inside braces. Leave the labels in lowercase. Do not explain.",
        "{malsor}{priven}",
    ),
    (
        "Two status signals arrived in order: firnex and dalvon. Return only the two signals as lines prefixed with an asterisk and one space.",
        "* firnex\n* dalvon",
    ),
)


def source(role):
    folder = Path("data/models") / role
    manifest = read(folder / "source.json")
    return {
        "path": str(folder),
        "revision": manifest["revision"],
        "repo": manifest["repo"],
        "shards": {
            e["path"]: e["lfs"]["oid"] for e in manifest["entries"] if e["path"].endswith(".safetensors")
        },
    }


def terms(text):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def shingles(items):
    return {tuple(items[i : i + 8]) for i in range(len(items) - 7)}


def freeze():
    plan, old = prior.freeze()
    if LOCK.exists():
        data = read(LOCK)
        for path, digest in data["pins"].items():
            verify(Path(path), digest)
        return plan, data
    cfg = read(instructions.DIRECT_CONFIG)
    _, split = instructions.dataset_split(cfg["dataset"])
    pool = {r["key"]: r for r in map(json.loads, Path(cfg["dataset"]["path"]).read_text().splitlines())}
    keys = sorted(
        split["holdout"], key=lambda k: hashlib.sha256(f"olmo31-if-value-holdout/{k}".encode()).digest()
    )[:12]
    prompts = [(f"{a} {b}", f"{a} Tell me both facts in ordinary prose.") for a, b in PAIR_TEXT]
    evaluating = (
        [r["prompt"] for r in pool.values()]
        + [r["question"] for v in plan["dataset"].values() for r in v]
        + [x[0] for x in EXACT]
    )
    lines = {terms(q) for q in evaluating}
    common = set().union(*(shingles(q) for q in lines))
    for pair in prompts:
        for text in pair:
            q = terms(text)
            if q in lines or shingles(q) & common:
                raise ValueError("A synthetic construction prompt overlaps an evaluation prompt")
    guard = {
        d: [r for r in old["training"] if r["kind"] == "protect" and r["domain"] == d]
        for d in ("math", "code")
    }
    checkpoints = {r: plan["models"][r] for r in BASELINES[:3]}
    checkpoints["if_teacher"] = source("olmo-if")
    base = source("olmo-base")
    checkpoints.update(base=base)
    old_base, teacher, anchor = [
        Weights(Path(checkpoints[r]["path"])) for r in ("base", "if_teacher", "fixed_masked")
    ]
    check_sources(anchor, teacher, old_base)
    reserved = {
        "if": base_reserved_tokens(teacher, old_base),
        "anchor": base_reserved_tokens(anchor, old_base),
    }
    paths = [
        Path(__file__),
        prior.LOCK,
        REF.LOCK,
        instructions.DIRECT_CONFIG,
        Path(cfg["dataset"]["path"]),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path(instructions.__file__),
        Path(REF.__file__),
        *(REF.WORK / f"{r}_{d}.json" for r in BASELINES[:3] for d in ("math", "code")),
        *(Path(c["path"]) / "tokenizer.json" for c in checkpoints.values()),
        *(Path(c["path"]) / "source.json" for r, c in checkpoints.items() if r != "fixed_masked"),
    ]
    data = {
        "pins": {str(p): sha(p) for p in paths},
        "models": checkpoints,
        "reserved_aliases": reserved,
        "fit_pairs": prompts,
        "guards": guard,
        "layers": LAYERS,
        "seed": 2026121927,
        "format_heldout": [
            {"id": f"format-{i:02}", "prompt": x, "expected": y} for i, (x, y) in enumerate(EXACT)
        ],
        "ifeval_heldout": [pool[k] for k in keys],
        "math_code": {d: [r["id"] for r in rows[:8]] for d, rows in plan["dataset"].items()},
        "recipe": "Four static value matrices. At each layer, use strict-minus-relaxed prompt states at the common assistant prefix tail, projected off verified successful math/code history states. Restrict IF-minus-base weights to their span at unit dose. Preserve IF output factor and replace the input span with an independently rotated complement for the control. Match actual BF16 total dose within 0.5 percent. No backward calls.",
        "eval": "Use stock layered-RoPE greedy native generation. Reuse old exact math/code full-queue caches only for unchanged checkpoints. Freeze original queue slots and score 8 per domain. Instruction batch replicas share the unchanged direct chat prompt, 12 Google strict IFEval rows at 1024 plus 8 synthetic exact formats with real EOS at 384. Use original numeric MATH+EOS and original APPS executions. Primary equal macro across MATH, APPS and Google strict IFEval, and secondary standalone exact format. Paired maximal complete source teacher each bootstrap. This small screen is independent of fit and does not replace the prior two-domain gate.",
        "scope_gate": "This diagnostic ends after one physical candidate, the matched sham and teachers. No automatic larger selection.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, data)
    return plan, data


def verify_weights(spec):
    for name, digest in spec["shards"].items():
        verify(Path(spec["path"]) / name, digest)


def orth(x, min_fraction=1e-7):
    values, vec = torch.linalg.eigh(x.double() @ x.double().T)
    valid = values > values[-1] * min_fraction
    if not bool(valid.any()):
        raise ValueError("No numerically independent value states")
    return ((vec[:, valid].T @ x.double()) / values[valid].sqrt()[:, None]).float()


def remove(x, directions):
    return x - (x @ directions.T) @ directions


def prompt_pairs(data):
    cfg = read(instructions.DIRECT_CONFIG)
    items = [{"key": i, "prompt": t} for i, t in enumerate(v for pair in data["fit_pairs"] for v in pair)]
    return [ids for _, ids, _ in instructions.prompts(items, cfg["tokenizer"], cfg["generation"])[1]]


@torch.inference_mode()
def states(model, items):
    result = [[] for _ in LAYERS]
    with olmo_layer_rope(model):
        for sequence, positions in items:
            handles = []
            for result_layer, l in zip(result, LAYERS, strict=True):
                module = model.model.layers[l].self_attn.v_proj
                handles.append(
                    module.register_forward_pre_hook(
                        lambda _, a, out=result_layer, pos=positions: out.append(a[0][0, pos].float())
                    )
                )
            try:
                model.model(input_ids=torch.tensor([sequence], device=prior.GPU), use_cache=False)
            finally:
                for h in handles:
                    h.remove()
    return result


def matched_weight(anchor, direction, scale):
    return (anchor.float() + scale * direction).to(torch.bfloat16)


def energy(anchor, weight):
    return float((anchor.float() - weight.float()).square().sum(dtype=torch.float64))


def publish(model, plan, data, role, dose):
    root = WORK / role
    root.mkdir(exist_ok=False)
    for f in Path(data["models"]["fixed_masked"]["path"]).iterdir():
        if f.suffix in (".json", ".jinja", ".txt") and f.name not in ("fusion.json", "source.json"):
            shutil.copyfile(f, root / f.name)
    weights = {k: w.detach().cpu().contiguous() for k, w in model.state_dict().items()}
    if sum(w.numel() for w in weights.values()) != plan["parameters"]:
        raise ValueError("Candidate changed physical parameter count")
    f = root / "model.safetensors"
    save_file(weights, f, metadata={"format": "pt"})
    receipt = {
        "protocol_sha256": sha(LOCK),
        "model": {"path": str(root), "shards": {f.name: sha(f)}},
        "parameters": plan["parameters"],
        "dose": dose,
        "edited": [f"model.layers.{l}.self_attn.v_proj.weight" for l in LAYERS],
    }
    write_json(REPORT / f"{role}.json", receipt)
    print(role, receipt, flush=True)


@torch.inference_mode()
def build(plan, data):
    for role in ("fixed_masked", "base", "if_teacher"):
        verify_weights(data["models"][role])
    model = prior.load_model(Path(data["models"]["fixed_masked"]["path"]), prior.GPU)
    prompts = prompt_pairs(data)
    captures = states(model, [(s, list(range(len(s) - 4, len(s)))) for s in prompts])
    protect = []
    for cases in data["guards"].values():
        for c in cases:
            s = c["context"] + c["completion"]
            points = {int(t) for t in np.linspace(0, len(s) - 1, 24)} | {
                len(c["context"]) + z["at"] - 1 for z in c["labels"]
            }
            protect.append((s, sorted(points)))
    guard = states(model, protect)
    base, teacher = [Weights(Path(data["models"][r]["path"])) for r in ("base", "if_teacher")]
    positions = dict(model.named_parameters())
    moves, per_layer = [], []
    generator = torch.Generator().manual_seed(data["seed"])
    for l, prompt, pending in zip(LAYERS, captures, guard, strict=True):
        k = f"model.layers.{l}.self_attn.v_proj.weight"
        original = positions[k].detach().clone()
        x = torch.cat(pending)
        protect_b = orth(torch.nn.functional.normalize(x, dim=-1))
        contrast = torch.cat([prompt[i] - prompt[i + 1] for i in range(0, len(prompt), 2)])
        restricted = remove(contrast, protect_b)
        direct = orth(restricted)
        rand = torch.randn(direct.shape, generator=generator).to(prior.GPU)
        rotated = orth(remove(remove(rand, protect_b), direct))
        if len(rotated) != len(direct):
            raise ValueError("Dose-control input span changed rank")
        source = teacher.tensor(k, prior.GPU).float() - base.tensor(k, prior.GPU).float()
        donor_output = source @ direct.T
        weight = matched_weight(original, donor_output @ direct, 1.0)
        sham_direction = donor_output @ rotated
        moves.append((k, original, weight, sham_direction))
        per_layer.append(
            {
                "layer": l,
                "guard_rank": len(protect_b),
                "guard_positions": len(x),
                "format_rank": len(direct),
                "relative_format_contrast_preserved": float(restricted.norm() / contrast.norm()),
                "donor_unprojected_energy": float(source.square().sum(dtype=torch.float64)),
                "directed_bf16_energy": energy(original, weight),
                "mean_guard_bf16_response_rms": float(
                    ((weight.float() - original.float()) @ x.T).square().mean().sqrt()
                ),
                "directed_raw_projector_max_guard": float((direct @ x.T).abs().max()),
            }
        )
    goal = sum(x["directed_bf16_energy"] for x in per_layer)
    if goal <= 0:
        raise ValueError("All format-selective donor movement is below actual BF16 resolution")
    lo, hi, best = 0.0, 4.0, None
    for _ in range(16):
        scale = (lo + hi) / 2
        cand = [matched_weight(w, d, scale) for _, w, _, d in moves]
        value = sum(energy(z[1], w) for z, w in zip(moves, cand, strict=True))
        error = abs(value / goal - 1)
        if best is None or error < best[0]:
            best = (error, scale, value, cand)
        if value < goal:
            lo = scale
        else:
            hi = scale
    write_json(
        REPORT / "fit.json",
        {
            "protocol_sha256": sha(LOCK),
            "layers": per_layer,
            "construction_input_positions": sum(map(len, prompts)) + sum(len(s) for s, _ in protect),
            "matched_energy_relative_error": best[0],
            "rotated_scale": best[1],
            "zero_backward_calls": True,
        },
    )
    if best[0] > 0.005:
        raise ValueError("The fixed same-dose control did not match BF16 displacement")
    for role, tensors, dose in zip(ARMS, ([m[2] for m in moves], best[3]), (goal, best[2]), strict=True):
        for (k, *_), w in zip(moves, tensors, strict=True):
            positions[k].copy_(w)
        publish(model, plan, data, role, dose)


def instruction_queue(data):
    cfg = read(instructions.DIRECT_CONFIG)
    formats = [q | {"key": q["id"]} for q in data["format_heldout"]]
    _, combined = instructions.prompts(data["ifeval_heldout"] + formats, cfg["tokenizer"], cfg["generation"])
    return [(r, ids, 384 if "expected" in r else n) for r, ids, n in combined]


@torch.inference_mode()
def collect(plan, data, role, scorer):
    fitted = role in ARMS
    spec = read(REPORT / f"{role}.json")["model"] if fitted else data["models"][role]
    path = WORK / f"native_{role}.json"
    if path.exists():
        stored = read(path)
        verify(LOCK, stored["protocol_sha256"])
        if stored["model"] != spec:
            raise ValueError("Changed evaluation checkpoint for a saved native raw")
        return
    verify_weights(spec)
    model = prior.load_model(Path(spec["path"]), prior.GPU)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Mismatched native deployment count")
    token = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    common = Tokenizer.from_file(str(Path(data["models"]["fixed_masked"]["path"]) / "tokenizer.json"))
    cfg = read(instructions.DIRECT_CONFIG)
    stages = ("math", "code", "instruction") if fitted or role == "if_teacher" else ("instruction",)
    raw = {"protocol_sha256": sha(LOCK), "model": spec, "domains": {}}
    for domain in stages:
        if domain == "instruction":
            queue = instruction_queue(data)
            target = {r["key"] for r, _, _ in queue}
            batch, context = cfg["generation"]["batch_size"], cfg["generation"]["context"]
        else:
            queue = [(r, r["input_ids"], plan["max_new"][domain]) for r in plan["dataset"][domain]]
            target = set(data["math_code"][domain])
            batch = plan["batch"][domain]
            context = ((max(len(ids) + cap for _, ids, cap in queue) + 127) // 128) * 128
        key = "key" if domain == "instruction" else "id"
        common_ids = {i for _, ids, _ in queue for i in ids} | set(plan["stops"])
        if any(common.id_to_token(i) != token.id_to_token(i) for i in common_ids):
            raise ValueError(f"Non-shared active token in {role}/{domain}")
        if domain != "instruction" and any(
            token.encode(r["prompt"], add_special_tokens=False).ids != ids for r, ids, _ in queue
        ):
            raise ValueError("The original native queue prompt changed")
        rows, total = [], 0
        with decoder_layer_rope():
            decoder = Decoder(model, batch=batch, context=context)
            canary = REF.merge.native_probe(decoder, plan["smoke"], role)
            witness = REF.WitnessTokenizer(token)
            for row, text, n, end in decoder.generate(queue, plan["stops"], witness, lambda *_: False):
                total += n
                if row[key] not in target:
                    continue
                ids = list(witness.ids)
                if len(ids) != n or token.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError("Inconsistent native output IDs")
                record = {"id": row[key], "tokens": ids, "finish": end, "text": text}
                if domain == "instruction":
                    final, _ = instructions.final_response(
                        text, cfg["tokenizer"]["answer_marker"], True, cfg["tokenizer"]["prefill_suffix"]
                    )
                    if "expected" in row:
                        record |= {
                            "subset": "format",
                            "correct": final.strip() == row["expected"] and end == "eos",
                        }
                    else:
                        score = instructions.score(row, final, scorer, cfg["generation"]["seed"])
                        record |= {"subset": "ifeval", "correct": score["strict"], "loose": score["loose"]}
                else:
                    correct, detail = REF.correct(domain, row, text)
                    record |= {"correct": correct, "answer_or_verdict": detail}
                rows.append(record)
                if len(rows) == len(target):
                    break
        del decoder
        gc.collect()
        torch.cuda.empty_cache()
        if Counter(x["id"] for x in rows) != Counter(target):
            raise ValueError("Native evaluation did not cover the frozen paired cohort")
        raw["domains"][domain] = {
            "rows": rows,
            "context": context,
            "total_tokens_with_unscored": total,
            "canary": canary,
        }
        print("native", role, domain, len(rows), flush=True)
    write_json(path, raw)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def summarize(plan, data):
    rng = np.random.default_rng(data["seed"])
    values, boots, counts = {}, {}, {}
    roles = (*BASELINES, *ARMS)
    loaded = {r: read(WORK / f"native_{r}.json") for r in roles}
    for raw in loaded.values():
        verify(LOCK, raw["protocol_sha256"])
    for d, ids in list(data["math_code"].items()) + [
        ("ifeval", [r["key"] for r in data["ifeval_heldout"]]),
        ("format", [r["id"] for r in data["format_heldout"]]),
    ]:
        draws = rng.integers(len(ids), size=(10_000, len(ids)))
        values[d], boots[d], counts[d] = {}, {}, {}
        for role, p in loaded.items():
            if d in ("ifeval", "format"):
                rows = prior.case_map(p["domains"]["instruction"]["rows"])
            elif d not in p["domains"]:
                rows = REF.evidence(plan, role, d)
            else:
                rows = prior.case_map(p["domains"][d]["rows"])
            a = np.array([rows[i]["correct"] and (d != "math" or rows[i]["finish"] == "eos") for i in ids])
            counts[d][role] = int(a.sum())
            values[d][role] = float(100 * a.mean())
            boots[d][role] = 100 * a[draws].mean(axis=1)
    domains = ("math", "code", "ifeval")
    macro = {r: float(np.mean([values[d][r] for d in domains])) for r in roles}
    samples = {r: np.mean([boots[d][r] for d in domains], axis=0) for r in roles}
    teachers = ("code31", "math31", "if_teacher")
    macro["best_teacher"] = max(macro[r] for r in teachers)
    samples["best_teacher"] = np.maximum.reduce([samples[r] for r in teachers])
    paired = {
        r: {
            "pp": macro[ARMS[0]] - macro[r],
            "ci95_pp": np.quantile(samples[ARMS[0]] - samples[r], (0.025, 0.975)).tolist(),
        }
        for r in ("fixed_masked", "best_teacher", ARMS[1])
    }
    out = {
        "protocol_sha256": sha(LOCK),
        "counts": counts,
        "equal_macro_pp": macro,
        "paired": paired,
        "native_raw_sha256": {r: sha(WORK / f"native_{r}.json") for r in roles},
    }
    write_json(REPORT / "results.json", out)
    print(out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "build", "run", "all"))
    args = parser.parse_args()
    plan, data = freeze()
    print("IF value experiment frozen", sha(LOCK), flush=True)
    if args.stage == "freeze":
        return
    with prior.LEASE.open("r+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(prior.GPU)
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("highest")
        if args.stage in ("build", "all"):
            build(plan, data)
        if args.stage in ("run", "all"):
            cfg = read(instructions.DIRECT_CONFIG)
            scorer = instructions.prepare_scorer(cfg["scorer"], cfg["dataset"])
            for role in (ARMS[0], ARMS[1], "if_teacher", "fixed_masked", "code31", "math31"):
                collect(plan, data, role, scorer)
            summarize(plan, data)


if __name__ == "__main__":
    main()
