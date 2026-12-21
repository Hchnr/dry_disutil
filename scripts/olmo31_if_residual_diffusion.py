"""Fit teacher residual functions on the full IF anchor's observed success complement."""

import argparse
import fcntl
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import ifeval_run as instructions
from scripts import olmo31_if_anchor_fusion as scorer
from scripts import olmo31_if_entry_suppression as entry
from scripts import olmo31_if_value_transport as geometry
from scripts.ifeval_run import sha, verify, write_json

REF, prior, read = scorer.REF, scorer.prior, scorer.read
REPORT = REF.REPORT / "if_residual_diffusion"
WORK = prior.ROOT / "olmo31_if_residual_diffusion"
LOCK = REPORT / "protocol.json"
LAYERS = (15, 23, 30)
SEED = 202612202231
MATH_LOCK = prior.BASE / "rational_branch_scout/protocol.json"
MATH_RAW = prior.ROOT / "olmo31_rational_branch_scout/fixed_masked.json"
CODE_RAW = prior.extension.WORK / "fusion.json"
LANGUAGE = (
    (
        "fr",
        "Écris en français un petit paragraphe expliquant comment préparer une collection de pochoirs pour une bibliothèque de quartier.",
    ),
    (
        "es",
        "Contesta en español y describe cómo prepararías una pequeña exposición de botones encontrados en un taller antiguo.",
    ),
    (
        "pt",
        "Em português, explique como um guia pode organizar cartões de pássaros para uma caminhada no fim da tarde.",
    ),
    (
        "de",
        "Antworte auf Deutsch. Erkläre in einem Absatz, wie man Postkarten aus Stoff in einer Gemeinschaftswerkstatt aufbewahren könnte.",
    ),
)


def order(kind, key):
    return hashlib.sha256(f"if-residual-state/{SEED}/{kind}/{key}".encode()).digest()


def archived_train():
    verify(MATH_LOCK, read(MATH_RAW)["protocol_sha256"])
    verify(prior.extension.LOCK, read(CODE_RAW)["protocol_sha256"])
    mat = prior.case_map(read(MATH_LOCK)["cases"])
    programs = prior.case_map(read(prior.extension.DATA)["fit"])
    mathematical = [r for r in read(MATH_RAW)["rows"] if r["strict"] and len(r["tokens"]) >= 128]
    code = [r for r in read(CODE_RAW)["rows"] if r["verdict"] == "pass" and len(r["tokens"]) >= 36]
    selected = {
        "math": sorted(mathematical, key=lambda q: order("math", q["id"]))[:8],
        "code": sorted(code, key=lambda q: order("code", q["id"]))[:8],
    }
    for d, rows in selected.items():
        if len(rows) != 8:
            raise ValueError("Insufficient archived donor natural successes")
        source = mat if d == "math" else programs
        selected[d] = [
            {
                "id": r["id"],
                "reference": source[r["id"]],
                "teacher_tokens": r["tokens"],
                "teacher_finish": r["finish"],
            }
            for r in rows
        ]
    return selected


def freeze():
    parent, ph = scorer.freeze()
    if LOCK.exists():
        rules = read(LOCK)
        for f, h in rules["pins"].items():
            verify(Path(f), h)
        return parent, rules
    train = archived_train()
    models = {r: ph["models"][r] for r in ("if_teacher", "fixed_masked", "base")}
    math_arch, code_arch = read(MATH_RAW), read(CODE_RAW)
    if (
        math_arch["model"]["shards"] != models["fixed_masked"]["shards"]
        or code_arch["shards"] != models["fixed_masked"]["shards"]
    ):
        raise ValueError("The archived natural branches come from a different donor")
    tok = Tokenizer.from_file(str(Path(models["if_teacher"]["path"]) / "tokenizer.json"))
    older = dict(parent)
    older["dataset"] = {d: parent["dataset"][d] + ph[d] for d in ("math", "code")}
    print("freeze fresh Math/APPS outside all preceding screens", flush=True)
    maths, ms = scorer.fresh_math(tok, older)
    codes, cs = scorer.fresh_code(tok, older)
    direct = read(instructions.DIRECT_CONFIG)
    _, split = instructions.dataset_split(direct["dataset"])
    _, earlier = entry.freeze()
    _, first = geometry.freeze()
    known = {q["key"] for q in ph["ifeval"] + earlier["ifeval"] + first["ifeval_heldout"]}
    ids = sorted(set(split["holdout"]) - known, key=lambda k: order("ifeval", k))[:12]
    all_cases = {
        r["key"]: r for r in map(json.loads, Path(direct["dataset"]["path"]).read_text().splitlines())
    }
    lang = [
        {
            "key": 97200 + i,
            "prompt": p,
            "instruction_id_list": ["language:response_language"],
            "kwargs": [{"language": code}],
        }
        for i, (code, p) in enumerate(LANGUAGE)
    ]
    verified = {geometry.terms(q["reference"]["question"]) for rows in train.values() for q in rows}
    if any(geometry.terms(q["question"]) in verified for q in maths + codes):
        raise ValueError("Author construction and external tasks overlap")
    files = (
        ms
        | cs
        | {
            Path(__file__),
            Path(scorer.__file__),
            scorer.LOCK,
            MATH_LOCK,
            MATH_RAW,
            prior.extension.LOCK,
            prior.extension.DATA,
            CODE_RAW,
            entry.LOCK,
            geometry.LOCK,
            REF.LOCK,
            instructions.DIRECT_CONFIG,
            Path(direct["dataset"]["path"]),
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
        }
    )
    rules = {
        "pins": {str(p): sha(p) for p in sorted(files)},
        "models": models,
        "guard": ph["guard"],
        "fit": train,
        "math": maths,
        "code": codes,
        "ifeval": [all_cases[i] for i in ids],
        "language": lang,
        "generation": {
            "batch": 8,
            "caps": {"math": 2048, "code": 768, "ifeval": 1024, "language": 384},
            "stops": parent["stops"],
        },
        "fit_caps": {"math": 1536, "code": 384},
        "fit_selection": {
            "max_per_domain": 4,
            "earliest_fork_max": 95,
            "offsets": [0, 2, 8, 24, 64],
            "minimum_pairs": 2,
        },
        "mechanism": {
            "layers": LAYERS,
            "directional_target": 0.5,
            "weight_norm_cap": 0.0075,
            "pseudoinverse_fraction": 1e-7,
            "seed": SEED,
            "control_dose_tolerance": 0.005,
        },
        "scope": "Observed donor-correct/anchor-failed authored natural examples only; a branch-specific layered function fit after rereading exact common histories. Every target keeps current IF raw FFN response norm while moving halfway toward teacher residual direction. Protect full successful IF authored histories. Randomize the input span in the same protection complement and match realized per-layer BF16 dose. Four original-size native score arms on fresh math, APPS and IFEval, plus four languages. The existing original dual gate is untouched.",
        "admission": "No IFEval or language score loss versus full IF. MATH+APPS gain at least two and both IF and randomized control paired 95% lower bounds exceed zero. Report and stop on the locked small tests if not admitted.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, rules)
    return parent, rules


@torch.inference_mode()
def discover(model, rules, token):
    selected, proof = [], {}
    for d, items in rules["fit"].items():
        cap = rules["fit_caps"][d]
        q = [
            (row["reference"], token.encode(row["reference"]["prompt"], add_special_tokens=False).ids, cap)
            for row in items
        ]
        catalog = prior.case_map(items)
        native = REF.WitnessTokenizer(token)
        evidence = []
        with decoder_layer_rope():
            max_ctx = ((max(len(p) + c for _, p, c in q) + 127) // 128) * 128
            decoder = Decoder(model, batch=8, context=max_ctx)
            for item, text, n, end in decoder.generate(
                q, rules["generation"]["stops"], native, lambda *_: False
            ):
                current = list(native.ids)
                if len(current) != n or token.decode(current, skip_special_tokens=False) != text:
                    raise ValueError("Original true IF author trajectory changed")
                okay, details = REF.correct(d, item, text)
                teacher = catalog[item["id"]]["teacher_tokens"]
                split = next(
                    (k for k, (x, y) in enumerate(zip(teacher, current)) if x != y),
                    min(len(teacher), len(current)),
                )
                qualifies = (
                    not (okay and (d != "math" or end == "eos"))
                    and split <= rules["fit_selection"]["earliest_fork_max"]
                    and split < len(teacher)
                )
                evidence.append(
                    {
                        "id": item["id"],
                        "tokens": current,
                        "finish": end,
                        "correct": okay,
                        "details": details,
                        "teacher_fork": split,
                        "eligible": qualifies,
                    }
                )
        del decoder
        gc.collect()
        torch.cuda.empty_cache()
        proof[d] = evidence
        if Counter(r["id"] for r in evidence) != Counter(catalog.keys()):
            raise ValueError("The native fitting cohort did not finish")
        for row in sorted(evidence, key=lambda x: order(f"fit/{d}", x["id"])):
            if (
                not row["eligible"]
                or sum(s["domain"] == d for s in selected) >= rules["fit_selection"]["max_per_domain"]
            ):
                continue
            case = catalog[row["id"]]
            p = token.encode(case["reference"]["prompt"], add_special_tokens=False).ids
            source = case["teacher_tokens"]
            points = sorted(
                {min(len(source), row["teacher_fork"] + x) for x in rules["fit_selection"]["offsets"]}
            )
            seq = p + source[: points[-1]]
            selected.append(
                {
                    "id": row["id"],
                    "domain": d,
                    "tokens": seq,
                    "positions": [len(p) + j - 1 for j in points],
                    "source_first_actual_divergence": row["teacher_fork"],
                    "source_output_tokens": len(source),
                }
            )
    write_json(
        REPORT / "branch_selection.json",
        {"protocol_sha256": sha(LOCK), "native_if_discovery": proof, "selected": selected},
    )
    print("causal author histories", Counter(s["domain"] for s in selected), flush=True)
    return selected


@torch.inference_mode()
def capture(model, layers, items, outputs):
    values = {i: [] for i in layers}
    with olmo_layer_rope(model):
        for seq, at in items:
            handles = []
            for i, rows in values.items():
                proj = model.model.layers[i].mlp.down_proj
                if outputs:
                    handles.append(
                        proj.register_forward_hook(
                            lambda _, _a, o, pos=at, acc=rows: acc.append(o[0, pos].float())
                        )
                    )
                else:
                    handles.append(
                        proj.register_forward_pre_hook(
                            lambda _, a, pos=at, acc=rows: acc.append(a[0][0, pos].float())
                        )
                    )
            try:
                model.model(input_ids=torch.tensor([seq], device=prior.GPU), use_cache=False)
            finally:
                for h in handles:
                    h.remove()
    return {i: torch.cat(v) for i, v in values.items()}


def protected_solve(x, wanted, guard, cut):
    reduced = geometry.remove(x, guard)
    gram = reduced.double() @ reduced.double().T
    val, vec = torch.linalg.eigh(gram)
    keep = val > cut * val[-1]
    if not bool(keep.any()):
        raise ValueError("All teacher-branch input directions were removed by IF's guard")
    inverse = (vec[:, keep] / val[keep]) @ vec[:, keep].T
    coef = (inverse @ wanted.double()).float()
    step = coef.T @ reduced
    frame = (vec[:, keep].T @ reduced.double() / val[keep].sqrt()[:, None]).float()
    return step, frame, reduced


@torch.inference_mode()
def build(plan, rules):
    specs = rules["models"]
    for role in ("if_teacher", "fixed_masked"):
        geometry.verify_weights(specs[role])
    tok = Tokenizer.from_file(str(Path(specs["if_teacher"]["path"]) / "tokenizer.json"))
    model = prior.load_model(Path(specs["if_teacher"]["path"]), prior.GPU)
    selected = discover(model, rules, tok)
    if len(selected) < rules["fit_selection"]["minimum_pairs"]:
        return False
    wanted_inputs = [(q["tokens"], q["positions"]) for q in selected]
    teacher = prior.load_model(Path(specs["fixed_masked"]["path"]), prior.GPU)
    donor = capture(teacher, LAYERS, wanted_inputs, outputs=True)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    guard_input = []
    for q in rules["guard"]:
        ids = q["prompt_ids"] + q["completion"]
        guard_input.append((ids, list(range(len(ids)))))
    w = {}
    control = {}
    fit = []
    generator = torch.Generator(device=prior.GPU).manual_seed(SEED)
    factor = rules["mechanism"]["directional_target"]
    for layer in LAYERS:
        name = f"model.layers.{layer}.mlp.down_proj.weight"
        param = model.model.layers[layer].mlp.down_proj.weight
        original = param.clone()
        spans = capture(model, [layer], guard_input, outputs=False)[layer]
        guard = geometry.orth(torch.nn.functional.normalize(spans, dim=-1))
        x = capture(model, [layer], wanted_inputs, outputs=False)[layer]
        now = capture(model, [layer], wanted_inputs, outputs=True)[layer]
        target = torch.nn.functional.normalize(
            (1 - factor) * torch.nn.functional.normalize(now, dim=1)
            + factor * torch.nn.functional.normalize(donor[layer], dim=1),
            dim=1,
        ) * now.norm(dim=1, keepdim=True)
        delta, frame, reduced = protected_solve(
            x, target - now, guard, rules["mechanism"]["pseudoinverse_fraction"]
        )
        cap = rules["mechanism"]["weight_norm_cap"] * original.float().norm()
        scale = float((cap / delta.norm()).clamp(max=1))
        delta *= scale
        proposed = (original.float() + delta).to(torch.bfloat16)
        physical = geometry.energy(original, proposed)
        if physical <= 0:
            raise ValueError("The fixed local response target produced no BF16 weight change")
        seeded = torch.randn(frame.shape, generator=generator, device=prior.GPU)
        random = geometry.orth(geometry.remove(geometry.remove(seeded, guard), frame))
        if len(random) != len(frame):
            raise ValueError("Control changed reserved frame rank")
        scrambled = (delta @ frame.T) @ random
        matched, control[name], notes = scorer.matched(original, scrambled, physical)
        w[name] = proposed
        param.copy_(proposed)
        downstream = capture(model, [layer], wanted_inputs, outputs=True)[layer]
        norm = lambda v: float(v.square().mean().sqrt())
        fit.append(
            {
                "layer": layer,
                "protection_rank": len(guard),
                "fit_rank": len(frame),
                "fit_positions": len(x),
                "directed_dose": physical,
                "control_dose": matched,
                "matching": notes,
                "relative_weight_cap_scale": scale,
                "retained_input_fraction": float(reduced.norm() / x.norm()),
                "target_response_rms": norm(target - now),
                "actual_moved_rms": norm(downstream - now),
                "target_rmse_original": norm(target - now),
                "target_rmse_written": norm(target - downstream),
                "local_guard_directed_rms": norm((proposed.float() - original.float()) @ spans.T),
                "local_guard_control_rms": norm((control[name].float() - original.float()) @ spans.T),
            }
        )
        print("closed layer", layer, fit[-1], flush=True)
    write_json(
        REPORT / "fit.json",
        {
            "protocol_sha256": sha(LOCK),
            "layers": fit,
            "source_native_prefix_tokens": sum(len(q["tokens"]) for q in selected),
            "whole_if_guard_tokens_per_replay": sum(len(s) for s, _ in guard_input),
            "backward_calls": 0,
        },
    )
    named = dict(model.named_parameters())
    for role, replacement, field in (
        ("if_protected", w, "directed_dose"),
        ("random_protected", control, "control_dose"),
    ):
        for k, t in replacement.items():
            named[k].copy_(t)
        scorer.publish(model, plan, rules, role, sum(x[field] for x in fit))
    return True


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "all", "eval"))
    args = cli.parse_args()
    plan, rules = freeze()
    print("IF diffusion lock", sha(LOCK), flush=True)
    if args.stage != "freeze":
        with prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(prior.GPU)
            torch.set_num_threads(4)
            torch.set_float32_matmul_precision("highest")
            scorer.REPORT, scorer.WORK, scorer.LOCK, scorer.LAYERS = REPORT, WORK, LOCK, LAYERS
            scorer.SEED = SEED
            if args.stage == "all" and not build(plan, rules):
                print(
                    "Insufficient truly donor-correct and anchor-failed author branches; no checkpoint constructed",
                    flush=True,
                )
            else:
                direct = read(instructions.DIRECT_CONFIG)
                scoring = instructions.prepare_scorer(direct["scorer"], direct["dataset"])
                for role in ("if_protected", "random_protected", "if_teacher", "fixed_masked"):
                    scorer.collect(plan, rules, role, scoring)
                scorer.summarize(rules)
