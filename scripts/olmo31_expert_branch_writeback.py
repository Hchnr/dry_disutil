"""Equal-size OLMo writeback from shared native branches with verified outcomes."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_transfer_budget as external
from scripts import olmo31_if_neutral_clock_distill as support

io, REF = support.official, support.REF
SEED = 202612205213
BATCH = 8
CAPS = {"math": 1536, "code": 512, "ifeval": 768, "format": 512}
ROOT = support.prior.ROOT
REPORT = REF.REPORT / "expert_branch_writeback"
WORK = ROOT / "olmo31_expert_branch_writeback"
LOCK = REPORT / "protocol.json"
EXPERTS = {
    "math": ("math31", "code31", "if_teacher"),
    "code": ("code31", "math31", "if_teacher"),
    "format": ("if_teacher", "code31", "math31"),
}
MODULES = (
    "model.layers.12.self_attn.v_proj",
    "model.layers.12.mlp.up_proj",
    "model.layers.22.self_attn.v_proj",
    "model.layers.22.mlp.up_proj",
)
AUTHOR_FORMATS = (
    (
        "tally",
        "The device code is krupel-32 and its voltage is 17. Output a single valid JSON object with keys device and volts, using a string and an integer respectively. No code fences or prose.",
        {"device": "krupel-32", "volts": 17},
    ),
    (
        "sample",
        "The batch name is threnik and it contains 6 vials. Respond only in JSON with keys sample and quantity. Give quantity as a number, not a word.",
        {"sample": "threnik", "quantity": 6},
    ),
    (
        "inventory",
        "A workshop has three archived sockets, named lilac, gold and pearl in that order. Return only a JSON array listing the three names in the same order.",
        ["lilac", "gold", "pearl"],
    ),
    (
        "binding",
        "The item is sarnic, its room is tulip and the lamps are on. Return only a JSON object with keys item, room, and lights. The value of lights must be a JSON Boolean.",
        {"item": "sarnic", "room": "tulip", "lights": True},
    ),
    (
        "score",
        "Team nelpur scored seven points. Return an exact JSON list of length two, with the lowercase team name as a string then the integer score. No other text.",
        ["nelpur", 7],
    ),
    (
        "marker",
        "For this stand, the identifier is varnel and its parent is fletch. Return only a JSON object with keys child and parent, colon punctuation and no prose.",
        {"child": "varnel", "parent": "fletch"},
    ),
    (
        "coordinates",
        "The address of beacon besmer is row 5, column 21. Return an unwrapped JSON object with keys beacon, row, column. Row and column must be integers.",
        {"beacon": "besmer", "row": 5, "column": 21},
    ),
    (
        "drinks",
        "I ordered mint tea then cherry soda, in that order. Return just a JSON array containing both names in lowercase.",
        ["mint tea", "cherry soda"],
    ),
)


def freeze():
    if LOCK.exists():
        plan = support.read(LOCK)
        for p, digest in plan["pins"].items():
            io.verify(p, digest)
        return plan
    orig, search = support.long.freeze()
    ex = external.freeze()
    anchor = ex["models"]["fixed_masked"]
    models = {r: ex["models"][r] for r in ("fixed_masked", "code31", "math31")}
    models["if_teacher"] = search["models"]["if_teacher"]
    tok_path = Path(anchor["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    base = external.REPORT.parents[2]
    scout = base / "rational_branch_scout/protocol.json"
    cohort = (
        base.parent / "boundary_rounding/protected_qk/output_swap/branch_supervision_expansion/cohorts.json"
    )
    fork_source = base / "branch_transport_extension/math_teacher_rescue/support.json"
    legacy_transfer = external.REPORT / "attention_terminal_transport/protocol.json"
    known = support.read(legacy_transfer)["training"]
    pinned_math = {x["id"] for x in known if x["domain"] == "math" and x["kind"] == "transfer"}
    cases = support.read(scout)["cases"]
    train_math = [q for q in cases if q["id"] in pinned_math]
    seed_pool = [q for q in cases if q["id"] not in pinned_math]
    salt = lambda x: hashlib.sha256(f"{SEED}/{x}".encode()).digest()
    train_math += sorted(seed_pool, key=lambda q: salt(q["id"]))[: (8 - len(train_math))]
    sparse = support.read(fork_source)["rows"]
    supported_code = {q["id"] for q in sparse if q["strict_supported"]}
    available = support.read(cohort)["fit"]
    train_code = [q for q in available if q["id"] in supported_code]
    train_code += sorted(
        [q for q in available if q["id"] not in supported_code], key=lambda q: salt(q["id"])
    )[: (8 - len(train_code))]
    if len(train_math) != 8 or len(train_code) != 8:
        raise ValueError("Unexpected size of approved isolated author construction pools")
    format_rows = [{"id": k, "key": k, "prompt": q, "expected": a} for k, q, a in AUTHOR_FORMATS]
    direct = support.read(io.DIRECT_CONFIG)
    _, split = io.dataset_split(direct["dataset"])
    locks = [
        support.long.selection.LOCK,
        support.long.residual.LOCK,
        support.long.clock.LOCK,
        support.long.clock.entry.LOCK,
        support.long.clock.geometry.LOCK,
    ]
    # Fresh public holdouts also exclude every recent IF entry-study panel.
    locks += [p for here in REF.REPORT.glob("if_*") if (p := here / "protocol.json").is_file()]
    math_archive = list(ex["dataset"]["math"]) + list(orig["dataset"]["math"]) + search["cases"]
    code_archive = list(ex["dataset"]["code"]) + list(orig["dataset"]["code"])
    blocked_ifeval = set()
    for path in set(locks):
        p = support.read(path)
        hold = p.get("holdout", {})
        hold = hold if isinstance(hold, dict) else {}
        math_archive += [
            r for r in p.get("math", []) if isinstance(r, dict) and "/" in r.get("id", "") and "question" in r
        ]
        math_archive += [
            r
            for r in hold.get("math", [])
            if isinstance(r, dict) and "/" in r.get("id", "") and "question" in r
        ]
        code_archive += [
            r for r in p.get("code", []) if isinstance(r, dict) and r.get("source") and "question" in r
        ]
        for group in (p.get("ifeval", []), p.get("ifeval_heldout", []), hold.get("ifeval", [])):
            blocked_ifeval.update(q["key"] for q in group if isinstance(q, dict) and "key" in q)
    maths, math_pins = support.long.selection.fresh_math(
        tok, orig | {"dataset": orig["dataset"] | {"math": math_archive}}
    )
    extra_math, extra_pins = support.long.selection.fresh_math(
        tok, orig | {"dataset": orig["dataset"] | {"math": math_archive + maths}}
    )
    code, code_pins = support.long.selection.fresh_code(
        tok, orig | {"dataset": orig["dataset"] | {"code": code_archive + train_code}}
    )
    case_data = Path(direct["dataset"]["path"])
    ifpool = {q["key"]: q for q in map(json.loads, case_data.read_text().splitlines())}
    chosen = sorted(set(split["holdout"]) - blocked_ifeval, key=lambda k: salt(f"public-if/{k}"))[:12]
    eval_if = [dict(ifpool[k], id=str(k)) for k in chosen]
    for q in format_rows + eval_if:
        shared_prompt = "Follow the instruction and give your response.\n\n" + q["prompt"] + "\n"
        q["model_prompt"] = shared_prompt
        q["input_ids"] = tok.encode(shared_prompt, add_special_tokens=False).ids
    train = {"math": train_math, "code": train_code, "format": format_rows}
    holdout = {"math": maths + extra_math, "code": code, "ifeval": eval_if}
    for q in train_math + train_code:
        q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
    all_ids = {i for queue in train.values() for q in queue for i in q["input_ids"]} | {
        i for queue in holdout.values() for q in queue for i in q["input_ids"]
    }
    for spec in models.values():
        other = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
        if any(tok.id_to_token(i) != other.id_to_token(i) for i in all_ids | set(ex["stops"])):
            raise ValueError("Tokenizer coordinate mismatch across paired teachers")
        for q in train_math + train_code + holdout["math"] + holdout["code"] + format_rows + eval_if:
            if other.encode(q.get("model_prompt", q["prompt"]), add_special_tokens=False).ids != q["input_ids"]:
                raise ValueError("Native prompt IDs changed across paired teachers")
    pinned = (
        set(locks)
        | math_pins
        | extra_pins
        | code_pins
        | {
            scout,
            cohort,
            fork_source,
            legacy_transfer,
            external.LOCK,
            support.long.LOCK,
            io.DIRECT_CONFIG,
            case_data,
            Path(__file__),
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
            Path(trial_file()),
        }
        | {Path(m["path"]) / "tokenizer.json" for m in models.values()}
    )
    plan = {
        "pins": {str(p): io.sha(p) for p in sorted(pinned)},
        "models": models,
        "anchor": anchor,
        "parameters": ex["parameters"],
        "stops": ex["stops"],
        "train": train,
        "holdout": holdout,
        "caps": CAPS,
        "batch": BATCH,
        "seed": SEED,
        "experts": EXPERTS,
        "native_format_template": "A common bare instruction wrapper without reserved aliases. The official IFEval strict scorer evaluates output, with a paired common prompt for all four models.",
        "outcome": "math exact explicit rational and true EOS, isolated author program assertions, author JSON type/exact value and EOS, or public official strict IFEval",
        "fit": {
            "source": "Actual native successful specialist with identical token input, failed anchor, actual shared token prefix. Attempt first native divergent donor action; optional up to 4 only if first failed. Forced donor suffix excludes mathematical gold/terminal markers and must not independently solve code or format. Require released exact/execute success. At least 2 causal teachers including math/code and either another specialist math/code or IF.",
            "support": "Only observed recovered anchor and source matching natural common outputs, up to 12 aligned states from divergence. Weight 1 on initial expert-vs-actual-anchor margin with hinge 1.25. Weight .35 on CE of the shared supported suffix. KL weight 3 on original successful anchor math/code/format native states. No external queue read during fit.",
            "layers": MODULES,
            "rank": 8,
            "updates": 24,
            "lr": 0.002,
            "max_relative_matrix_motion": 0.006,
            "data_unique_cap": 2048,
            "control": "Fixed sign/coordinate permutation within all matrices with actual BF16 per-tensor energy matched within 0.5%",
        },
        "external_gate": "Paired macro of strict mathematics plus executed code must beat original fixed anchor, same-energy placebo, and strongest full teacher inside each paired bootstrap draw. 95% lower all >0. Strict IFEval must not lose a previously passed anchor item for three-teacher candidate; disclose IF absolute gap.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


def trial_file():
    return support.__file__


def score(domain, q, text, finish, scorer):
    if domain == "format":
        final, _ = io.final_response(text, "</think>", True, "<think>")
        try:
            value = json.loads(final.strip())
            structural = value == q["expected"] and json.dumps(value, sort_keys=True) == json.dumps(
                q["expected"], sort_keys=True
            )
        except (ValueError, TypeError):
            structural = False
        return structural and finish == "eos"
    if domain == "ifeval":
        final, _ = io.final_response(text, "</think>", True, "<think>")
        return bool(io.score(q, final, scorer, SEED)["strict"])
    ok, _ = external.correct(domain, q, text)
    return bool(ok and (domain != "math" or finish == "eos"))


def native(model, tok, plan, queue, domain, scorer, forced=None):
    cap = CAPS[domain]
    context = ((max(len(r["input_ids"]) for r in queue) + cap + 127) // 128) * 128
    result = {}
    with decoder_layer_rope():
        d = Decoder(model, batch=BATCH, context=context)
        for j in range(0, len(queue), BATCH):
            rows = queue[j : j + BATCH]
            batch = [(q, q["input_ids"], cap) for q in rows]
            witness = external.WitnessTokenizer(tok)
            supply = [(forced or {}).get(q["id"], []) for q in rows]
            points = [len(q["input_ids"]) for q in rows]
            actual_prefill, actual_step = d.prefill, d.step

            def prefill(inputs, slots, force=supply, call=actual_prefill):
                out = call(inputs, slots)
                for i, ids in enumerate(force):
                    if ids:
                        out[i, ids[0]] = torch.inf
                return out

            def step(tok_ids, positions, force=supply, lengths=points, call=actual_step):
                out = call(tok_ids, positions)
                for i, ids in enumerate(force):
                    k = positions[i] - lengths[i] + 1
                    if 0 < k < len(ids):
                        out[i] = ids[k]
                return out

            if forced:
                d.prefill, d.step = prefill, step
            try:
                for q, text, n, finish in d.generate(batch, plan["stops"], witness, lambda *_: False):
                    ids = list(witness.ids)
                    prefix = (forced or {}).get(q["id"], [])
                    if (
                        len(ids) != n
                        or ids[: len(prefix)] != prefix
                        or tok.decode(ids, skip_special_tokens=False) != text
                    ):
                        raise ValueError("Native supplied and free receipt mismatch")
                    result[q["id"]] = {
                        "id": q["id"],
                        "tokens": ids,
                        "text": text,
                        "finish": finish,
                        "forced_count": len(prefix),
                        "pass": score(domain, q, text, finish, scorer),
                    }
            finally:
                if forced:
                    del d.prefill, d.step
    return result


def load_model(spec, device):
    support.long.selection.old.verify_weights(spec)
    m = external.load_model(Path(spec["path"]), device)
    tok = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    if sum(p.numel() for p in m.parameters()) != 7_298_011_136:
        raise ValueError("Actual checkpoint changed parameter count")
    return m, tok


def baseline(plan, roles, device):
    direct = support.read(io.DIRECT_CONFIG)
    scorer = io.prepare_scorer(direct["scorer"], direct["dataset"])
    with torch.inference_mode():
        for role in roles:
            model, tok = load_model(plan["models"][role], device)
            for phase in ("train", "holdout"):
                file = WORK / f"{phase}_{role}.json"
                results = {}
                for domain, queue in plan[phase].items():
                    out = native(model, tok, plan, queue, domain, scorer)
                    results[domain] = out
                    print(
                        phase, role, domain, sum(r["pass"] for r in out.values()), "/", len(out), flush=True
                    )
                io.write_json(
                    file,
                    {"protocol_sha256": io.sha(LOCK), "model_spec": plan["models"][role], "rows": results},
                )
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "baseline"))
    cli.add_argument("--device", default="cuda:4")
    cli.add_argument("--roles", nargs="+", default=["fixed_masked", "if_teacher"])
    args = cli.parse_args()
    plan = freeze()
    print("frozen", io.sha(LOCK), flush=True)
    if args.action == "baseline":
        baseline(plan, args.roles, args.device)
