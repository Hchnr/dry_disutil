"""Fit a single existing EOS readout row with guarded, naturally paired math states."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import prompt, score
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_anchored_residual_map as physical
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as engine
from scripts import math_delta_path_protocol as directional
from scripts import math_full_sequence_dpo as previous
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import events

STEM = "math_directional_terminal"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
FIT = REPORTS / f"{STEM}_fit.json"
SCORES = REPORTS / f"{STEM}_scores.json"
ROOT = Path(f"results/ifeval_fusion/{STEM}")
ART = Path(f"/tmp/dry_disutil_20261218/{STEM}")
KEY = "lm_head.weight"
BASE = "directional"
PARAMETERS = 7_298_011_136


def model_file(cfg, name):
    if name == BASE:
        return directional.ARTIFACTS / name / "fusion.json"
    if name == "olmo-code":
        return Path("data/models/olmo-code/source.json")
    return ART / name / "fusion.json"


def lock_protocol(cfg):
    gen = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tk = Tokenizer.from_file(gen["tokenizer"])
    anchor = model_file(cfg, BASE).parent
    tok_anchor = Tokenizer.from_file(str(anchor / "tokenizer.json"))
    for n, digest in cfg["source_sha256"].items():
        verify(model_file(cfg, n), digest)
    if tk.id_to_token(cfg["eos"]) != "<|endoftext|>" or cfg["eos"] not in gen["stops"]:
        raise ValueError("a fixed existing stop row is required")
    fixed = {
        "engine_sha256": {
            str(p): sha(p)
            for p in (
                PLAN,
                Path(__file__),
                Path(engine.__file__),
                Path("src/drydistill/generation.py"),
                Path("src/drydistill/olmo_decode.py"),
                Path("src/drydistill/olmo_rope.py"),
            )
        },
        "source_sha256": cfg["source_sha256"],
        "settings": gen,
        "qualification": "for both new splits improve noncap math against directional; preserve original numeric and signed-code execution against directional and Code",
        "target_rule": "same native known-correct numeric conclusion vs earlier verified equation; a single EOS row",
    }
    if LOCK.exists():
        value = read_json(LOCK)
        if any(value[k] != v for k, v in fixed.items()):
            raise ValueError("terminal geometry is already frozen")
        return value

    def encode(text):
        ids = tk.encode(text, add_special_tokens=False).ids
        if ids != tok_anchor.encode(text, add_special_tokens=False).ids:
            raise ValueError("the fixed tokenizer encodes a probe differently")
        return ids

    def math_rows(name):
        return [{"id": i, "question": q, "answer": a, "task": "gsm_diag"} for i, q, a in cfg[name]]

    def programs(name):
        cases = []
        for r in cfg[name]:
            head = f'def {r["signature"]}:\n    """{r["description"]}"""\n'
            cases.append({"id": r["id"], "question": head, "tests": r["tests"], "task": "humaneval"})
        return cases

    def pack(rows):
        return [{"row": r, "input": encode(prompt(r, gen)[0]), "limit": prompt(r, gen)[1]} for r in rows]

    pool = pack(math_rows("pool_math"))
    cases = {s: pack(math_rows(f"{s}_math") + programs(f"{s}_code")) for s in ("development", "independent")}
    guards = []
    for r, spec in zip(programs("guards"), cfg["guards"], strict=True):
        if not score(r, spec["body"])["correct"]:
            raise ValueError("a frozen program guard did not execute")
        header = encode(r["question"])
        whole = encode(r["question"] + spec["body"])
        start = next((i for i, (a, b) in enumerate(zip(header, whole)) if a != b), len(header))
        guards.append(
            {
                "row": r,
                "input": whole,
                "positions": sorted({start - 1, *range(start, len(whole), 3), len(whole) - 1}),
            }
        )
    by_name = {"discovery": pool, "code_guards": guards, **cases}
    last = read_json(previous.LOCK)
    old_rows = [x["positive"]["row"] for x in last["pairs"]] + [x["row"] for x in last["guards"]]
    old_rows += [e["row"] for cohort in last["evaluation"].values() for e in cohort]
    overlap = {
        f"{a}_vs_{b}": diagnostic.overlap_audit([e["row"] for e in va], [e["row"] for e in vb])
        for at, (a, va) in enumerate(by_name.items())
        for b, vb in list(by_name.items())[at + 1 :]
    }
    overlap.update(
        {f"{a}_old": diagnostic.overlap_audit([e["row"] for e in va], old_rows) for a, va in by_name.items()}
    )
    locked = {**fixed, "discovery": pool, "code_guards": guards, "evaluation": cases, "overlap": overlap}
    write_json(LOCK, locked)
    return locked


def raw(cfg, name, which, device):
    locked = lock_protocol(cfg)
    file = ROOT / f"{name}_{which}.json"
    if file.exists():
        raise FileExistsError(file)
    ref = model_file(cfg, name)
    if name not in cfg["source_sha256"]:
        verify(LOCK, read_json(ref)["lock_sha256"])
    model = load_model(ref.parent, device)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("not physical same-parameter model")
    gen = locked["settings"]
    tok = Tokenizer.from_file(gen["tokenizer"])
    split = locked["discovery"] if which == "discovery" else locked["evaluation"][which]
    rows, sentinel = engine.generate(model, split, tok, gen)
    ROOT.mkdir(parents=True, exist_ok=True)
    write_json(
        file, {"checkpoint_sha256": sha(ref), "lock_sha256": sha(LOCK), "preflight": sentinel, "rows": rows}
    )
    print(
        which,
        name,
        len(rows),
        sum(r["correct"] for r in rows if r["task"] == "gsm_diag"),
        sum(r["correct"] for r in rows if r["task"] == "humaneval"),
        sentinel,
        flush=True,
    )


def boundary(tok, tokens, text, end):
    # Reproduce a prefix of actually emitted tokenizer IDs, without retokenizing its visible string.
    piece = text[:end]
    for k in range(1, len(tokens) + 1):
        if tok.decode(tokens[:k], skip_special_tokens=False).startswith(piece):
            return k
    return None


def frozen_pairs(cfg, locked, trace, tok):
    matches = []
    for e in locked["discovery"]:
        row = e["row"]
        out = trace[row["id"]]
        generated = out["generated"]
        anchor = out["text"]
        est = events(anchor, row["answer"])
        source = [v for v in est if v["category"] == "verified_equation"]
        terminal = [v for v in est if v["category"] in ("stated_conclusion", "explicit_final")]
        for term in terminal:
            earlier = next((k for k in source if k["end"] < term["start"] - 2), None)
            if earlier is None:
                continue
            idx1 = boundary(tok, generated, anchor, earlier["end"])
            idx2 = boundary(tok, generated, anchor, term["end"])
            if (
                idx1 is None
                or idx2 is None
                or idx2 - idx1 < 4
                or not score(row, tok.decode(generated[:idx1], skip_special_tokens=False))["correct"]
                or not score(row, tok.decode(generated[:idx2], skip_special_tokens=False))["correct"]
            ):
                continue
            t = len(e["input"])
            guards = sorted({t - 1, *[t + i - 1 for i in range(15, idx1, 47)], t + idx1 - 3})
            if out["finish"] == "eos" and len(generated) > idx2 + 2:
                guards = sorted(set(guards) | {t + len(generated) - 1})
            matches.append(
                {
                    "row": row,
                    "input": e["input"] + generated,
                    "term": t + idx2 - 1,
                    "eq": t + idx1 - 1,
                    "guard": guards,
                    "term_type": term["category"],
                    "tail_already_generated": len(generated) - idx2,
                    "term_idx": idx2,
                    "equation_idx": idx1,
                }
            )
            break
    matches.sort(key=lambda r: (r["tail_already_generated"] < 4, len(r["input"]), r["row"]["id"]))
    return matches[: cfg["maximum_pairs"]]


def encode_states(model, sequences):
    values = []
    with olmo_layer_rope(model):
        for ids, positions in sequences:
            inp = torch.tensor([ids], device=model.device)
            result = model.model(inp, use_cache=False).last_hidden_state[0][positions]
            values.append((result.float(), model.lm_head(result).float()))
    return values


def condition(cfg, features, logits, guard):
    _, singular, vt = torch.linalg.svd(torch.nn.functional.normalize(guard, dim=-1), full_matrices=False)
    basis = vt[singular > 0.0001 * singular.max()]
    p = features - (features @ basis.T) @ basis
    before = logits[:, cfg["eos"]]
    others = logits.clone()
    others[:, cfg["eos"]] = -torch.inf
    best = others.max(-1).values
    desired = (cfg["margin"] + best - before).clamp(0, cfg["max_positive_lift"])
    gram = p @ p.T
    ridge = cfg["ridge"] * gram.diag().mean()
    solved = p.T @ torch.linalg.solve(gram + ridge * torch.eye(len(p), device=p.device), desired)
    return solved, best, before, desired, len(basis)


def audit(cfg, w, new, h, prior_logits):
    delta = new.float() - w.float()
    after = prior_logits[:, cfg["eos"]] + h @ delta
    b = prior_logits.clone()
    b[:, cfg["eos"]] = -torch.inf
    best = b.max(-1).values
    return {
        "before": (prior_logits[:, cfg["eos"]] - best).tolist(),
        "after": (after - best).tolist(),
        "actual_change_rms": float((h @ delta).square().mean().sqrt()),
    }


@torch.inference_mode()
def construct(cfg, device):
    frozen = lock_protocol(cfg)
    path = ROOT / f"{BASE}_discovery.json"
    trace = read_json(path)
    verify(LOCK, trace["lock_sha256"])
    verify(model_file(cfg, BASE), trace["checkpoint_sha256"])
    by_id = {r["id"]: r for r in trace["rows"]}
    tok = Tokenizer.from_file(frozen["settings"]["tokenizer"])
    pairs = frozen_pairs(cfg, frozen, by_id, tok)
    if len(pairs) < cfg["minimum_pairs"]:
        write_json(
            FIT,
            {
                "lock_sha256": sha(LOCK),
                "trace_sha256": sha(path),
                "feasible": False,
                "native_pairs": len(pairs),
            },
        )
        print("frozen minimum naturally matching phases not met", len(pairs), flush=True)
        return
    model = load_model(model_file(cfg, BASE).parent, device)
    if model.get_input_embeddings().weight.data_ptr() == model.lm_head.weight.data_ptr():
        raise ValueError("the stop readout row shares embeddings")
    math = encode_states(model, [(e["input"], [e["term"], e["eq"], *e["guard"]]) for e in pairs])
    code = encode_states(model, [(e["input"], e["positions"]) for e in frozen["code_guards"]])
    t = torch.stack([a[0][0] for a in math])
    tl = torch.stack([a[1][0] for a in math])
    m = torch.stack([a[0][1] for a in math])
    ml = torch.stack([a[1][1] for a in math])
    md = torch.cat([a[0][2:] for a in math])
    cd = torch.cat([a[0] for a in code])
    protect = torch.cat((md, cd))
    w = model.lm_head.weight[cfg["eos"]]
    d, _, _, wishes, n = condition(cfg, t, tl, protect)
    dd, _, _, control_wishes, _ = condition(cfg, m, ml, protect)
    limit = cfg["row_budget_fraction"] * float(w.float().norm())
    first = (w.float() + d * min(1.0, limit / float(d.norm().clamp_min(1e-30)))).to(w.dtype)
    energy = float((first.float() - w.float()).square().sum())
    second, control_scale = physical.apply_energy(w, dd, energy, 12)
    if energy <= 0 or not torch.isfinite(second).all():
        raise ValueError("no writable nucleus for terminal readout")
    arms = {cfg["candidate"]: first, cfg["control"]: second}
    fit = {
        "lock_sha256": sha(LOCK),
        "trace_sha256": sha(path),
        "feasible": True,
        "pairs": [{k: v for k, v in r.items() if k != "input"} for r in pairs],
        "planned_positive_logits": wishes.tolist(),
        "planned_control_logits": control_wishes.tolist(),
        "guard_span_rank": n,
        "code_guard_positions": len(cd),
        "pre_equation_math_guard_positions": len(md),
        "fit_unique_input_tokens": sum(len(r["input"]) for r in pairs)
        + sum(len(r["input"]) for r in frozen["code_guards"]),
        "discovery_inputs": sum(len(r["input"]) for r in frozen["discovery"]),
        "discovery_emitted": sum(r["total_new"] for r in trace["rows"]),
        "control_scale": control_scale,
        "physical": {},
    }
    for name, v in arms.items():
        d = v.float() - w.float()
        fit["physical"][name] = {
            "energy": float(d.square().sum()),
            "actual_coordinates": int(d.count_nonzero()),
            "code_guard_max_abs_logit": float((cd @ d).abs().max()),
            "math_guard_max_abs_logit": float((md @ d).abs().max()),
            "later_conclusion": audit(cfg, w, v, t, tl),
            "earlier_equation": audit(cfg, w, v, m, ml),
        }
    write_json(FIT, fit)
    manifests = ROOT / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    source = Weights(model_file(cfg, BASE).parent)
    for name, v in arms.items():
        target = ART / name
        target.mkdir(exist_ok=True, parents=True)
        rec = {
            "method": name,
            "lock_sha256": sha(LOCK),
            "shards": {},
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        }
        for shard in sorted(set(source.mapping.values())):
            with safe_open(source.path / shard, framework="pt", device="cpu") as f:
                keys = f.keys()
                out = {k: f.get_tensor(k) for k in keys}
                if KEY in out:
                    out[KEY] = out[KEY].clone()
                    out[KEY][cfg["eos"]] = v.cpu()
                _serialize(target, shard, out, rec)
            print(name, "saved", shard, flush=True)
        if rec["index"]["metadata"]["total_parameters"] != PARAMETERS:
            raise ValueError("the final model inventory changed")
        finalize(name, source, target, {"results": str(manifests)}, rec)
        print(name, "sealed", sha(target / "fusion.json"), flush=True)


def report(cfg):
    locked = lock_protocol(cfg)
    models = (BASE, "olmo-code", cfg["candidate"], cfg["control"])
    stats = {}
    for split, cohorts in locked["evaluation"].items():
        expected = {e["row"]["id"]: e["row"] for e in cohorts}
        rows, receipts, scores = {}, {}, {}
        for name in models:
            file = ROOT / f"{name}_{split}.json"
            data = read_json(file)
            verify(LOCK, data["lock_sha256"])
            verify(model_file(cfg, name), data["checkpoint_sha256"])
            rows[name] = {r["id"]: r for r in data["rows"]}
            if rows[name].keys() != expected.keys() or not all(
                x < 0.06 for x in data["preflight"]["relative_logits"]
            ):
                raise ValueError("missing comparable cohort or native Flash preflight")
            receipts[name] = sha(file)
        for n, a in rows.items():
            maths = [r for r in a.values() if r["task"] == "gsm_diag"]
            code = [r for r in a.values() if r["task"] == "humaneval"]
            forks = [
                {
                    "id": i,
                    "strict_prefix": len(v["generated"]) < len(rows[BASE][i]["generated"])
                    and v["generated"] == rows[BASE][i]["generated"][: len(v["generated"])],
                    "old_n": rows[BASE][i]["total_new"],
                    "now_n": v["total_new"],
                    "finish": v["finish"],
                    "task": v["task"],
                    "old_correct": rows[BASE][i]["correct"],
                    "correct": v["correct"],
                    "has_explicit": any(
                        e["category"] == "explicit_final" for e in events(v["text"], expected[i]["answer"])
                    )
                    if v["task"] == "gsm_diag"
                    else None,
                }
                for i, v in a.items()
                if v["text"] != rows[BASE][i]["text"] or v["finish"] != rows[BASE][i]["finish"]
            ]
            scores[n] = {
                "math_numeric": sum(r["correct"] for r in maths),
                "math_noncap": sum(r["correct"] and r["finish"] != "length" for r in maths),
                "math_correct_explicit": sum(
                    any(
                        e["category"] == "explicit_final"
                        for e in events(r["text"], expected[r["id"]]["answer"])
                    )
                    for r in maths
                ),
                "math_cap": sum(r["finish"] == "length" for r in maths),
                "code_executed": sum(r["correct"] for r in code),
                "changes_from_directional": forks,
            }
        rng = np.random.default_rng(cfg["seed"])
        pairs = {}
        for metric, task, check in [
            ("math_numeric", "gsm_diag", lambda r: r["correct"]),
            ("math_noncap", "gsm_diag", lambda r: r["correct"] and r["finish"] != "length"),
            ("code_executed", "humaneval", lambda r: r["correct"]),
        ]:
            ids = [i for i, v in expected.items() if v["task"] == task]
            idx = rng.integers(len(ids), size=(cfg["bootstrap_reps"], len(ids)))
            x = np.array([check(rows[cfg["candidate"]][i]) for i in ids], dtype=np.int8)
            pairs[metric] = {}
            for n in (BASE, "olmo-code", cfg["control"]):
                y = np.array([check(rows[n][i]) for i in ids], dtype=np.int8)
                d = x - y
                pairs[metric][n] = {
                    "gain_loss": [int((d > 0).sum()), int((d < 0).sum())],
                    "delta_pp": float(100 * d.mean()),
                    "paired_95_pp": (100 * np.quantile(d[idx].mean(1), [0.025, 0.975])).tolist(),
                }
        stats[split] = {"scores": scores, "paired": pairs, "receipts": receipts}
    ok = True
    for per in stats.values():
        c, a, b = (per["scores"][k] for k in (cfg["candidate"], BASE, "olmo-code"))
        ok = (
            ok
            and c["math_noncap"] > a["math_noncap"]
            and c["math_numeric"] >= max(a["math_numeric"], b["math_numeric"])
            and c["code_executed"] >= max(a["code_executed"], b["code_executed"])
        )
    write_json(
        SCORES, {"lock_sha256": sha(LOCK), "fit_sha256": sha(FIT), "eligible": ok, "evaluation": stats}
    )
    print(
        "qualified",
        ok,
        {
            s: {
                n: {k: v for k, v in r.items() if k != "changes_from_directional"}
                for n, r in d["scores"].items()
            }
            for s, d in stats.items()
        },
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "discover", "construct", "evaluate", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        lock_protocol(cfg)
        print("terminal protocol frozen", sha(LOCK), flush=True)
    elif args.action == "discover":
        raw(cfg, BASE, "discovery", args.device)
    elif args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "evaluate":
        for split in ("development", "independent"):
            raw(cfg, args.name, split, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
