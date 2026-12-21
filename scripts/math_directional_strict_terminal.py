"""Match an EOS-only intervention's dose while protecting tentative conclusions."""

import argparse
from bisect import bisect_left
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import prompt, score
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_counterfactual_protocol as engine
from scripts import math_delta_path_protocol as larger
from scripts import math_directional_terminal as original
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import CALC, TENTATIVE, arithmetic, events

STEM = "math_directional_strict_terminal"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
FIT = REPORTS / f"{STEM}_fit.json"
SCORES = REPORTS / f"{STEM}_scores.json"
ROOT = Path(f"results/ifeval_fusion/{STEM}")
ART = Path(f"/tmp/dry_disutil_20261218/{STEM}")
BROAD = "directional-terminal-eos"


def model_file(cfg, name):
    if name == cfg["name"]:
        return ART / name / "fusion.json"
    return original.model_file(read_json(original.PLAN), name)


def lock_protocol(cfg):
    orig_cfg = read_json(original.PLAN)
    old = original.lock_protocol(orig_cfg)
    settings = old["settings"]
    ext = read_json(larger.LOCK)
    discovery = original.ROOT / f"{original.BASE}_discovery.json"
    fit_snapshot = read_json(original.FIT)
    verify(original.LOCK, fit_snapshot["lock_sha256"])
    verify(discovery, fit_snapshot["trace_sha256"])
    anchors = (original.BASE, BROAD)
    fixed = {
        "code_sha256": {
            str(p): sha(p) for p in (PLAN, Path(__file__), Path(original.__file__), Path(engine.__file__))
        },
        "discovery_sha256": sha(discovery),
        "prior_fit_sha256": sha(original.FIT),
        "anchor_manifests": {n: sha(model_file(cfg, n)) for n in anchors},
        "settings": settings,
        "eos": orig_cfg["eos"],
        "qualification": "independent explicit-correct at least anchor, numeric no loss, exact correct-code set preserved, completed math improvement",
    }
    if LOCK.exists():
        v = read_json(LOCK)
        if any(v[k] != value for k, value in fixed.items()):
            raise ValueError("strict recovery study has changed")
        return v
    math = [{"id": i, "question": q, "answer": a, "task": "gsm_diag"} for i, q, a in cfg["math"]]
    code = [
        {
            "id": e["id"],
            "question": f'def {e["signature"]}:\n    """{e["description"]}"""\n',
            "task": "humaneval",
            "tests": e["tests"],
        }
        for e in cfg["code"]
    ]
    seen = [
        e["row"]
        for partition in (
            old["discovery"],
            old["code_guards"],
            *old["evaluation"].values(),
            ext["cohort"]["holdout"],
        )
        for e in partition
    ]
    overlap = diagnostic.overlap_audit(seen, math + code)
    tok = Tokenizer.from_file(settings["tokenizer"])
    ms = Tokenizer.from_file(str(model_file(cfg, original.BASE).parent / "tokenizer.json"))
    pack = []
    for row in math + code:
        text, limit = prompt(row, settings)
        ids = tok.encode(text, add_special_tokens=False).ids
        if ids != ms.encode(text, add_special_tokens=False).ids:
            raise ValueError("the native tokenizer changes a new confirmation prompt")
        pack.append({"row": row, "input": ids, "limit": limit})
    frozen = {
        **fixed,
        "overlap": overlap,
        "confirmation": pack,
        "same_bf16_energy_as_broad": fit_snapshot["physical"][BROAD]["energy"],
    }
    write_json(LOCK, frozen)
    return frozen


def supported(match):
    raw = match["value"].replace(",", "")
    return arithmetic(match["expr"]) == Fraction(raw)


def collect(cfg, locked, old, source, tok):
    by_id = {r["id"]: r for r in source["rows"]}
    candidates, others = [], []
    for item in old["discovery"]:
        row = item["row"]
        actual = by_id[row["id"]]
        gen, text = actual["generated"], actual["text"]
        if not gen:
            continue
        explicit = next((e for e in events(text, row["answer"]) if e["category"] == "explicit_final"), None)
        t = len(item["input"])
        ends = [len(tok.decode(gen[: i + 1], skip_special_tokens=False)) for i in range(len(gen))]
        cut = explicit["start"] if explicit else len(text) + 1
        positive = original.boundary(tok, gen, text, explicit["end"]) if explicit else None
        if positive and not score(row, tok.decode(gen[:positive], skip_special_tokens=False))["correct"]:
            positive = None
        guard = {t - 1}
        for regex in (CALC, TENTATIVE):
            for m in regex.finditer(text):
                if m.end() >= cut or (regex is CALC and not supported(m)):
                    continue
                idx = bisect_left(ends, m.end())
                if idx >= len(gen):
                    continue
                for plus in (0, 1):
                    absolute = t + idx + plus
                    if absolute < len(gen) + t and (positive is None or absolute < t + positive - 1):
                        guard.add(absolute)
        r = {
            "row": row,
            "input": item["input"] + gen,
            "protect": sorted(guard),
            "native_tokens": len(gen),
            "native_finish": actual["finish"],
        }
        if positive:
            r["positive"] = t + positive - 1
            r["strict_position"] = positive
            candidates.append(r)
        elif len(guard) > 1:
            others.append(r)
    candidates.sort(key=lambda e: (len(e["input"]), e["row"]["id"]))
    others.sort(key=lambda e: (len(e["input"]), e["row"]["id"]))
    return candidates, candidates[: cfg["max_strict"]], others


@torch.inference_mode()
def construct(cfg, device):
    locked = lock_protocol(cfg)
    old_cfg = read_json(original.PLAN)
    old = original.lock_protocol(old_cfg)
    path = original.ROOT / f"{original.BASE}_discovery.json"
    verify(path, locked["discovery_sha256"])
    base = read_json(path)
    verify(original.LOCK, base["lock_sha256"])
    tok = Tokenizer.from_file(locked["settings"]["tokenizer"])
    available, positives, ancillary = collect(cfg, locked, old, base, tok)
    if len(positives) < cfg["min_strict"]:
        write_json(FIT, {"lock_sha256": sha(LOCK), "feasible": False, "available": len(available)})
        raise ValueError("too few natural strict final states")
    model = load_model(model_file(cfg, original.BASE).parent, device)
    old_positive = [
        original.encode_states(model, [(p["input"][: p["positive"] + 1], [p["positive"]])])[0][0][0]
        for p in positives
    ]
    q = torch.stack(old_positive)
    guard_sequences = [(i["input"][: max(i["protect"]) + 1], i["protect"]) for i in (*positives, *ancillary)]
    guard = original.encode_states(model, guard_sequences)
    code = original.encode_states(model, [(g["input"], g["positions"]) for g in old["code_guards"]])
    raw_guard = torch.cat([a[0] for a in (*guard, *code)])
    _, u, vt = torch.linalg.svd(torch.nn.functional.normalize(raw_guard, dim=-1), full_matrices=False)
    modes = vt[u > u.max() * 0.0001]
    p = q - (q @ modes.T) @ modes
    gram = p @ p.T
    rhs = q.new_full((len(q),), cfg["prior_logits"])
    diff = p.T @ torch.linalg.solve(gram + 0.025 * gram.diag().mean() * torch.eye(len(q), device=device), rhs)
    old_row = model.lm_head.weight[locked["eos"]]
    updated, scale = physical_match(old_row, diff, locked["same_bf16_energy_as_broad"])
    displacement = updated.float() - old_row.float()
    phy = float(displacement.square().sum())
    measured = {
        "same_dose_ratio": phy / locked["same_bf16_energy_as_broad"],
        "stored_coordinates": int(displacement.count_nonzero()),
        "target_increments": (q @ displacement).tolist(),
        "max_protected_logit_abs": float((raw_guard @ displacement).abs().max()),
    }
    if abs(measured["same_dose_ratio"] - 1) > 0.015 or measured["max_protected_logit_abs"] > 0.1:
        write_json(FIT, {"lock_sha256": sha(LOCK), "feasible": False, "physical": measured})
        raise ValueError("fixed-energy guard constraints failed after BF16 mapping")
    write_json(
        FIT,
        {
            "lock_sha256": sha(LOCK),
            "feasible": True,
            "available_strict_count": len(available),
            "available_native_eos_already_at_strict": sum(
                e["native_finish"] == "eos" and e["native_tokens"] == e["strict_position"] for e in available
            ),
            "positives": [{k: v for k, v in r.items() if k != "input"} for r in positives],
            "extra_guard_ids": [e["row"]["id"] for e in ancillary],
            "protected_rank": len(modes),
            "guard_positions": len(raw_guard),
            "strict_and_math_guard_tokens": sum(len(v[0]) for v in guard_sequences)
            + sum(r["positive"] + 1 for r in positives),
            "code_guard_tokens": sum(len(e["input"]) for e in old["code_guards"]),
            "scale": scale,
            "physical": measured,
        },
    )
    source = Weights(model_file(cfg, original.BASE).parent)
    root = ART / cfg["name"]
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "method": cfg["name"],
        "lock_sha256": sha(LOCK),
        "shards": {},
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    for shard in sorted(set(source.mapping.values())):
        with safe_open(source.path / shard, framework="pt", device="cpu") as r:
            keys = r.keys()
            data = {k: r.get_tensor(k) for k in keys}
            if original.KEY in data:
                data[original.KEY] = data[original.KEY].clone()
                data[original.KEY][locked["eos"]] = updated.cpu()
            _serialize(root, shard, data, manifest)
        print(cfg["name"], "saved", shard, flush=True)
    results = ROOT / "manifests"
    results.mkdir(parents=True, exist_ok=True)
    if manifest["index"]["metadata"]["total_parameters"] != original.PARAMETERS:
        raise ValueError("physical model size changed")
    finalize(cfg["name"], source, root, {"results": str(results)}, manifest)
    print(cfg["name"], "sealed", sha(root / "fusion.json"), flush=True)


def physical_match(row, delta, target):
    from scripts.math_anchored_residual_map import apply_energy

    return apply_energy(row, delta, target, 14)


@torch.inference_mode()
def run(cfg, name, device):
    lock = lock_protocol(cfg)
    ref = model_file(cfg, name)
    art = read_json(ref)
    if name == cfg["name"]:
        verify(LOCK, art["lock_sha256"])
    else:
        verify(ref, lock["anchor_manifests"][name])
    for f, digest in art["shards"].items():
        verify(ref.parent / f, digest)
    model = load_model(ref.parent, device)
    if sum(p.numel() for p in model.parameters()) != original.PARAMETERS:
        raise ValueError("physical model size changed")
    settings = lock["settings"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    rows, preflight = engine.generate(model, lock["confirmation"], tok, settings)
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{name}.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(
        path, {"lock_sha256": sha(LOCK), "checkpoint_sha256": sha(ref), "sentinel": preflight, "rows": rows}
    )
    print(name, len(rows), sha(path), preflight, flush=True)


def report(cfg):
    lock = lock_protocol(cfg)
    names = (original.BASE, BROAD, cfg["name"])
    expected = {e["row"]["id"]: e["row"] for e in lock["confirmation"]}
    maths = [i for i, r in expected.items() if r["task"] == "gsm_diag"]
    code = [i for i, r in expected.items() if r["task"] == "humaneval"]
    by, digests = {}, {}
    for name in names:
        path = ROOT / f"{name}.json"
        doc = read_json(path)
        verify(LOCK, doc["lock_sha256"])
        verify(model_file(cfg, name), doc["checkpoint_sha256"])
        by[name] = {r["id"]: r for r in doc["rows"]}
        if by[name].keys() != expected.keys() or len(doc["rows"]) != len(expected):
            raise ValueError("not the frozen confirmation case set")
        digests[name] = {"sha256": sha(path), "sentinel": doc["sentinel"]}
    explicit = {
        n: {
            i: any(e["category"] == "explicit_final" for e in events(d[i]["text"], expected[i]["answer"]))
            for i in maths
        }
        for n, d in by.items()
    }
    selected = by[cfg["name"]]
    baseline = by[original.BASE]
    stats = {
        n: {
            "raw": sum(a[i]["correct"] for i in maths),
            "completed": sum(a[i]["correct"] and a[i]["finish"] != "length" for i in maths),
            "explicit": sum(explicit[n].values()),
            "code": sum(a[i]["correct"] for i in code),
        }
        for n, a in by.items()
    }
    rng = np.random.default_rng(cfg["seed"])
    ix = rng.integers(len(maths), size=(cfg["bootstrap_reps"], len(maths)))
    paired = {}
    for n in (original.BASE, BROAD):
        full = np.array(
            [
                int(selected[i]["correct"] and selected[i]["finish"] != "length")
                - int(by[n][i]["correct"] and by[n][i]["finish"] != "length")
                for i in maths
            ]
        )
        end = np.array([int(explicit[cfg["name"]][i]) - int(explicit[n][i]) for i in maths])
        paired[n] = {
            label: {
                "delta_pp": float(100 * v.mean()),
                "paired_95_pp": (100 * np.quantile(v[ix].mean(1), [0.025, 0.975])).tolist(),
                "gains": int((v > 0).sum()),
                "losses": int((v < 0).sum()),
            }
            for label, v in (("completed", full), ("explicit", end))
        }
    witnessed = {}
    for n in (BROAD, cfg["name"]):
        witnessed[n] = [
            {
                "id": i,
                "task": r["task"],
                "baseline_finish": baseline[i]["finish"],
                "finish": r["finish"],
                "baseline_tokens": baseline[i]["total_new"],
                "tokens": r["total_new"],
                "raw_before": baseline[i]["correct"],
                "raw_now": r["correct"],
                "strict_prefix": len(r["generated"]) < len(baseline[i]["generated"])
                and r["generated"] == baseline[i]["generated"][: r["total_new"]],
            }
            for i, r in by[n].items()
            if (r["generated"], r["finish"]) != (baseline[i]["generated"], baseline[i]["finish"])
        ]
    write_json(
        SCORES,
        {
            "lock_sha256": sha(LOCK),
            "groups": stats,
            "paired": paired,
            "changes": witnessed,
            "raw_receipts": digests,
            "code_pass_set_exact": {n: [i for i in code if data[i]["correct"]] for n, data in by.items()},
        },
    )
    print(stats, paired, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "construct", "run", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        locked = lock_protocol(cfg)
        print("strict-only confirmation", sha(LOCK), len(locked["confirmation"]), flush=True)
    elif args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "run":
        run(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
