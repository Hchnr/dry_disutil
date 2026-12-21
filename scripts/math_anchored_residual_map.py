"""Fit a layer-ordered Code residual map on Math3.1 SwiGLU states."""

import argparse
import gc
from functools import partial
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import prompt, score
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_attention_phase_map as decode
from scripts import math_code_revision as sources
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

STEM = "math_anchored_residual_map"
PLAN = Path(f"configs/{STEM}.json")
LOCK = REPORTS / f"{STEM}_lock.json"
FIT = REPORTS / f"{STEM}_fit.json"
SCORES = REPORTS / f"{STEM}_scores.json"
ROOT = Path(f"results/ifeval_fusion/{STEM}")
ART = Path(f"/tmp/dry_disutil_20261218/{STEM}")
PARAMS = 7_298_011_136


def lock_protocol(cfg):
    generation = sources.baseline.GENERATION
    gen = read_json(generation)
    tk = Tokenizer.from_file(gen["tokenizer"])
    math_tk = Tokenizer.from_file(str(sources.MODELS / "olmo-math31/tokenizer.json"))
    for name, digest in cfg["sources"].items():
        verify(sources.MODELS / name / "source.json", digest)
    receipts = {
        str(path): sha(path)
        for path in (
            PLAN,
            Path(__file__),
            Path(decode.__file__),
            generation,
            Path("src/drydistill/generation.py"),
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_rope.py"),
            Path(gen["tokenizer"]),
        )
    }
    fixed = {
        "source_sha256": cfg["sources"],
        "engine_sha256": receipts,
        "promotion": "on both frozen splits, strictly improve execution vs Math3.1 and at least tie its noncap correct arithmetic; on independent math keep numeric fallback at least tied",
    }
    if LOCK.exists():
        saved = read_json(LOCK)
        if any(saved[k] != v for k, v in fixed.items()):
            raise ValueError("the frozen residual mapping changed")
        return saved

    def encode(text):
        tokens = tk.encode(text, add_special_tokens=False).ids
        if tokens != math_tk.encode(text, add_special_tokens=False).ids:
            raise ValueError("the source vocabularies disagree on a frozen prompt or reference")
        return tokens

    def items(split, use_refs):
        math = [
            ({"id": a[0], "question": a[1], "answer": a[-1], "task": "gsm_diag"}, a[2] if use_refs else None)
            for a in cfg[f"{split}_math"]
        ]
        code = [
            ({**{k: v for k, v in a.items() if k != "reference"}, "task": "mbpp_diag"}, a.get("reference"))
            for a in cfg[f"{split}_code"]
        ]
        rows = []
        for row, reference in math + code:
            wrapped, budget = prompt(row, gen)
            ids = encode(wrapped)
            entry = {"row": row, "ids": ids, "budget": budget}
            if use_refs:
                if score(row, reference)["correct"] != 1:
                    raise ValueError(f"frozen reference failed original scorer: {row['id']}")
                ref_ids = encode(wrapped + reference)
                common = next((i for i, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), len(ids))
                entry.update({"ref_ids": ref_ids, "at": common, "reference": reference})
            rows.append(entry)
        return rows

    fit, probe = items("fit", True), items("probe", True)
    evaluations = {name: items(name, False) for name in ("development", "independent")}
    ids = [e["row"]["id"] for partition in (fit, probe, *evaluations.values()) for e in partition]
    if len(set(ids)) != len(ids):
        raise ValueError("task IDs collide")
    partitions = {"fit": fit, "reference_probe": probe, **evaluations}
    overlap = {
        f"{a}_vs_{b}": diagnostic.overlap_audit([e["row"] for e in first], [e["row"] for e in second])
        for ai, (a, first) in enumerate(partitions.items())
        for b, second in list(partitions.items())[ai + 1 :]
    }
    fit_tokens = sum(len(e["ref_ids"]) for e in fit)
    if fit_tokens > cfg["calibration_token_cap"]:
        raise ValueError("unique input cap exceeded")
    lock = {
        **fixed,
        "fit": fit,
        "probe": probe,
        "evaluation": evaluations,
        "fit_unique_tokens": fit_tokens,
        "overlap": overlap,
        "stop_ids": gen["stops"],
        "cache_length": gen["cache_length"],
    }
    write_json(LOCK, lock)
    return lock


def module(model, layer):
    return model.model.layers[layer].mlp.down_proj


def rms(a):
    return a.square().mean(dim=-1, keepdim=True).sqrt()


@torch.inference_mode()
def capture(model, rows, layers, *, logits=False):
    active = {}
    out = {i: {"features": [], "pre": [], "post": []} for i in layers}
    nll = {}

    def get(tag, layer, _module, args, value):
        active[(layer, tag)] = (args[0] if tag == "features" else value)[0]

    handles = []
    for i in layers:
        layer = model.model.layers[i]
        down = layer.mlp.down_proj
        handles.extend(
            (
                down.register_forward_hook(partial(get, "features", i)),
                down.register_forward_hook(partial(get, "pre", i)),
                layer.post_feedforward_layernorm.register_forward_hook(partial(get, "post", i)),
            )
        )
    try:
        with olmo_layer_rope(model):
            for item in rows:
                active.clear()
                seq = torch.tensor([item["ref_ids"]], device=model.device)
                if logits:
                    num = len(item["ref_ids"]) - item["at"]
                    values = model(seq, use_cache=False, logits_to_keep=num + 1).logits[0, :-1].float()
                    target = seq[0, -num:]
                    nll[item["row"]["id"]] = {
                        "nll": float(torch.nn.functional.cross_entropy(values, target)),
                        "target_tokens": num,
                    }
                else:
                    model.model(seq, use_cache=False)
                for i, grouped in out.items():
                    for tag in grouped:
                        grouped[tag].append(active[i, tag][item["at"] - 1 : -1].float().cpu())
    finally:
        for handle in handles:
            handle.remove()
    return {
        i: {tag: torch.cat(values).to(model.device) for tag, values in grouped.items()}
        for i, grouped in out.items()
    }, nll


def positions(rows, device):
    return torch.tensor(
        [e["row"]["task"] == "mbpp_diag" for e in rows for _ in range(len(e["ref_ids"]) - e["at"])],
        device=device,
        dtype=torch.bool,
    )


def suggest(code, current, math_base, gain, mask):
    # Match Code's normalized output direction while retaining Math's current pre-normalization row scale.
    if (gain.float().abs() < 1e-5).any():
        raise ValueError("cannot invert this Math RMSNorm gain")
    pulled = code["post"][mask] / gain.float()
    pulled = pulled / rms(pulled).clamp_min(1e-15) * rms(current["pre"][mask])
    return pulled - current["pre"][mask], math_base["pre"][~mask] - current["pre"][~mask]


def solve(cfg, code_features, math_features, code_delta, math_delta, cap, *, protected):
    x = code_features / len(code_features) ** 0.5
    y = code_delta / len(code_features) ** 0.5
    if protected:
        w = (cfg["math_loss_weight"] / len(math_features)) ** 0.5
        x = torch.cat((x, w * math_features))
        y = torch.cat((y, w * math_delta))
    gram = x @ x.T
    ridge = cfg["ridge_scale"] * gram.diag().mean()
    dual = torch.linalg.solve(gram + ridge * torch.eye(len(x), device=x.device), y)
    delta = dual.T @ x
    return delta * min(1.0, cap / float(delta.norm()))


def apply_energy(base, proposed, energy, iterations):
    first = base.float()

    def materialize(scale):
        value = (first + scale * proposed).to(base.dtype)
        return value, float((value.float() - first).square().sum())

    lo, hi = 0.0, 1.0
    best, seen = materialize(hi)
    while seen < energy and hi < 16:
        hi *= 2
        best, seen = materialize(hi)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        weight, seen = materialize(mid)
        if seen < energy:
            lo = mid
        else:
            hi = mid
        best = weight
    return best, mid


def local(gain, before, after, state, code, original, mask):
    step = after.float() - before.float()
    changed = (state["features"].bfloat16() @ after.T).float()
    effect = gain(changed.bfloat16()).float()
    original_state = state["post"]
    code_wants = code["post"][mask] - original_state[mask]
    difference = effect[mask] - original_state[mask]
    guard = original["post"][~mask]
    return {
        "bf16_E": float(step.square().sum()),
        "changed_coordinates": int(step.count_nonzero()),
        "source_post_gap_rms": float(code_wants.square().mean().sqrt()),
        "retained_code_direction": float((difference * code_wants).sum() / code_wants.square().sum()),
        "code_gap_after_over_before": float(
            ((effect[mask] - code["post"][mask]).square().sum() / code_wants.square().sum()).sqrt()
        ),
        "math_post_gap_before_rms": float((original_state[~mask] - guard).square().mean().sqrt()),
        "math_post_gap_after_rms": float((effect[~mask] - guard).square().mean().sqrt()),
    }


@torch.inference_mode()
def export(cfg, lock, arms):
    source = Weights(sources.MODELS / "olmo-math31")
    manifests = ROOT / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for name, deltas in arms.items():
        target = ART / name
        target.mkdir(parents=True, exist_ok=True)
        summary = {
            "method": name,
            "lock_sha256": sha(LOCK),
            "shards": {},
            "calibration_unique_tokens": lock["fit_unique_tokens"],
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        }
        for shard in sorted(set(source.mapping.values())):
            with safe_open(source.path / shard, framework="pt", device="cpu") as reader:
                keys = reader.keys()
                weights = {key: deltas[key] if key in deltas else reader.get_tensor(key) for key in keys}
                _serialize(target, shard, weights, summary)
            print(name, "saved", shard, flush=True)
        if summary["index"]["metadata"]["total_parameters"] != PARAMS:
            raise ValueError("export changed the parameter inventory")
        finalize(name, source, target, {"results": str(manifests)}, summary)
        print(name, "sealed", sha(target / "fusion.json"), flush=True)


@torch.inference_mode()
def construct(cfg, device):
    lock = lock_protocol(cfg)
    torch.set_float32_matmul_precision("highest")
    layers = cfg["layers"]
    fit, probe = lock["fit"], lock["probe"]
    cc = load_model(sources.MODELS / "olmo-code", device)
    donor, _ = capture(cc, fit, layers)
    _, code_nll = capture(cc, probe, [], logits=True)
    donor_down = {i: module(cc, i).weight.detach().cpu() for i in layers}
    del cc
    gc.collect()
    torch.cuda.empty_cache()
    math = load_model(sources.MODELS / "olmo-math31", device)
    original, _ = capture(math, fit, layers)
    _, baseline_nll = capture(math, probe, [], logits=True)
    raw = {i: module(math, i).weight.detach().clone() for i in layers}
    mask = positions(fit, device)
    edits = {cfg["candidate"]: {}, cfg["control"]: {}}
    measures = {}
    for i in layers:
        protected, control = cfg["candidate"], cfg["control"]
        before = raw[i]
        norm = math.model.layers[i].post_feedforward_layernorm
        cap = cfg["donor_weight_norm_cap"] * float((donor_down[i].to(device).float() - before.float()).norm())
        measures[str(i)] = {}
        energy = None
        for name in (protected, control):
            for at in layers:
                module(math, at).weight.copy_(edits[name].get(at, raw[at]))
            current = capture(math, fit, [i])[0][i]
            code_delta, math_delta = suggest(donor[i], current, original[i], norm.weight, mask)
            update = solve(
                cfg,
                current["features"][mask],
                current["features"][~mask],
                code_delta,
                math_delta,
                cap,
                protected=name == protected,
            )
            if energy is None:
                after, scale = (before.float() + update).to(before.dtype), 1.0
                energy = float((after.float() - before.float()).square().sum())
            else:
                after, scale = apply_energy(before, update, energy, cfg["energy_matching_steps"])
            edits[name][i] = after
            measures[str(i)][name] = {
                **local(norm, before, after, current, donor[i], original[i], mask),
                "control_scale": scale,
                "donor_down_difference_frobenius": cap,
            }
        print("layer", i, measures[str(i)], flush=True)
    outputs = {"olmo-code": code_nll, "olmo-math31": baseline_nll}
    for name, edit in edits.items():
        for i, value in edit.items():
            module(math, i).weight.copy_(value)
        _, outputs[name] = capture(math, probe, [], logits=True)
    write_json(
        FIT,
        {
            "lock_sha256": sha(LOCK),
            "per_layer": measures,
            "code_fit_positions": int(mask.sum()),
            "math_fit_positions": int((~mask).sum()),
            "independent_reference_nll": outputs,
        },
    )
    cpu_edits = {
        name: {f"model.layers.{i}.mlp.down_proj.weight": value.cpu() for i, value in edit.items()}
        for name, edit in edits.items()
    }
    del math
    gc.collect()
    torch.cuda.empty_cache()
    export(cfg, lock, cpu_edits)


def evaluate(cfg, name, device):
    lock_protocol(cfg)
    decode.ROOT, decode.ART, decode.LOCK = ROOT, ART, LOCK
    decode.lock_protocol = lock_protocol
    decode.evaluate(cfg, name, device)


def report(cfg):
    lock = lock_protocol(cfg)
    arms = ("olmo-math31", "olmo-code", cfg["candidate"], cfg["control"])
    collected = {}
    for split, frozen in lock["evaluation"].items():
        expected = {e["row"]["id"]: e["row"]["task"] for e in frozen}
        rows, receipts, metrics = {}, {}, {}
        for name in arms:
            path = ROOT / f"{name}_{split}.json"
            material = read_json(path)
            verify(LOCK, material["protocol_sha256"])
            manifest = (
                sources.MODELS / name / "source.json"
                if name in cfg["sources"]
                else ART / name / "fusion.json"
            )
            verify(manifest, material["model_manifest_sha256"])
            actual = {r["id"]: r["task"] for r in material["rows"]}
            if (
                actual != expected
                or len(material["rows"]) != len(expected)
                or not all(material["verification"]["top1"])
            ):
                raise ValueError("missing comparable tasks or Flash preflight")
            rows[name] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in material["rows"]}
            receipts[name] = sha(path)
        for task, names in (
            ("gsm_diag", ("numeric_fallback", "completed_numeric", "strict_marked")),
            ("mbpp_diag", ("executed",)),
        ):
            ids = [i for i, t in expected.items() if t == task]
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            idx = rng.integers(0, len(ids), size=(cfg["bootstrap_reps"], len(ids)))
            for metric in names:
                vals = {name: [sources.passed(rows[name][i], metric) for i in ids] for name in arms}
                metrics[metric] = {"count": {name: sum(hit) for name, hit in vals.items()}, "n": len(ids)}
                for against in (arms[0], arms[3]):
                    dif = np.array(vals[cfg["candidate"]], dtype=np.int8) - np.array(
                        vals[against], dtype=np.int8
                    )
                    metrics[metric][against] = {
                        "delta_pp": float(100 * dif.mean()),
                        "gains_losses": [int((dif > 0).sum()), int((dif < 0).sum())],
                        "paired_95_pp": (100 * np.quantile(dif[idx].mean(1), [0.025, 0.975])).tolist(),
                    }
        collected[split] = {"metrics": metrics, "rows": rows, "receipts": receipts}
    eligible = (
        all(
            e["metrics"]["executed"]["olmo-math31"]["delta_pp"] > 0
            and e["metrics"]["completed_numeric"]["olmo-math31"]["delta_pp"] >= 0
            for e in collected.values()
        )
        and collected["independent"]["metrics"]["numeric_fallback"]["olmo-math31"]["delta_pp"] >= 0
    )
    write_json(SCORES, {"lock_sha256": sha(LOCK), "eligible_for_formal": eligible, "evaluation": collected})
    print(
        "eligible",
        eligible,
        {k: {m: d["count"] for m, d in v["metrics"].items()} for k, v in collected.items()},
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "construct", "evaluate", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:4")
    args = ap.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        lock = lock_protocol(cfg)
        print("frozen", sha(LOCK), "fit tokens", lock["fit_unique_tokens"], flush=True)
    elif args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "evaluate":
        evaluate(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
