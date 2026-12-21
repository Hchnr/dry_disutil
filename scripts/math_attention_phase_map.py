"""Map teacher attention content along completed-work directions across all O projections."""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.generation import early_stop, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import math_code_revision as sources
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_attention_phase_map.json")
LOCK = REPORTS / "math_attention_phase_map_lock.json"
GEOMETRY = REPORTS / "math_attention_phase_map_geometry.json"
SCORES = REPORTS / "math_attention_phase_map_scores.json"
ROOT = Path("results/ifeval_fusion/math_attention_phase_map")
ART = Path("/tmp/dry_disutil_20261218/math_attention_phase_map")


def lock_protocol(cfg):
    gen = read_json(sources.baseline.GENERATION)
    tok = Tokenizer.from_file(gen["tokenizer"])
    math_tok = Tokenizer.from_file(str(sources.MODELS / "olmo-math31/tokenizer.json"))
    for name, digest in cfg["sources"].items():
        verify(sources.MODELS / name / "source.json", digest)
    fixed = {
        "script_sha256": sha(Path(__file__)),
        "plan_sha256": sha(PLAN),
        "generation_sha256": sha(sources.baseline.GENERATION),
        "tokenizer_sha256": sha(Path(gen["tokenizer"])),
        "source_sha256": cfg["sources"],
        "method": "matched-phase attention input; ridge protection; equal FP32 weight norms",
    }
    if LOCK.exists():
        saved = read_json(LOCK)
        if any(saved[k] != v for k, v in fixed.items()):
            raise ValueError("phase experiment changed after its freeze")
        return saved

    def encode(text):
        a = tok.encode(text, add_special_tokens=False).ids
        if a != math_tok.encode(text, add_special_tokens=False).ids:
            raise ValueError("the teachers encoded a fixed probe differently")
        return a

    def math_prompt(question):
        return prompt({"question": question, "task": "gsm_diag"}, gen)[0]

    constructing = {
        "ready": [],
        "unfinished": [],
        "early": [],
        "code": [encode(v) for v in cfg["protected_code"]],
    }
    construction_questions = []
    for story, first, second, work in cfg["phase_pairs"]:
        a, b = story + " " + first, story + " " + second
        construction_questions.extend(({"question": a}, {"question": b}))
        constructing["ready"].append(encode(math_prompt(a) + work + "\n\n"))
        constructing["unfinished"].append(encode(math_prompt(b) + work + "\n\n"))
        constructing["early"].append(encode(math_prompt(a)))
    count = sum(len(tokens) for group in constructing.values() for tokens in group)
    if count > cfg["construction_token_cap"]:
        raise ValueError(f"construction used {count} tokens beyond its predeclared limit")
    evaluation = {}
    for split in ("development", "independent"):
        rows = [
            {"id": ident, "question": question, "answer": answer, "task": "gsm_diag"}
            for ident, question, answer in cfg[split + "_math"]
        ]
        rows.extend({**r, "task": "mbpp_diag"} for r in cfg[split + "_code"])
        evaluation[split] = [
            {"row": row, "ids": encode(prompt(row, gen)[0]), "budget": prompt(row, gen)[1]} for row in rows
        ]
    dev, hold = ([r["row"] for r in evaluation[k]] for k in ("development", "independent"))
    reconstruction = construction_questions + [{"question": r} for r in cfg["protected_code"]]
    overlap = {
        "construction_vs_development": diagnostic.overlap_audit(reconstruction, dev),
        "construction_vs_independent": diagnostic.overlap_audit(reconstruction, hold),
        "development_vs_independent": diagnostic.overlap_audit(dev, hold),
    }
    value = {
        **fixed,
        "construction": constructing,
        "construction_tokens": count,
        "evaluation": evaluation,
        "split_overlap": overlap,
        "stop_ids": gen["stops"],
        "cache_length": gen["cache_length"],
    }
    write_json(LOCK, value)
    return value


@torch.inference_mode()
def capture(cfg, lock, device):
    model = load_model(sources.MODELS / "olmo-code", device)
    tapped = {}

    def save(i):
        def hook(_module, args):
            tapped[i] = args[0][0].detach()

        return hook

    handles = [
        block.self_attn.o_proj.register_forward_pre_hook(save(i))
        for i, block in enumerate(model.model.layers)
    ]
    out = {}
    try:
        with olmo_layer_rope(model):
            for group, seqs in lock["construction"].items():
                rows = []
                for seq in seqs:
                    tapped.clear()
                    model.model(torch.tensor([seq], device=device), use_cache=False)
                    if len(tapped) != 32:
                        raise ValueError("missing native attention projection states")
                    if group == "code":
                        positions = sorted({len(seq) // 4, len(seq) // 2, 3 * len(seq) // 4, len(seq) - 1})
                    else:
                        positions = [len(seq) - 1]
                    rows.append(torch.stack([tapped[i][positions].cpu() for i in range(32)]))
                out[group] = torch.cat(rows, dim=1)
    finally:
        for handle in handles:
            handle.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def protective_directions(cfg, features, native_delta):
    stage = (features["ready"] - features["unfinished"]).T
    blocks = []
    for k in ("unfinished", "early", "code"):
        data = torch.nn.functional.normalize(features[k], dim=1)
        blocks.append(data / len(data) ** 0.5)
    protect = torch.cat(blocks)
    gram = protect @ protect.T
    ridge = cfg["relative_protection_ridge"] * gram.diag().mean()
    softened = stage - protect.T @ torch.linalg.solve(
        gram + ridge * torch.eye(len(protect), device=stage.device), protect @ stage
    )

    def best(columns):
        basis, values, _ = torch.linalg.svd(columns, full_matrices=False)
        valid = values > values[0] * cfg["relative_singular_floor"]
        basis = basis[:, valid]
        impact = native_delta @ basis
        _, order = torch.linalg.eigh(impact.T @ impact)
        return basis @ order[:, -cfg["rank"] :]

    p, u = best(softened), best(stage)
    am, bm = native_delta @ p, native_delta @ u
    scale = am.norm() / bm.norm().clamp_min(1e-30)
    return p, u, am, scale * bm, float(scale)


def physical_outputs(cfg, before, after, code_delta, features):
    step = after.float() - before.float()
    out = {
        "fp32_source_weight_energy": float(code_delta.square().sum()),
        "bf16_update_energy": float(step.square().sum()),
        "changed_coordinates": int(step.count_nonzero()),
    }
    for name, states in features.items():
        actual = step @ states.T
        donor = code_delta @ states.T
        out[name] = {
            "rms": float(actual.square().mean().sqrt()),
            "source_rms": float(donor.square().mean().sqrt()),
            "source_projection": float((actual * donor).sum() / donor.square().sum().clamp_min(1e-30)),
        }
    return out


@torch.inference_mode()
def construct(cfg, device):
    lock = lock_protocol(cfg)
    torch.set_float32_matmul_precision("highest")
    states = capture(cfg, lock, device)
    a, b = [Weights(sources.MODELS / name) for name in cfg["sources"]]
    if a.mapping.keys() != b.mapping.keys():
        raise ValueError("incompatible attention model inventories")
    arms = (cfg["protected"], cfg["control"])
    records = {
        name: {
            "method": name,
            "lock_sha256": sha(LOCK),
            "shards": {},
            "calibration_tokens": lock["construction_tokens"],
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
        }
        for name in arms
    }
    for name in arms:
        folder = ART / name
        folder.mkdir(exist_ok=True, parents=True)
        if (folder / "fusion.json").exists():
            raise FileExistsError(folder)
    measures = {}
    for shard in sorted(set(a.mapping.values())):
        weights = {name: {} for name in arms}
        with safe_open(a.path / shard, framework="pt", device="cpu") as handle:
            keys = handle.keys()
            for key in keys:
                original = handle.get_tensor(key)
                if not key.endswith(".self_attn.o_proj.weight"):
                    for name in arms:
                        weights[name][key] = original
                    continue
                layer = int(key.split(".")[2])
                hidden = {name: value[layer].float().to(device) for name, value in states.items()}
                base = original.to(device)
                diff = b.tensor(key, device).float() - base.float()
                p, u, dp, du, scale = protective_directions(cfg, hidden, diff)
                measures[str(layer)] = {
                    "matched_unprotected_scale": scale,
                    "fp32_equal_norm_energy": float(dp.square().sum()),
                }
                for name, basis, mapped in zip(arms, (p, u), (dp, du), strict=True):
                    updated = (base.float() + mapped @ basis.T).to(base.dtype)
                    weights[name][key] = updated.cpu()
                    measures[str(layer)][name] = physical_outputs(cfg, base, updated, diff, hidden)
            for name in arms:
                _serialize(ART / name, shard, weights[name], records[name])
                print(name, "saved", shard, flush=True)
    if len(measures) != 32:
        raise ValueError("not all 32 attention output projections were mapped")
    write_json(GEOMETRY, {"lock_sha256": sha(LOCK), "per_layer": measures})
    home = ROOT / "manifests"
    home.mkdir(exist_ok=True, parents=True)
    for name in arms:
        if records[name]["index"]["metadata"]["total_parameters"] != 7_298_011_136:
            raise ValueError("shape changed")
        finalize(name, a, ART / name, {"results": str(home)}, records[name])
        print(name, "sealed", sha(ART / name / "fusion.json"), flush=True)


def model_path(cfg, name):
    if name in cfg["sources"]:
        path = sources.MODELS / name
        receipt = path / "source.json"
        verify(receipt, cfg["sources"][name])
    else:
        path = ART / name
        receipt = path / "fusion.json"
        verify(LOCK, read_json(receipt)["lock_sha256"])
    return path, receipt


@torch.inference_mode()
def evaluate(cfg, name, device):
    lock = lock_protocol(cfg)
    path, receipt = model_path(cfg, name)
    model = load_model(path, device)
    if sum(t.numel() for t in model.parameters()) != 7_298_011_136:
        raise ValueError("different model parameter identity")
    gen = read_json(sources.baseline.GENERATION)
    tok = Tokenizer.from_file(gen["tokenizer"])
    for split, held in lock["evaluation"].items():
        output = ROOT / f"{name}_{split}.json"
        if output.exists():
            raise FileExistsError(output)
        inp = sorted(((v["row"], v["ids"], v["budget"]) for v in held), key=lambda x: len(x[1]))
        with decoder_layer_rope():
            engine = Decoder(model, batch=cfg["batch"], context=lock["cache_length"])
            preflight = engine.verify(inp[0][1][:40])
            result = [
                {
                    "id": row["id"],
                    "task": row["task"],
                    "text": text,
                    "tokens": count,
                    "finish": end,
                    **score(row, text),
                }
                for row, text, count, end in engine.generate(inp, lock["stop_ids"], tok, early_stop)
            ]
        if len(result) != len(inp):
            raise ValueError(f"missing registered outputs for {name} {split}")
        ROOT.mkdir(exist_ok=True, parents=True)
        write_json(
            output,
            {
                "model_manifest_sha256": sha(receipt),
                "protocol_sha256": sha(LOCK),
                "verification": preflight,
                "name": name,
                "split": split,
                "rows": result,
            },
        )
        print(
            name,
            split,
            {t: sum(r["correct"] for r in result if r["task"] == t) for t in ("gsm_diag", "mbpp_diag")},
            flush=True,
        )
        del engine
        gc.collect()
        torch.cuda.empty_cache()


def report(cfg):
    lock = lock_protocol(cfg)
    models = (*cfg["sources"], cfg["protected"], cfg["control"])
    results = {}
    for split, cohort in lock["evaluation"].items():
        outputs = {}
        receipts = {}
        for name in models:
            path = ROOT / f"{name}_{split}.json"
            artifact = read_json(path)
            verify(LOCK, artifact["protocol_sha256"])
            verify(model_path(cfg, name)[1], artifact["model_manifest_sha256"])
            outputs[name] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in artifact["rows"]}
            receipts[name] = sha(path)
        stats = {}
        for task, metrics in (
            ("gsm_diag", ("numeric_fallback", "completed_numeric", "strict_marked")),
            ("mbpp_diag", ("executed",)),
        ):
            ids = [r["row"]["id"] for r in cohort if r["row"]["task"] == task]
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            idx = rng.integers(0, len(ids), size=(cfg["bootstrap_reps"], len(ids)))
            stats[task] = {}
            for metric in metrics:
                values = {name: [sources.passed(outputs[name][i], metric) for i in ids] for name in models}
                primary = values[cfg["protected"]]
                stats[task][metric] = {
                    "counts": {name: sum(v) for name, v in values.items()},
                    "candidate_vs_code": diagnostic.paired(primary, values["olmo-code"], idx),
                    "candidate_vs_control": diagnostic.paired(primary, values[cfg["control"]], idx),
                }
        results[split] = {"metrics": stats, "model_output_sha256": receipts, "rows": outputs}
    write_json(
        SCORES, {"lock_sha256": sha(LOCK), "matches_original_formal_gate": False, "evaluation": results}
    )
    print({k: v["metrics"] for k, v in results.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "evaluate", "report"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        plan = lock_protocol(cfg)
        print(
            "frozen",
            sha(LOCK),
            "fit tokens",
            plan["construction_tokens"],
            "counts",
            {k: len(v) for k, v in plan["evaluation"].items()},
            flush=True,
        )
    elif args.action == "construct":
        construct(cfg, args.device)
    elif args.action == "evaluate" and args.name:
        evaluate(cfg, args.name, args.device)
    elif args.action == "report":
        report(cfg)
    else:
        parser.error("evaluate requires a frozen model name")


if __name__ == "__main__":
    main()
