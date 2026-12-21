"""Audit executable continuations after forcing only the public Python function signature."""

import argparse
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import early_stop, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import math_anchored_residual_map as experiment
from scripts import math_code_revision as sources
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

STEM = "math_anchored_function_entry"
LOCK = REPORTS / f"{STEM}_lock.json"
SCORES = REPORTS / f"{STEM}_scores.json"
ROOT = experiment.ROOT / "forced_signature"
SIGNATURE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*\((?:[a-zA-Z_][a-zA-Z0-9_]*(?:,\s*)?)*\))")
CODE_END = re.compile(r"\n(?:assert |# Example|if __name__|print\(|\x60\x60\x60)")


def model_path(cfg, name):
    path = sources.MODELS / name if name in cfg["sources"] else experiment.ART / name
    return path, path / ("source.json" if name in cfg["sources"] else "fusion.json")


def lock_protocol(cfg):
    base = experiment.lock_protocol(cfg)
    gen = read_json(sources.baseline.GENERATION)
    tk = Tokenizer.from_file(gen["tokenizer"])
    expected = {
        "source_lock_sha256": sha(experiment.LOCK),
        "script_sha256": sha(Path(__file__)),
        "context_limit": base["cache_length"],
        "stop_ids": base["stop_ids"],
        "batch": cfg["batch"],
        "method": "append only the public function signature; deduct those token IDs from the original continuation budget",
        "models_sha256": {
            name: sha(model_path(cfg, name)[1])
            for name in (*cfg["sources"], cfg["candidate"], cfg["control"])
        },
    }
    if LOCK.exists():
        old = read_json(LOCK)
        if any(old[k] != v for k, v in expected.items()):
            raise ValueError("the fixed signature replay was changed")
        return old
    rows = []
    for split, partition in base["evaluation"].items():
        for entry in partition:
            row = entry["row"]
            if row["task"] != "mbpp_diag":
                continue
            text = prompt(row, gen)[0]
            signature = SIGNATURE.search(row["question"])
            if signature is None:
                raise ValueError(f"missing a public plain signature for {row['id']}")
            name = signature[1].partition("(")[0]
            head = f"def {signature[1]}:\n"
            forced = tk.encode(head, add_special_tokens=False).ids
            if not forced or tk.decode(entry["ids"] + forced, skip_special_tokens=False) != text + head:
                raise ValueError(f"the exact original prompt boundary changed for {row['id']}")
            rows.append({**entry, "split": split, "name": name, "forced": head, "forced_ids": forced})
    if len(rows) != 12:
        raise ValueError("the frozen code audit requires exactly the original two groups of six")
    expected["rows"] = rows
    write_json(LOCK, expected)
    return expected


@torch.inference_mode()
def run(cfg, name, device):
    locked = lock_protocol(cfg)
    model_path_value, receipt = model_path(cfg, name)
    verify(receipt, locked["models_sha256"][name])
    model = load_model(model_path_value, device)
    if sum(weight.numel() for weight in model.parameters()) != experiment.PARAMS:
        raise ValueError("the model's parameter inventory changed")
    gen = read_json(sources.baseline.GENERATION)
    tok = Tokenizer.from_file(gen["tokenizer"])
    heads = {x["row"]["id"]: x["forced"] for x in locked["rows"]}
    seeded = {e["row"]["id"]: len(e["forced_ids"]) for e in locked["rows"]}
    results, checks = [], {}
    for split in ("development", "independent"):
        subset = [x for x in locked["rows"] if x["split"] == split]
        packets = sorted(
            ((e["row"], e["ids"] + e["forced_ids"], e["budget"] - len(e["forced_ids"])) for e in subset),
            key=lambda e: len(e[1]),
        )

        def stopping(row, tail):
            return early_stop(row, heads[row["id"]] + tail)

        with decoder_layer_rope():
            engine = Decoder(model, batch=locked["batch"], context=locked["context_limit"])
            checks[split] = engine.verify(packets[0][1][:40])
            for row, tail, n, finish in engine.generate(packets, locked["stop_ids"], tok, stopping):
                key = row["id"]
                complete = heads[key] + tail
                results.append(
                    {
                        "id": key,
                        "split": split,
                        "finish": finish,
                        "free_tokens": n,
                        "total_output_tokens": n + seeded[key],
                        "text": complete,
                        **score(row, complete),
                    }
                )
        del engine
    if len(results) != len(locked["rows"]):
        raise ValueError("the counterfactual archive is incomplete")
    ROOT.mkdir(parents=True, exist_ok=True)
    output = ROOT / f"{name}.json"
    if output.exists():
        raise FileExistsError(output)
    write_json(
        output,
        {"lock_sha256": sha(LOCK), "model_sha256": sha(receipt), "preflights": checks, "rows": results},
    )
    print(name, sum(r["correct"] for r in results), flush=True)


def report(cfg):
    locked = lock_protocol(cfg)
    verify(experiment.LOCK, locked["source_lock_sha256"])
    original = read_json(experiment.SCORES)
    if original["eligible_for_formal"]:
        raise ValueError("the source experiment no longer reflects the completed initial test")
    scores = {}
    for name, manifest in locked["models_sha256"].items():
        path = ROOT / f"{name}.json"
        replay = read_json(path)
        verify(LOCK, replay["lock_sha256"])
        verify(model_path(cfg, name)[1], manifest)
        if replay["model_sha256"] != manifest or not all(
            all(n["top1"]) for n in replay["preflights"].values()
        ):
            raise ValueError("wrong signature counterfactual protocol")
        forced = {row["id"]: row for row in replay["rows"]}
        if len(replay["rows"]) != len(forced) or {x["row"]["id"] for x in locked["rows"]} != set(forced):
            raise ValueError("wrong paired signature-replay IDs")
        pairs, free = {}, {}
        for split, e in original["evaluation"].items():
            free_path = experiment.ROOT / f"{name}_{split}.json"
            verify(free_path, e["receipts"][name])
            free.update({r["id"]: r for r in read_json(free_path)["rows"] if r["task"] == "mbpp_diag"})
        for e in locked["rows"]:
            key = e["row"]["id"]
            f, s = free[key], forced[key]
            pre = CODE_END.split(f["text"], maxsplit=1)[0]
            launched = re.search(rf"(?m)^\s*def\s+{re.escape(e['name'])}\s*\(", pre) is not None
            pairs[key] = {
                "split": e["split"],
                "free_def_before_truncation": launched,
                "free_correct": f["correct"],
                "forced_correct": s["correct"],
                "free_verdict": f["verdict"],
                "forced_verdict": s["verdict"],
                "free_tokens": f["tokens"],
                "forced_tokens_total": s["total_output_tokens"],
                "free_finish": f["finish"],
                "forced_finish": s["finish"],
            }
        scores[name] = {
            "forced_output_sha256": sha(path),
            "counts": {
                field: sum(r[field] for r in pairs.values())
                for field in ("free_def_before_truncation", "free_correct", "forced_correct")
            },
            "paired_cases": pairs,
        }
        print(name, scores[name]["counts"], flush=True)
    write_json(SCORES, {"lock_sha256": sha(LOCK), "analysis_only": True, "models": scores})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("freeze", "run", "report"))
    ap.add_argument("name", nargs="?")
    ap.add_argument("--device", default="cuda:6")
    args = ap.parse_args()
    cfg = read_json(experiment.PLAN)
    if args.action == "freeze":
        lock_protocol(cfg)
        print("signature replay locked", sha(LOCK), flush=True)
    elif args.action == "run":
        run(cfg, args.name, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
