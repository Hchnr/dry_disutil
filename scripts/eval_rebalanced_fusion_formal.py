"""Run one frozen rebalanced student on the original full math and code protocol."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from compression_nll import load_checkpoint
from tokenizers import Tokenizer

from drydistill.generation import FORMAL, early_stop, load_rows, prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import rebalance_fused_qk_ffn as budget
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

REPORT = budget.REPORT / "formal"
LOCK = REPORT / "protocol.json"
RUN = budget.WORK / "formal_ffn128.json"
REFERENCE = REPORTS / "math_delta_path_formal_lock.json"
MODEL = "ffn128"
TARGET = budget.ART / MODEL


def cached_paths(original):
    return {
        "code": Path(original["code_layered_formal_cache"]),
        "math": Path(original["math_layered_formal_cache"]),
        "dense": Path("results/ifeval_fusion/math_delta_path/formal_diagnostic/results/generation/directional"),
        "code31": Path("results/ifeval_fusion/math_delta_path/code31_transfer/results/generation/olmo-code31"),
    }


def freeze():
    budget.freeze()
    base = read_json(REFERENCE)
    cfg = base["common_settings"]
    witness = {}
    for role, folder in cached_paths(base).items():
        receipt = read_json(folder / "formal.done.json")
        verify(folder / "formal.jsonl", receipt["sha256"])
        settings = read_json(folder / "formal.config.json")
        if {k: v for k, v in settings.items() if k not in ("name", "model_hash")} != cfg:
            raise ValueError(f"Different formal protocol for {role}")
        witness[role] = {str(folder / name): sha(folder / name)
                         for name in ("formal.jsonl", "formal.config.json", "formal.done.json")}
    verify(cfg["config"]["tokenizer"], cfg["tokenizer_hash"])
    for name, digest in cfg["scorer_hashes"].items():
        verify(Path("src/drydistill") / name, digest)
    manifest = Path("data/diagnostics/manifest.json")
    verify(manifest, cfg["input_hash"])
    tokenizer = Tokenizer.from_file(cfg["config"]["tokenizer"])
    student = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
    sequence = hashlib.sha256()
    for task in FORMAL:
        filename = f"{task}.jsonl"
        verify(manifest.parent / filename, read_json(manifest)[filename])
        cases = load_rows(task)
        if [r["id"] for r in cases] != base["expected_ids"][task]:
            raise ValueError(f"Fixed formal IDs changed: {task}")
        for row in cases:
            text, max_new = prompt(row, cfg["config"])
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if ids != student.encode(text, add_special_tokens=False).ids:
                raise ValueError("Rebalanced student tokenizer changes a formal prompt")
            sequence.update(json.dumps((task, row["id"], ids, max_new)).encode())
    if sequence.hexdigest() != base["prompt_token_sequences_sha256"]:
        raise ValueError("Raw prompt ID sequence differs from the original")
    sources = (Path(__file__), REFERENCE, budget.LOCK, budget.REPORT / "reserve_scores.json",
               budget.REPORT / f"{MODEL}.json", Path("src/drydistill/olmo_rope.py"))
    locked = {"sources": {str(p): sha(p) for p in sources}, "reference_outputs": witness,
              "common": cfg, "expected_ids": base["expected_ids"],
              "student_params": budget.energy.previous.COUNT,
              "prompt_token_sequences_sha256": sequence.hexdigest(), "student": MODEL,
              "selection": "Both budget allocations predated development scores. Select ffn128 for one formal "
                           "diagnostic, based on better raw math/execution macro than ffn256 in the earlier reserve. "
                           "The original formal outputs were not read to choose this allocation.",
              "primary": "Raw original GSM8K number extraction and HumanEval execution, equally weighted. "
                         "Constituent teacher comparison per paired draw. Dense fusion and Code 3.1 are separate."}
    return budget.energy.previous.seal(LOCK, locked)


@torch.inference_mode()
def run(device):
    plan = freeze()
    if RUN.exists():
        verify(LOCK, read_json(RUN)["protocol_sha256"])
        return
    info = read_json(budget.REPORT / f"{MODEL}.json")
    verify(TARGET / "model.safetensors", info["weight_sha256"])
    verify(TARGET / "config.json", info["config_sha256"])
    cfg = plan["common"]["config"]
    torch.cuda.set_device(device)
    torch.manual_seed(cfg["seed"])
    tok = Tokenizer.from_file(cfg["tokenizer"])
    witness = budget.energy.engine.WitnessTokenizer(tok)
    items = []
    for task in FORMAL:
        case = []
        for row in load_rows(task):
            text, limit = prompt(row, cfg)
            case.append((row, tok.encode(text, add_special_tokens=False).ids, limit))
        items.extend(sorted(case, key=lambda r: len(r[1])))
    model = load_checkpoint(TARGET, device)
    if sum(p.numel() for p in model.parameters()) != plan["student_params"]:
        raise ValueError("The frozen full-evaluation student has the wrong parameter count")
    start = monotonic()
    results = []
    with decoder_layer_rope():
        dec = Decoder(model, batch=plan["common"]["batch"], context=cfg["cache_length"])
        preflight = dec.verify(items[0][1][:40])
        print("formal ready", len(items), preflight, flush=True)
        with ThreadPoolExecutor(max_workers=4) as judges:
            for n, (row, text, emitted, finish) in enumerate(dec.generate(items, cfg["stops"], witness, early_stop), 1):
                exact = list(witness.ids)
                if len(exact) != emitted or tok.decode(exact, skip_special_tokens=False) != text:
                    raise ValueError("Decoder emitted different tokens from the recorded continuation")
                result = {"id": row["id"], "task": row["task"], "text": text,
                          "generated": exact, "total_new": emitted, "finish": finish}
                results.append((result, judges.submit(score, row, text)))
                if n % 100 == 0:
                    print(n, len(items), round(monotonic() - start, 1), flush=True)
            rows = [result | future.result() for result, future in results]
    if len(rows) != len(items) or {q["id"] for q in rows} != {q["id"] for q, _, _ in items}:
        raise ValueError("Formal generation is incomplete")
    RUN.parent.mkdir(parents=True, exist_ok=True)
    write_json(RUN, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": sha(budget.REPORT / f"{MODEL}.json"),
                     "preflight": preflight, "duration_seconds": monotonic()-start, "rows": rows})
    print("formal done", sha(RUN), len(rows), flush=True)


def report():
    plan = freeze()
    base = read_json(REFERENCE)
    new = read_json(RUN)
    verify(LOCK, new["protocol_sha256"])
    verify(budget.REPORT / f"{MODEL}.json", new["checkpoint_sha256"])
    roles = ("code", "math", "dense", "code31", MODEL)
    table = []
    for role in roles:
        if role == MODEL:
            rows = new["rows"]
        else:
            for path, digest in plan["reference_outputs"][role].items():
                verify(Path(path), digest)
            cached = cached_paths(base)[role] / "formal.jsonl"
            rows = [json.loads(line) for line in cached.read_text().splitlines()]
        by_id = {(r["task"], r["id"]): r for r in rows}
        expected = {(t, i) for t, keys in plan["expected_ids"].items() for i in keys}
        if len(rows) != len(expected) or set(by_id) != expected:
            raise ValueError(f"Expected exact formal IDs for {role}")
        table.append(by_id)
    m, c = (plan["expected_ids"][task] for task in FORMAL)
    math = np.array([[t["gsm8k", i]["correct"] for i in m] for t in table], dtype=float)
    complete = np.array([[t["gsm8k", i]["correct"] and t["gsm8k", i]["finish"] != "length"
                          for i in m] for t in table], dtype=float)
    code = np.array([[t["humaneval", i]["correct"] for i in c] for t in table], dtype=float)
    result = {"protocol_sha256": sha(LOCK), "student_raw_sha256": sha(RUN), "preflight": new["preflight"],
              "counts": {n: dict(zip(roles, map(int, v.sum(1)), strict=True))
                         for n, v in (("raw", math), ("complete", complete), ("code", code))},
              "paired": {}}
    for name, x in (("raw", math), ("complete", complete)):
        means, trials = bootstrap({"math": x, "code": code}, base["bootstrap_reps"], base["bootstrap_seed"])
        result["paired"][name] = {
            r: {k: paired(v[-1] - v[i], trials[k][-1] - trials[k][i]) for k, v in means.items()}
            for i, r in enumerate(roles[:-1])
        }
        result["paired"][name]["strongest_constituent"] = {
            k: paired(v[-1] - max(v[:2]), trials[k][-1] - trials[k][:2].max(axis=0))
            for k, v in means.items()
        }
    write_json(REPORT / "scores.json", result)
    print(result["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "run":
        run(args.device)
    else:
        report()
