"""Score the three frozen topology transfers on full GSM8K and HumanEval."""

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
from scripts import eval_rebalanced_fusion_formal as original
from scripts import transfer_olmo31_ffn128_topology as transfer
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.report_math_code_channel_formal import paired

REPORT = transfer.REPORT / "formal"
LOCK = REPORT / "protocol.json"
RUN = transfer.WORK / "formal"
MODEL_ROLES = tuple(transfer.OPTIONS)


def prompt_batches(common, expected):
    settings = common["config"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    sequence = hashlib.sha256()
    items = []
    for task in FORMAL:
        cases = load_rows(task)
        if [r["id"] for r in cases] != expected[task]:
            raise ValueError(f"The original prompt order changed for {task}")
        group = []
        for row in cases:
            text, limit = prompt(row, settings)
            ids = tok.encode(text, add_special_tokens=False).ids
            sequence.update(json.dumps((task, row["id"], ids, limit)).encode())
            group.append((row, ids, limit, text))
        items.extend(sorted(group, key=lambda item: len(item[1])))
    return tok, sequence.hexdigest(), items


def freeze():
    topology = transfer.freeze()
    official = read_json(original.REFERENCE)
    settings = official["common_settings"]
    paths = {"math": original.cached_paths(official)["math"],
             "code31": transfer.revision.OUTPUTS / transfer.revision.CODE,
             "fused31": transfer.revision.OUTPUTS / transfer.revision.STUDENT}
    references = {}
    for name, folder in paths.items():
        raw = folder / "formal.jsonl"
        verify(raw, read_json(folder / "formal.done.json")["sha256"])
        cfg = read_json(folder / "formal.config.json")
        if {k: v for k, v in cfg.items() if k not in ("name", "model_hash")} != settings:
            raise ValueError(f"The official control {name} uses different settings")
        references[name] = {str(folder / file): sha(folder / file)
                            for file in ("formal.jsonl", "formal.done.json", "formal.config.json")}
    verify(settings["config"]["tokenizer"], settings["tokenizer_hash"])
    files = Path("data/diagnostics/manifest.json")
    verify(files, settings["input_hash"])
    for task in FORMAL:
        filename = f"{task}.jsonl"
        verify(files.parent / filename, read_json(files)[filename])
    for filename, digest in settings["scorer_hashes"].items():
        verify(Path("src/drydistill") / filename, digest)
    _, identity, cases = prompt_batches(settings, official["expected_ids"])
    if identity != official["prompt_token_sequences_sha256"]:
        raise ValueError("The original token and prompt-limit stream changed")
    candidates = {}
    for role in MODEL_ROLES:
        manifest = transfer.receipt(role)
        details = read_json(manifest)
        verify(transfer.LOCK, details["protocol_sha256"])
        folder = transfer.ART / role
        verify(folder / "tokenizer.json", details["tokenizer_sha256"])
        native = Tokenizer.from_file(str(folder / "tokenizer.json"))
        if any(ids != native.encode(text, add_special_tokens=False).ids for _, ids, _, text in cases):
            raise ValueError(f"{role} changes an original input token")
        candidates[role] = {"receipt_sha256": sha(manifest), "weights_sha256": details["weight_sha256"],
                            "config_sha256": details["config_sha256"]}
    lock = {"sources": {str(p): sha(p) for p in (Path(__file__), original.REFERENCE, transfer.LOCK,
                                                Path("src/drydistill/olmo_rope.py"))},
            "controls": references, "candidates": candidates, "parameters": topology["expected_parameters"],
            "settings": settings, "expected_ids": official["expected_ids"], "prompt_sha256": identity,
            "bootstrap": [official["bootstrap_reps"], official["bootstrap_seed"]],
            "scope": "Test all three pre-existing variants after the reused 160-question diagnostic. "
                     "Retain original complete benchmark and checkpoint budgets."}
    return transfer.budget.energy.previous.seal(LOCK, lock)


@torch.inference_mode()
def run(role, device):
    locked = freeze()
    output = RUN / f"{role}.json"
    if output.exists():
        verify(LOCK, read_json(output)["protocol_sha256"])
        return
    folder = transfer.ART / role
    proof = locked["candidates"][role]
    verify(folder / "model.safetensors", proof["weights_sha256"])
    verify(folder / "config.json", proof["config_sha256"])
    tok, _, cases = prompt_batches(locked["settings"], locked["expected_ids"])
    settings = locked["settings"]["config"]
    torch.cuda.set_device(device)
    torch.manual_seed(settings["seed"])
    model = load_checkpoint(folder, device)
    if sum(p.numel() for p in model.parameters()) != locked["parameters"]:
        raise ValueError("The student load does not match its physical export")
    witness = transfer.budget.energy.engine.WitnessTokenizer(tok)
    items = [(row, ids, limit) for row, ids, limit, _ in cases]
    started = monotonic()
    with decoder_layer_rope(), ThreadPoolExecutor(max_workers=4) as judges:
        decoder = Decoder(model, batch=locked["settings"]["batch"], context=settings["cache_length"])
        check = decoder.verify(items[0][1][:40])
        print(role, "ready", len(items), check, flush=True)
        pending = []
        for index, (row, text, count, finish) in enumerate(
            decoder.generate(items, settings["stops"], witness, early_stop), 1
        ):
            generated = list(witness.ids)
            if len(generated) != count or tok.decode(generated, skip_special_tokens=False) != text:
                raise ValueError("The decoded output differs from the exact emitted IDs")
            pending.append(({"id": row["id"], "task": row["task"], "text": text, "generated": generated,
                             "finish": finish, "total_new": count}, judges.submit(score, row, text)))
            if index % 100 == 0:
                print(role, index, round(monotonic() - started, 1), flush=True)
        rows = [row | result.result() for row, result in pending]
    if {r["id"] for r in rows} != {r["id"] for r, _, _ in items} or len(rows) != len(items):
        raise ValueError("Incomplete or duplicated formal prompts")
    RUN.mkdir(parents=True, exist_ok=True)
    write_json(output, {"protocol_sha256": sha(LOCK), "checkpoint_sha256": proof["receipt_sha256"],
                        "rows": rows, "verification": check, "seconds": monotonic() - started})
    print(role, "done", len(rows), sha(output), flush=True)


def report():
    locked = freeze()
    controls = {}
    for role, sources in locked["controls"].items():
        for file, digest in sources.items():
            verify(Path(file), digest)
        raw = next(Path(file) for file in sources if file.endswith("formal.jsonl"))
        controls[role] = [json.loads(line) for line in raw.read_text().splitlines()]
    students, evidence = {}, {}
    for role in MODEL_ROLES:
        path = RUN / f"{role}.json"
        run_data = read_json(path)
        verify(LOCK, run_data["protocol_sha256"])
        verify(transfer.receipt(role), run_data["checkpoint_sha256"])
        students[role] = run_data["rows"]
        evidence[role] = {"rows_sha256": sha(path), "verification": run_data["verification"]}
    ids = locked["expected_ids"]
    expected = {(task, i) for task in FORMAL for i in ids[task]}
    roles = list(controls) + list(students)
    indexed = [{(r["task"], r["id"]): r for r in rows} for rows in (controls | students).values()]
    if any(set(rows) != expected for rows in indexed):
        raise ValueError("Paired candidate and control questions differ")
    math = [[r["gsm8k", i] for i in ids["gsm8k"]] for r in indexed]
    raw = np.asarray([[q["correct"] for q in rows] for rows in math], dtype=float)
    complete = np.asarray([[q["correct"] and q["finish"] != "length" for q in rows] for rows in math], dtype=float)
    code = np.asarray([[r["humaneval", i]["correct"] for i in ids["humaneval"]] for r in indexed], dtype=float)
    counts = {name: dict(zip(roles, map(int, arr.sum(1)), strict=True))
              for name, arr in (("raw", raw), ("complete", complete), ("code", code))}
    comparisons = {}
    for metric, math_scores in (("raw", raw), ("complete", complete)):
        means, trials = bootstrap({"math": math_scores, "code": code}, *locked["bootstrap"])
        comparisons[metric] = {}
        for role in students:
            i = roles.index(role)
            comparisons[metric][role] = {
                other: {k: paired(v[i] - v[j], trials[k][i] - trials[k][j]) for k, v in means.items()}
                for j, other in enumerate(roles) if role != other
            }
            if role == "fused31_transfer":
                strong = [roles.index("code31"), roles.index("math")]
                comparisons[metric][role]["strongest_constituent"] = {
                    k: paired(v[i] - v[strong].max(), trials[k][i] - trials[k][strong].max(axis=0))
                    for k, v in means.items()
                }
    write_json(REPORT / "scores.json", {"protocol_sha256": sha(LOCK), "counts": counts,
                                        "comparisons": comparisons, "students": evidence})
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "report", *MODEL_ROLES))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "report":
        report()
    else:
        run(args.action, args.device)
