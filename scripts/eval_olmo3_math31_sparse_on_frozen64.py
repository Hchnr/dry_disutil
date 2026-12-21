"""Compare four fixed Math3.1 checkpoints on the unmodified MATH-64 fixture."""

import argparse
from collections import Counter
from itertools import combinations
import fcntl
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_kl_budget_fresh_holdout as cohort
from scripts import eval_olmo3_math31_sparse_updates as trained
from scripts.ifeval_run import sha, verify, write_json


base, held = cohort.base, cohort.held
REPORT = trained.REPORT / "frozen_public_math64"
WORK = trained.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROLES = ("update_magnitude", "base_magnitude", "uniform", "full_math31")
GPUS = {"update_magnitude": 4, "base_magnitude": 0, "uniform": 1, "full_math31": 7}
PARAMETERS = 7_298_011_136
RETAINED = 604_142_015
DRAWS = 20_000
SEED = 202612207214
PAIRS = (("update_magnitude", "uniform"),
         *(pair for pair in combinations(ROLES, 2) if pair != ("update_magnitude", "uniform")))


def cases(plan):
    verify(cohort.CASES, plan["case_sha256"])
    rows = base.read(cohort.CASES)["math"]
    if len(rows) != 64 or cohort.apps.serial_hash([r["id"] for r in rows]) != plan["ordered_ids_sha256"]:
        raise ValueError("Cached case membership or order differs from the original untouched 64")
    return rows


def aliases(rows):
    text = {v for r in rows for v in cohort.apps.aliases(r["question"]) if len(v) >= 6}
    return set(r["id"] for r in rows), text, {cohort.apps.shape(w) for w in text}, set().union(
        *(cohort.apps.grams(w) for w in text))


def freeze():
    if LOCK.exists():
        plan = base.read(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    original = cohort.freeze()
    source = trained.freeze()
    if source["parameters"] != PARAMETERS or original["batch"] != 8 or original["caps"]["math"] != 2048 or original["graph"]:
        raise ValueError("Original equal-budget native protocol changed")
    support = trained.REPORT / "support.json"
    details = base.read(support)
    verify(trained.LOCK, details["protocol_sha256"])
    stats = list(details["by_tensor"].values())
    if len(stats) != 224 or sum(r["retained"] for r in stats) != RETAINED:
        raise ValueError("Wrong sparse support count or projection count")
    energy = sum(r["energy"] for r in stats)
    models = {"full_math31": source["models"]["math31"]}
    files = [Path(__file__), Path(cohort.__file__), Path(trained.__file__),
             Path(held.original_loader.native.__file__), Path(base.scoring.__file__), Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/olmo_rope.py"), cohort.LOCK, cohort.CASES, trained.LOCK, support, base.LOCK]
    for role in trained.ROLES:
        receipt = trained.REPORT / f"{role}.json"
        r = base.read(receipt)
        verify(trained.LOCK, r["protocol_sha256"])
        verify(support, r["support_sha256"])
        if r["parameters"] != PARAMETERS or any(r[k] != 0 for k in ("new_text_tokens", "gradient_updates", "calibration_forwards")):
            raise ValueError("The sparse weight package is not the prescribed zero-calibration same-size arm")
        models[role] = {k: r[k] for k in ("path", "shards")} | {"receipt": str(receipt)}
        files.append(receipt)
    if {role: held.physical_parameters(m, False) for role, m in models.items()} != dict.fromkeys(ROLES, PARAMETERS):
        raise ValueError("Stored BF16 counts differ from the full parameter count")
    tokenizers = [Path(m["path"]) / "tokenizer.json" for m in models.values()]
    if len({sha(p) for p in tokenizers}) != 1:
        raise ValueError("The four Math3.1 arms must use byte-identical native tokenizers")
    if len({sha(Path(m["path"]) / "config.json") for m in models.values()}) != 1:
        raise ValueError("The four Math3.1 arms must use byte-identical native model geometry")
    for m in models.values():
        files.extend(Path(m["path"]) / f for f in ("config.json", "tokenizer.json", "model.safetensors.index.json"))
    tok = Tokenizer.from_file(str(tokenizers[0]))
    verify(cohort.CASES, original["case_sha256"])
    registered = base.read(cohort.CASES)["math"]
    if len({r["id"] for r in registered}) != 64 or len({tuple(r["input_ids"]) for r in registered}) != 64:
        raise ValueError("Wrong size or duplicate IDs/prompts in the original fixture")
    if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in registered):
        raise ValueError("The native Math3.1 tokenizer does not preserve the exact archived prompt IDs")
    source_tok = Tokenizer.from_file(str(Path(original["models"]["interp75"]["path"]) / "tokenizer.json"))
    if any(tok.id_to_token(i) != source_tok.id_to_token(i) for i in original["stops"]):
        raise ValueError("Different stop-token identity")
    for key, hash_key in (("id", "ids_sha256"), ("input_ids", "input_ids_sha256")):
        if cohort.apps.serial_hash([r[key] for r in registered]) != original[hash_key]["math"]:
            raise ValueError("Original math case order or prompt digest was modified")
    previous = base.read(base.LOCK)["rows"]["math"]
    overlap = {key: len(a & b) for key, a, b in zip(("id", "normalized", "digit_masked", "eight_gram"),
                                                   aliases(registered), aliases(previous), strict=True)}
    if any(overlap.values()):
        raise ValueError("Sparse update development math intersects the fixed public MATH fixture")
    plan = {
        "pins": {str(p): sha(p) for p in sorted(set(files))}, "case_sha256": original["case_sha256"],
        "ordered_ids_sha256": original["ids_sha256"]["math"], "ordered_input_ids_sha256": original["input_ids_sha256"]["math"],
        "case_ids": [q["id"] for q in registered], "n": 64, "models": models,
        "parameters_each": PARAMETERS, "selected_trunk_updates_each_sparse_arm": RETAINED,
        "projection_matrices": len(stats), "changed_trunk_coordinates_full_math31": sum(r["updated"] for r in stats),
        "sparse_update_energy_fraction": {r: sum(x["kept"][r] for x in stats) / energy for r in trained.ROLES},
        "sparse_construction_text_tokens": 0, "sparse_construction_calibration_forwards": 0,
        "sparse_construction_gradient_updates": 0, "development_math_overlap": overlap, "development_n": len(previous),
        "original_public_math64_scope": "These 64 official test questions were previously evaluated with another model family. "
                                        "The frozen sparse update maps preexist every score from these four roles here, had no input-text construction, "
                                        "and originally ran on 16 separate development prompts. Do not choose, edit, or remove questions.",
        "cap": original["caps"]["math"], "context": original["context"]["math"], "batch": original["batch"],
        "stops": original["stops"], "graph": False, "gpus": GPUS, "math_revision": original["public_revision"],
        "math_strata": original["math_strata"],
        "native_tokenizer_sha256": sha(tokenizers[0]),
        "prior_family_tokenizer_sha256": sha(Path(original["models"]["interp75"]["path"]) / "tokenizer.json"),
        "output_decoding": "Same native Math3.1 tokenizer for all four arms, as in the 16-item source evaluation. "
                           "The separately archived KL model family can label reserved output IDs differently. "
                           "Only its frozen prompt input IDs are inherited, not its output strings or scores.",
        "decoder": "Original native BF16 Flash KV Decoder, split local/full RoPE, eager, same cap and fixed testcase order",
        "primary_pairs": [list(a) for a in PAIRS],
        "inference": {"seed": SEED, "draws": DRAWS, "interval": "predeclared paired item bootstrap percentile 95 percent",
                      "primary": "strict exact rational and natural EOS, absolute update minus fixed uniform",
                      "secondary": "remaining pairwise strict, raw exact, and EOS; report every interval without selection"},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def evaluate(plan, role):
    raw = WORK / f"{role}_math.json"
    receipt = REPORT / f"{role}_math_completion.json"
    if receipt.exists():
        r = base.read(receipt)
        verify(LOCK, r["protocol_sha256"])
        verify(raw, r["raw_sha256"])
        return
    device = torch.device(f"cuda:{plan['gpus'][role]}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    model, _ = held.original_loader.native.load_model(plan["models"][role], device)
    if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != plan["parameters_each"]:
        raise ValueError("Arm loaded a different physical BF16 package")
    path = Path(plan["models"][role]["path"])
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    rows = cases(plan)
    queue = [(q, q["input_ids"], plan["cap"]) for q in rows]
    witness = base.common.WitnessTokenizer(tok)
    start = monotonic()
    results = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"], graph=False)
        preflight = decoder.verify(queue[0][1])
        print("running", role, len(rows), preflight, flush=True)
        for q, text, n, finish in decoder.generate(queue, plan["stops"], witness, lambda *_: False):
            tokens = list(witness.ids)
            if len(tokens) != n or tok.decode(tokens, skip_special_tokens=False) != text:
                raise ValueError(f"Native token witness changed for {q['id']}")
            if finish not in {"eos", "length"} or (finish == "length" and n != plan["cap"]):
                raise ValueError(f"Invalid stop reason for {q['id']}")
            correct, value = base.score("math", q, text)
            results.append({"id": q["id"], "tokens": tokens, "score": value, "finish": finish,
                            "strict": correct and finish == "eos", "correct": correct})
            if len(results) % 16 == 0:
                print("progress", role, len(results), round(monotonic() - start, 1), flush=True)
    if sorted(q["id"] for q in results) != sorted(plan["case_ids"]):
        raise ValueError("Wrong case coverage in authentic greedy generation")
    cohort.reserved.write_private(raw, {"protocol_sha256": sha(LOCK), "role": role, "domain": "math",
                                        "preflight": preflight, "rows": results})
    write_json(receipt, {"protocol_sha256": sha(LOCK), "role": role, "domain": "math", "n": len(results),
                         "raw_path": str(raw), "raw_sha256": sha(raw), "parameters": plan["parameters_each"]})
    print("complete", role, sha(raw), round(monotonic() - start, 2), flush=True)


def summarize(plan):
    rows = cases(plan)
    ids = [q["id"] for q in rows]
    all_outputs, receipts = {}, {}
    for role in ROLES:
        rec = base.read(REPORT / f"{role}_math_completion.json")
        verify(LOCK, rec["protocol_sha256"])
        raw = Path(rec["raw_path"])
        verify(raw, rec["raw_sha256"])
        data = base.read(raw)
        verify(LOCK, data["protocol_sha256"])
        index = {r["id"]: r for r in data["rows"]}
        if data["role"] != role or len(data["rows"]) != len(ids) or set(index) != set(ids):
            raise ValueError("Wrong native raw case coverage")
        all_outputs[role] = [index[k] for k in ids]
        receipts[role] = rec
    draws = np.random.default_rng(SEED).integers(0, len(ids), (DRAWS, len(ids)))
    facts = {r: {
        "strict": np.array([q["strict"] for q in outputs], dtype=np.int8),
        "correct": np.array([q["correct"] for q in outputs], dtype=np.int8),
        "eos": np.array([q["finish"] == "eos" for q in outputs], dtype=np.int8),
    } for r, outputs in all_outputs.items()}
    per_role = {r: {k: int(v.sum()) for k, v in detail.items()} |
                {"n": len(ids), "capped": sum(t["finish"] == "length" for t in all_outputs[r]),
                 "capped_correct": sum(t["finish"] == "length" and t["correct"] for t in all_outputs[r]),
                 "median_new_tokens": float(np.median([len(q["tokens"]) for q in all_outputs[r]])),
                 "strict_by_subject": {sub: sum(int(c["subject"] == sub and t["strict"])
                                                for c, t in zip(rows, all_outputs[r], strict=True))
                                       for sub in sorted({q["subject"] for q in rows})}}
                for r, detail in facts.items()}
    contrasts = {}
    for r, other in PAIRS:
        out = {}
        for metric in facts[r]:
            delta = facts[r][metric] - facts[other][metric]
            out[metric] = held.interval(delta, draws)
            out[metric]["wins"] = [i for i, v in zip(ids, delta, strict=True) if v == 1]
            out[metric]["losses"] = [i for i, v in zip(ids, delta, strict=True) if v == -1]
        contrasts[f"{r}_minus_{other}"] = out
    output = REPORT / "paired.json"
    write_json(output, {"protocol_sha256": sha(LOCK), "raw_receipts": receipts, "per_role": per_role, "comparisons": contrasts})
    print(output, sha(output), per_role, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *ROLES, "summarize"))
    opts = cli.parse_args()
    plan = freeze()
    print("frozen", sha(LOCK), plan["n"], flush=True)
    if opts.role in ROLES:
        with (base.WORK.parent / f"cuda{GPUS[opts.role]}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            evaluate(plan, opts.role)
    elif opts.role == "summarize":
        summarize(plan)
