"""Paired independent native evaluation of the fixed Q/K-restored weight package."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab
from scripts import eval_olmo3_attention_null_holdout as previous
from scripts import eval_olmo3_think_panel_students as original_loader
from scripts import olmo3_qk_restore_holdout_programs as author
from scripts.ifeval_run import sha, verify, write_json

base, reserved, apps, framing = previous.base, previous.reserved, previous.apps, previous.prior
REPORT = base.REPORT / "physical_compression_transfer_qk_restored_holdout"
WORK = base.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
SOURCE = base.REPORT / "physical_compression_transfer_qk_restored"
ROLES = ("restored", "interp75")
GPUS = {"restored": 4, "interp75": 7}
SUBJECTS = ("geometry", "intermediate_algebra", "prealgebra", "precalculus")
SIZES = {"math": 48, "code": 28}
CAPS = {"math": 2048, "code": 1536}
PARAMETERS = {"restored": 7_215_248_896, "interp75": 7_298_011_136}
SEED = 202612204809
DRAWS = 20_000


def order(kind, item):
    return hashlib.sha256(f"qk-restore-holdout-v1/{kind}/{item}".encode()).digest()


def quarantine():
    with patch.object(previous, "SUBJECTS", SUBJECTS):
        seen, shapes, grams, old_ids, history, direct, _ = previous.quarantine()
    newer = base.read(previous.LOCK)
    verify(previous.CASES, newer["case_sha256"])
    old_cases = base.read(previous.CASES)
    direct["attention_null_76"] = {
        "path": str(previous.CASES), "sha256": sha(previous.CASES),
        "counts": {k: len(rows) for k, rows in old_cases.items()},
    }
    closed_lock = base.REPORT / "closed_code_protocol.json"
    closed_rows = base.read(closed_lock)["rows"]
    direct["source_exposed_closed_code_16"] = {
        "path": str(closed_lock), "sha256": sha(closed_lock), "counts": {"code": len(closed_rows)},
    }
    for domain_rows in [*old_cases.values(), closed_rows]:
        for q in domain_rows:
            old_ids.add(q["id"])
            base.remember(q["question"], seen, shapes, grams)
    return seen, shapes, grams, old_ids, history, direct


def physical_parameters(model, compressed):
    path = Path(model["path"])
    count = 0
    for name in model["shards"]:
        with safe_open(path / name, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if compressed and name != "model.safetensors" and key == "parents":
                    if handle.get_slice(key).get_dtype() != "I32":
                        raise ValueError(f"Wrong parent ID storage type at {name}:{key}")
                    continue
                view = handle.get_slice(key)
                if view.get_dtype() != "BF16":
                    raise ValueError(f"Unexpected stored parameter dtype at {name}:{key}")
                count += math.prod(view.get_shape())
    return count


def freeze():
    if LOCK.exists():
        plan = base.read(LOCK)
        verify(CASES, plan["case_sha256"])
        for name, digest in plan["pins"].items():
            verify(Path(name), digest)
        return plan
    candidate_receipt = SOURCE / "restore_qk_physical.json"
    candidate = base.read(candidate_receipt)
    verify(SOURCE / "protocol.json", candidate["protocol_sha256"])
    parent_receipt = previous.PARENT
    parent = base.read(parent_receipt)
    candidate_dir = Path(candidate["path"])
    parent_dir = Path(parent["model"]["path"])
    restored_cfg, parent_cfg = (base.read(p / "config.json") for p in (candidate_dir, parent_dir))
    depth = parent_cfg["num_hidden_layers"]
    qk_names = {f"model.layers.{layer}.self_attn.{side}_{part}.weight" for layer in range(depth)
                for side in ("q", "k") for part in ("proj", "norm")}
    if candidate["fused_base"] != str(parent_dir) or set(candidate["restored_tensors"]) != qk_names:
        raise ValueError("The physical restoration does not identify the fixed parent and 128 Q/K tensors")
    if (any(restored_cfg[key] != [None] * depth for key in ("compact_query", "compact_key")) or
            {k: v for k, v in restored_cfg.items() if k not in {"compact_query", "compact_key", "intermediate_sizes"}}
            != parent_cfg):
        raise ValueError("The packages have different native model geometry beyond compressed FFN and full Q/K")
    models = {
        "restored": {"path": str(candidate_dir), "receipt": str(candidate_receipt),
                     "shards": {n: d for n, d in candidate["files"].items() if n.endswith(".safetensors")}},
        "interp75": parent["model"] | {"receipt": str(parent_receipt)},
    }
    if {"restored": candidate["parameters"], "interp75": parent["parameters"]} != PARAMETERS:
        raise ValueError("Unexpected source receipt parameter counts")
    if {r: physical_parameters(m, r == "restored") for r, m in models.items()} != PARAMETERS:
        raise ValueError("Header BF16 parameter counts differ from the registered budget")
    for name, digest in candidate["files"].items():
        if not name.endswith(".safetensors"):
            verify(candidate_dir / name, digest)
    if len({sha(p / "tokenizer.json") for p in (candidate_dir, parent_dir)}) != 1:
        raise ValueError("The two endpoints must use the same logical tokenizer")
    tok = Tokenizer.from_file(str(parent_dir / "tokenizer.json"))
    original = base.freeze()
    aliases = set(original["vocabulary_differences_from_math31"]["code31"])
    seen, shapes, grams, old_ids, historical, direct = quarantine()
    n_aliases = len(seen)
    with patch.multiple(previous, SUBJECTS=SUBJECTS, key=order, author=author, TARGET=SIZES):
        math_rows, sources = previous.pick_math(tok, seen, shapes, grams, old_ids)
        code_rows = previous.pick_code(seen, shapes, grams, old_ids)
    rows = {"math": math_rows, "code": code_rows}
    for domain, queue in rows.items():
        queue.sort(key=lambda q: order(f"runtime/{domain}", q["id"]))
        for q in queue:
            ids = tok.encode(q["prompt"], add_special_tokens=False).ids
            if aliases.intersection(ids):
                raise ValueError("A new evaluation prompt contains a reserved differing alias position")
            q["input_ids"] = ids
    if len({tuple(q["input_ids"]) for queue in rows.values() for q in queue}) != sum(SIZES.values()):
        raise ValueError("Duplicate tokenized prompts in new panel")
    if set(q["family"] for q in code_rows) != {"arithmetic", "sequences", "grids", "parsing", "graphs", "optimization"}:
        raise ValueError("The six authored function families must all be present")
    configs = {p / "config.json" for p in (candidate_dir, parent_dir)}
    sources_to_pin = {
        Path(__file__), Path(previous.__file__), Path(author.__file__), Path(base.__file__), Path(reserved.__file__),
        Path(base.scoring.__file__), Path(original_loader.native.__file__), Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/olmo_vocab_paired_parent.py"),
        Path("src/drydistill/olmo_vocab_parent.py"), Path("src/drydistill/olmo_vocab_tail.py"),
        Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
        candidate_receipt, parent_receipt, SOURCE / "protocol.json", base.LOCK, previous.LOCK,
        base.REPORT / "closed_code_protocol.json",
        previous.CASES, framing.LOCK, framing.CASES, reserved.LOCK, reserved.PRIVATE,
        candidate_dir / "mapping.json", candidate_dir / "tokenizer.json", parent_dir / "tokenizer.json",
        parent_dir / "model.safetensors.index.json", *configs, *(Path(f) for f in sources),
    }
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    if CASES.exists():
        raise FileExistsError("Unregistered new fixture already exists")
    reserved.write_private(CASES, rows)
    plan = {
        "pins": {str(f): sha(f) for f in sorted(sources_to_pin)},
        "case_sha256": sha(CASES), "models": models, "parameters": PARAMETERS,
        "removed_parameters": PARAMETERS["interp75"] - PARAMETERS["restored"],
        "safetensors_bytes": {r: sum((Path(m["path"]) / s).stat().st_size for s in m["shards"])
                               for r, m in models.items()},
        "n_dense_qk_tensors_restored": len(qk_names),
        "n_trimmed_ffn_layers": sum(n != parent_cfg["intermediate_size"] for n in restored_cfg["intermediate_sizes"]),
        "no_weight_fit_or_selection": True, "sizes": SIZES, "caps": CAPS,
        "batch": original["batch"], "stops": original["stops"], "graph": False, "gpus": GPUS,
        "decoder": "Native eager Decoder with layered RoPE, BF16 and greedy decoding, same inputs and native cache geometry",
        "context": {d: ((CAPS[d] + max(len(q["input_ids"]) for q in queue) + 127) // 128) * 128
                    for d, queue in rows.items()},
        "public_revision": base.scoring.REVISION, "math_sources": sources,
        "public_protocols_scanned": len(historical), "historical_input_aliases": n_aliases,
        "history_metadata_sha256": apps.serial_hash(historical), "direct_exclusions": direct,
        "exclusion": "Old IDs, normalized wording, number-masked wording, any common normalized 8-gram. "
                     "Source overlap checks concern project inputs, not model training membership.",
        "math_strata": dict(Counter(f"{q['subject']}/{q['level']}" for q in math_rows)),
        "code_families": dict(Counter(q["family"] for q in code_rows)),
        "program_assertions": sum(len(q["tests"]) for q in code_rows),
        "ids_sha256": {d: apps.serial_hash([q["id"] for q in queue]) for d, queue in rows.items()},
        "input_ids_sha256": {d: apps.serial_hash([q["input_ids"] for q in queue]) for d, queue in rows.items()},
        "primary": "Raw labeled strict endpoint requires natural EOS plus explicit exact rational or actual isolated execution. "
                   "Predeclared paired estimates within domains and strict same-weight domain macro. Report intervals without an equivalence margin.",
        "secondary": "Raw correct, EOS, strict per subject and program family. In capped math, distinguish no parsable final exact-value declaration, "
                     "declared wrong value, and declared correct value, without treating absence as mathematical inability.",
        "inference": {"seed": SEED, "draws": DRAWS, "interval": "percentile 95 percent, paired item indices within domains, independent domains"},
    }
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def evaluate(plan, role):
    model_plan = plan["models"][role]
    folder = Path(model_plan["path"])
    for name, digest in model_plan["shards"].items():
        verify(folder / name, digest)
    device = torch.device(f"cuda:{GPUS[role]}")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    model = (load_paired_parent_vocab(folder, device) if role == "restored"
             else original_loader.native.load_model(model_plan, device)[0])
    if model.dtype != torch.bfloat16 or sum(v.numel() for v in model.parameters()) != plan["parameters"][role]:
        raise ValueError("Reloaded precision or real parameter count is inconsistent")
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    cases = base.read(CASES)
    print("model loaded", role, plan["parameters"][role], flush=True)
    started = monotonic()
    for domain in ("code", "math"):
        raw = WORK / f"{role}_{domain}.json"
        receipt_path = REPORT / f"{role}_{domain}_completion.json"
        if receipt_path.exists():
            receipt = base.read(receipt_path)
            verify(LOCK, receipt["protocol_sha256"])
            verify(raw, receipt["raw_sha256"])
            continue
        queue = [(q, q["input_ids"], plan["caps"][domain]) for q in cases[domain]]
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != ids for q, ids, _ in queue):
            raise ValueError(f"Frozen native tokenizer IDs changed for {domain}")
        witness = base.common.WitnessTokenizer(tok)
        scored = []
        with decoder_layer_rope():
            decoder = Decoder(model, batch=plan["batch"], context=plan["context"][domain], graph=False)
            preflight = decoder.verify(queue[0][1])
            print("running", role, domain, len(queue), preflight, flush=True)
            for q, text, n, finish in decoder.generate(queue, plan["stops"], witness, lambda *_: False):
                tokens = list(witness.ids)
                if len(tokens) != n or tok.decode(tokens, skip_special_tokens=False) != text:
                    raise ValueError(f"Output witness changed for {q['id']}")
                if finish not in {"eos", "length"} or (finish == "length" and n != plan["caps"][domain]):
                    raise ValueError(f"Unexpected finish for {q['id']}")
                correct, value = base.score(domain, q, text)
                scored.append({"id": q["id"], "tokens": tokens, "finish": finish, "correct": correct,
                               "score": value, "strict": correct and finish == "eos"})
        del decoder
        if sorted(q["id"] for q in scored) != sorted(q["id"] for q in cases[domain]):
            raise ValueError("Wrong prompt coverage during generation")
        reserved.write_private(raw, {"protocol_sha256": sha(LOCK), "role": role, "domain": domain,
                                     "preflight": preflight, "rows": scored})
        receipt = {"protocol_sha256": sha(LOCK), "role": role, "domain": domain, "n": len(scored),
                   "parameters": plan["parameters"][role], "raw_path": str(raw), "raw_sha256": sha(raw)}
        write_json(receipt_path, receipt)
        print("complete", role, domain, len(scored), receipt["raw_sha256"], round(monotonic() - started, 2), flush=True)


def math_status(r):
    if r["finish"] == "eos":
        return "eos_correct" if r["correct"] else "eos_incorrect"
    if r["score"] is None:
        return "cap_no_parsable_final_value"
    return "cap_correct_final_value" if r["correct"] else "cap_incorrect_final_value"


def interval(vector, draws):
    v = np.array(vector, dtype=np.int8)
    return {"delta_pp": float(100 * v.mean()),
            "paired_95ci_pp": (100 * np.quantile(v[draws].mean(axis=1), [0.025, 0.975])).tolist()}


def summarize(plan):
    cases = base.read(CASES)
    rng = np.random.default_rng(SEED)
    results, receipts, macro_means, macro_draws = {}, {}, [], []
    for domain, questions in cases.items():
        ids = [q["id"] for q in questions]
        index = {}
        for role in ROLES:
            receipt = base.read(REPORT / f"{role}_{domain}_completion.json")
            verify(LOCK, receipt["protocol_sha256"])
            path = Path(receipt["raw_path"])
            verify(path, receipt["raw_sha256"])
            raw = base.read(path)
            assert raw["role"] == role and raw["domain"] == domain and raw["protocol_sha256"] == sha(LOCK)
            assert len(raw["rows"]) == receipt["n"] == len(ids)
            index[role] = {r["id"]: r for r in raw["rows"]}
            assert set(index[role]) == set(ids)
            receipts[f"{role}/{domain}"] = receipt
        arm, parent = [[index[r][k] for k in ids] for r in ROLES]
        if any(a["correct"] != b["correct"] and (a["tokens"], a["finish"]) == (b["tokens"], b["finish"])
               for a, b in zip(arm, parent, strict=True)):
            raise ValueError("Two identical generations produced inconsistent scoring; retain raw results for serial adjudication")
        draws = rng.integers(0, len(ids), (DRAWS, len(ids)))
        delta = np.array([int(a["strict"]) - int(b["strict"]) for a, b in zip(arm, parent, strict=True)])
        macro_means.append(delta.mean())
        macro_draws.append(delta[draws].mean(axis=1))
        qmap = {q["id"]: q for q in questions}
        family = "subject" if domain == "math" else "family"
        summary = {r: {
            "n": len(ids), "strict": sum(t["strict"] for t in index[r].values()),
            "correct": sum(t["correct"] for t in index[r].values()),
            "eos": sum(t["finish"] == "eos" for t in index[r].values()),
            "length": sum(t["finish"] == "length" for t in index[r].values()),
            "median_tokens": float(np.median([len(t["tokens"]) for t in index[r].values()])),
            "strict_by_family": {s: sum(t["strict"] for k, t in index[r].items() if qmap[k][family] == s)
                                 for s in sorted({q[family] for q in questions})},
        } for r in ROLES}
        results[domain] = {
            "per_role": summary, "paired_strict": interval(delta, draws),
            "paired_raw_correct": interval([int(a["correct"]) - int(b["correct"]) for a, b in zip(arm, parent, strict=True)], draws),
            "same_tokens_and_finish": sum((a["tokens"], a["finish"]) == (b["tokens"], b["finish"]) for a, b in zip(arm, parent, strict=True)),
            "new_strict_pass_ids": [q for q, d in zip(ids, delta, strict=True) if d == 1],
            "lost_strict_pass_ids": [q for q, d in zip(ids, delta, strict=True) if d == -1],
        }
        if domain == "math":
            results[domain]["termination_and_declared_value"] = {
                r: dict(Counter(math_status(t) for t in index[r].values())) for r in ROLES}
            results[domain]["paired_termination_states"] = dict(Counter(
                f"{math_status(b)} -> {math_status(a)}" for a, b in zip(arm, parent, strict=True)))
    analysis = {
        "protocol_sha256": sha(LOCK), "raw_receipts": receipts, "domains": results,
        "strict_macro_pct": {r: 100 * np.mean([d["per_role"][r]["strict"] / d["per_role"][r]["n"]
                                             for d in results.values()]) for r in ROLES},
        "strict_macro_vs_parent": {"delta_pp": 100 * np.mean(macro_means),
                                   "paired_95ci_pp": (100 * np.quantile(np.mean(macro_draws, axis=0), [0.025, 0.975])).tolist()},
    }
    output = REPORT / "paired.json"
    write_json(output, analysis)
    print(output, sha(output), json.dumps(analysis["strict_macro_vs_parent"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", *ROLES, "summarize"))
    args = parser.parse_args()
    protocol = freeze()
    print("frozen", sha(LOCK), protocol["sizes"], flush=True)
    if args.operation in ROLES:
        with (base.WORK.parent / f"cuda{GPUS[args.operation]}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            evaluate(protocol, args.operation)
    elif args.operation == "summarize":
        summarize(protocol)
