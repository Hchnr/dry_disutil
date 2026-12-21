"""Pair fixed compact checkpoints against dense teacher archives on unchanged HumanEval packets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig

from drydistill import generation
from drydistill import code_test
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.width_search import load_variable
from scripts import calibrate_olmo31_qk_plane_exchange as calibration
from scripts import eval_olmo31_ordering_humaneval_guard as archive
from scripts import eval_olmo31_tail5098_qk_three_arms as arms
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo31_static_body_compact_overlay import head_extent, verify_heads

REPORT, WORK = arms.REPORT / "public_humaneval", arms.WORK / "public_humaneval"
LOCK, SUMMARY = REPORT / "protocol.json", REPORT / "comparison.json"
READ, WRITE = arms.READ, arms.primary.factorial.write_once
ACTION, PRISTINE, LARGER = arms.REPAIR, arms.primary.BASE, arms.primary.LARGER
ROLES = (ACTION, PRISTINE, LARGER)
TEACHERS = ("math31", "code31")
DATA_SHA = "ec9aa8d38580fabc3d31af9bab57dc25e36724e207c921779104c72d72dca4a3"
HEAD_SHA = "7d8791c8a0cd01c9c263b42a1f5188a01fa3d05c69de20c36d97e3a3ee3a4646"
EXCLUDED = ("HumanEval/38", "HumanEval/50", "HumanEval/89")


def archive_paths():
    return {role: archive.study.REPORT / f"{role}_humaneval_guard.json" for role in TEACHERS}


def tokenizer(model):
    return Tokenizer.from_file(str(Path(model["path"]) / "tokenizer.json"))


def prompt_ids(tok, case):
    return tok.encode(case["question"], add_special_tokens=False).ids


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(path, digest)
        return plan

    verify(archive.DATA, DATA_SHA)
    history = READ(archive.LOCK)
    rows = generation.load_rows("humaneval")
    if [r["id"] for r in rows] != history["case_ids"] or len(rows) != 164:
        raise ValueError("Changed official HumanEval order")
    batch, cap, stops = (history[key] for key in ("batch", "cap", "tokens_stopping"))
    if (batch, cap, stops) != (24, 384, [100257, 100265]):
        raise ValueError("Changed archive packet and stop settings")
    packets = {}
    for start in range(0, len(rows), batch):
        packet = [r["id"] for r in rows[start:start + batch]]
        if not set(packet).intersection(EXCLUDED):
            packets[str(start)] = packet
    if tuple(packets) != ("0", "96", "120", "144"):
        raise ValueError("Changed predetermined original packet scope")
    ids = {i for packet in packets.values() for i in packet}
    selected = [r for r in rows if r["id"] in ids]
    if len(selected) != 92:
        raise ValueError("Expected exactly 92 ordinary HumanEval tasks")

    physical_path = arms.REPORT / f"{ACTION}.json"
    physical, parent = READ(physical_path), READ(arms.primary.LOCK)
    verify(arms.LOCK, physical["protocol_sha256"])
    verify(arms.primary.LOCK, READ(arms.LOCK)["protocol_sha256"])
    verify(physical["source_receipt"], physical["source_receipt_sha256"])
    if physical["physical_audit"]["exact_output_head_sha256"] != HEAD_SHA:
        raise ValueError("Changed same-head compact lineage")
    models = {ACTION: physical["model"], **parent["references"]}
    if set(models) != set(ROLES) or models[ACTION]["parameters"] != models[PRISTINE]["parameters"]:
        raise ValueError("Changed fixed candidate/comparator budgets")
    effective_tokenizers = {m["metadata"]["tokenizer.json"] for m in models.values()}
    if len(effective_tokenizers) != 1:
        raise ValueError("Compact tokenizer digests differ")
    compact_token_sha = effective_tokenizers.pop()

    archive_model_path = archive.study.LOCK
    for p in (Path(archive.__file__), Path(generation.__file__), archive.DATA, archive.transport.CHECK):
        verify(p, history["pins"][str(p)])
    verify(archive_model_path, READ(archive.transport.CHECK)["pins"][str(archive_model_path)])
    old_models = READ(archive_model_path)["models"]
    files = {
        REPORT / "protocol_preflight_write_error.json",
        Path(__file__), Path(code_test.__file__), archive.LOCK, archive_model_path,
        Path(archive.__file__), Path(generation.__file__), archive.DATA, archive.transport.CHECK,
        physical_path, arms.primary.LOCK, arms.LOCK, Path(physical["source_receipt"]), calibration.LOCK,
        calibration.INPUTS, *archive_paths().values(),
    }
    math_tok = tokenizer(old_models["math31"])
    math_token_path = Path(old_models["math31"]["path"]) / "tokenizer.json"
    verify(math_token_path, compact_token_sha)
    expected_pad = READ(Path(old_models["math31"]["path"]) / "config.json")["pad_token_id"]
    development = READ(calibration.LOCK)
    verify(calibration.INPUTS, development["input_sha256"])
    held_prompts = {tuple(prompt_ids(math_tok, q)) for q in selected}
    held_ids = {hashlib.sha256(q["id"].encode()).hexdigest() for q in selected}
    selection = READ(calibration.INPUTS)["code"]
    overlaps = {
        "matched_exact_prompt_token_sequences": sum(tuple(q["ids"][:q["prompt_count"]]) in held_prompts for q in selection),
        "matched_exact_official_id_hashes": sum(q["source_id_sha256"] in held_ids for q in selection),
        "action_code_development_histories": len(selection),
    }
    if overlaps["matched_exact_prompt_token_sequences"] or overlaps["matched_exact_official_id_hashes"]:
        raise ValueError("Action code development overlaps fixed public packet scope")

    teachers = {}
    for role, path in archive_paths().items():
        result = READ(path)
        verify(archive.LOCK, result["pins"][str(archive.LOCK)])
        if result["role"] != role or [r["id"] for r in result["rows"]] != history["case_ids"]:
            raise ValueError("Old dense archive does not have the exact official schedule")
        source = old_models[role]
        folder = Path(source["path"])
        for filename in ("tokenizer.json", "config.json"):
            files.add(folder / filename)
        verify(folder / "tokenizer.json", source["tokenizer_sha256"])
        tok = tokenizer(source)
        old_outputs = [r for r in result["rows"] if r["id"] in ids]
        input_mismatches = sum(prompt_ids(tok, q) != prompt_ids(math_tok, q) for q in selected)
        decode_mismatches = sum(
            tok.decode(r["tokens"], skip_special_tokens=False) != math_tok.decode(r["tokens"], skip_special_tokens=False)
            for r in old_outputs
        )
        pad = READ(folder / "config.json")["pad_token_id"]
        admitted = not input_mismatches and not decode_mismatches and pad == expected_pad
        if role == "math31" and not admitted:
            raise ValueError("The exact dense Math3.1 archive must have the common input/output interface")
        teachers[role] = {
            "admitted": admitted,
            "receipt": str(path),
            "checkpoint": source,
            "selected_prompt_token_id_mismatches": input_mismatches,
            "selected_actual_output_decode_mismatches": decode_mismatches,
            "pad_matches": pad == expected_pad,
            "tokenizer_matches_compact_sha": source["tokenizer_sha256"] == compact_token_sha,
        }
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    plan = {
        "pins": {str(p): sha(p) for p in sorted(files)},
        "packets": packets, "decoding": {"batch": batch, "cap": cap, "eos_ids": stops, "pad_id": expected_pad},
        "excluded_out_of_scope_ids": list(EXCLUDED), "dropped_packet_starts": [24, 48, 72],
        "models": models, "dense_archive": teachers, "head_sha256_required": HEAD_SHA,
        "source_development_overlap_check": overlaps,
        "paired_criteria": ["execution", "execution_and_eos", "eos"],
        "bootstrap_seed": 2026122209, "bootstrap_samples": 30000,
        "scope": "All original HumanEval packets containing none of the three excluded reversible-transform tasks. "
        "Unchanged stock signature, original scoring, raw greedy BF16 HF SDPA generation, "
        "physical left-padded packets including the final twenty. New compact roles and archived dense roles. "
        "New output data remain private and no outcomes inform model selection.",
    }
    WRITE(LOCK, plan)
    print(f"Frozen {len(selected)} original HumanEval tasks; {sha(LOCK)}; "
          f"dense archive admission {dict((r, x['admitted']) for r, x in teachers.items())}", flush=True)
    return plan


def packet_path(role, start):
    return WORK / f"{role}_{start}.json"


def read_packet(role, start, plan):
    packet = READ(packet_path(role, start))
    if (packet["protocol_sha256"] != sha(LOCK) or packet["role"] != role
            or [r["id"] for r in packet["rows"]] != plan["packets"][start]):
        raise ValueError("Private packet does not match the public protocol")
    return packet


def check_head(model, baseline, expected):
    a = Path(model["path"]) / "model.safetensors"
    b = Path(baseline["path"]) / "model.safetensors"
    start, end, _, _ = head_extent(a)
    other_start, other_end, _, _ = head_extent(b)
    if end - start != other_end - other_start or verify_heads(a, start, b, other_start, end - start) != expected:
        raise ValueError("Compact role must have the exact complete BF16 margin head")


def generate(model, tok, batch, control, device):
    enc = [prompt_ids(tok, q) for q in batch]
    width, pad = max(map(len, enc)), control.pad_token_id
    ids = [[pad] * (width - len(seq)) + seq for seq in enc]
    mask = [[0] * (width - len(seq)) + [1] * len(seq) for seq in enc]
    generated = model.generate(
        input_ids=torch.tensor(ids, device=device),
        attention_mask=torch.tensor(mask, device=device),
        generation_config=control,
    ).tolist()
    rows = []
    for case, sequence, prefix in zip(batch, generated, ids, strict=True):
        if sequence[:width] != prefix:
            raise ValueError("Native generation changed a frozen prompt")
        suffix = sequence[width:]
        end = next((i for i, token in enumerate(suffix) if token in control.eos_token_id), None)
        tokens = suffix[:end]
        text = tok.decode(tokens, skip_special_tokens=False)
        score = generation.score(case, text)
        rows.append({"id": case["id"], "correct": bool(score["correct"]), "eos": end is not None,
                     "score": score["verdict"], "tokens": tokens})
    return rows, width


@torch.inference_mode()
def run(plan, roles, gpu):
    cases = {row["id"]: row for row in generation.load_rows("humaneval")}
    with archive.study.leases.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        for role in roles:
            if all(packet_path(role, p).exists() for p in plan["packets"]):
                for start in plan["packets"]:
                    read_packet(role, start, plan)
                print(role, "already complete", flush=True)
                continue
            started = monotonic()
            spec = plan["models"][role]
            folder = Path(spec["path"])
            for name, digest in (spec["shards"] | spec["metadata"]).items():
                verify(folder / name, digest)
            check_head(spec, plan["models"][PRISTINE], plan["head_sha256_required"])
            tok, model = tokenizer(spec), load_variable(folder, device)
            if (model.config.pad_token_id != plan["decoding"]["pad_id"]
                    or model.config._attn_implementation != "sdpa" or model.dtype != torch.bfloat16
                    or sum(p.numel() for p in model.parameters()) != spec["parameters"]):
                raise ValueError("Compact model did not reproduce native settings and registered parameters")
            control = GenerationConfig(max_new_tokens=plan["decoding"]["cap"],
                                       pad_token_id=model.config.pad_token_id,
                                       eos_token_id=plan["decoding"]["eos_ids"],
                                       do_sample=False, use_cache=True)
            print(role, "cold loaded", round(monotonic() - started, 1), "s", flush=True)
            with olmo_layer_rope(model):
                for start, ordered in plan["packets"].items():
                    path = packet_path(role, start)
                    if path.exists():
                        read_packet(role, start, plan)
                        continue
                    before = monotonic()
                    rows, width = generate(model, tok, [cases[i] for i in ordered], control, device)
                    pending = path.with_suffix(".private")
                    with pending.open("x", encoding="utf-8") as handle:
                        os.fchmod(handle.fileno(), 0o600)
                        json.dump({"protocol_sha256": sha(LOCK), "role": role, "gpu": gpu,
                                   "width": width, "elapsed_seconds": monotonic() - before, "rows": rows}, handle)
                    pending.replace(path)
                    print(role, "packet", start, len(rows), "seconds", round(monotonic() - before, 1), flush=True)
            del model
            torch.cuda.empty_cache()


def verdict(row, metric):
    if metric == "eos":
        return row["eos"]
    return row["correct"] and (metric == "execution" or row["eos"])


def compare(plan):
    selected = [i for ordered in plan["packets"].values() for i in ordered]
    all_rows, pins, times = {}, {}, {}
    for role in ROLES:
        if not all(packet_path(role, p).exists() for p in plan["packets"]):
            continue
        packets = [read_packet(role, p, plan) for p in plan["packets"]]
        all_rows[role] = [row for packet in packets for row in packet["rows"]]
        pins[role] = {p: sha(packet_path(role, p)) for p in plan["packets"]}
        times[role] = {p: packet["elapsed_seconds"] for p, packet in zip(plan["packets"], packets, strict=True)}
    for role, proof in plan["dense_archive"].items():
        if proof["admitted"]:
            by_id = {r["id"]: r for r in READ(proof["receipt"])["rows"]}
            all_rows[role] = [by_id[i] for i in selected]
    metrics = plan["paired_criteria"]
    counts = {role: {m: sum(verdict(r, m) for r in rows) for m in metrics} for role, rows in all_rows.items()}
    if ACTION not in counts:
        raise ValueError("Action role incomplete")
    n = len(selected)
    resamples = np.random.default_rng(plan["bootstrap_seed"]).integers(n, size=(plan["bootstrap_samples"], n))
    comparisons = {}
    actual_tok = tokenizer(plan["models"][ACTION])
    action_rows = all_rows[ACTION]
    for other, others in all_rows.items():
        if other == ACTION:
            continue
        by_metric = {}
        for metric in metrics:
            a = np.array([verdict(r, metric) for r in action_rows], dtype=np.int8)
            b = np.array([verdict(r, metric) for r in others], dtype=np.int8)
            delta = a - b
            by_metric[metric] = {
                "delta_pp": float(100 * delta.mean()),
                "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum()),
                "paired_bootstrap95_pp": (100 * np.quantile(delta[resamples].mean(axis=1), [0.025, 0.975])).tolist(),
            }
        common = [a["tokens"] == b["tokens"] for a, b in zip(action_rows, others, strict=True)]
        same_text = [actual_tok.decode(a["tokens"], skip_special_tokens=False)
                     == actual_tok.decode(b["tokens"], skip_special_tokens=False)
                     for a, b in zip(action_rows, others, strict=True)]
        comparisons[other] = {
            "same_suffix_tokens": sum(common), "same_decoded_text": sum(same_text),
            "identical_text_execution_disagreements": sum(
                same and a["correct"] != b["correct"]
                for same, a, b in zip(same_text, action_rows, others, strict=True)
            ),
            "paired": by_metric,
        }
    complete = all(r in counts for r in ROLES)
    result = {"protocol_sha256": sha(LOCK), "complete_compact_arms": complete, "cases": n,
              "counts": counts, "action_minus": comparisons, "private_packet_sha256": pins,
              "run_packet_seconds": times}
    WRITE(SUMMARY if complete else REPORT / "partial_comparison.json", result)
    print(result, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run", "compare"))
    cli.add_argument("--gpu", type=int, default=6)
    cli.add_argument("--roles", nargs="+", choices=ROLES, default=ROLES)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "run":
        run(plan, args.roles, args.gpu)
    elif args.stage == "compare":
        compare(plan)


if __name__ == "__main__":
    main()
