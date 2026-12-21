"""Test three archived early-wrong author-train answers in their original native queue."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.generation import early_stop
from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_older_math_teacher_train as older
from scripts import audit_olmo31_premature_rate_train as prior
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = prior.REPORT / "archived_author_train"
LOCK, OUT = REPORT / "protocol.json", REPORT / "scores.json"
TARGETS = ("author-train-1115", "author-train-3649", "author-train-7421")
DEVICE = "cuda:0"
read = older.read


def checked():
    p = read(LOCK)
    for path, digest in p["sources"].items():
        verify(Path(path), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    if OUT.exists():
        raise ValueError("Expected the archived-terminal comparison to be frozen first")
    source, queue = older.seed_cases()
    expected = [c["row"]["id"] for c in queue]
    raw = older.rows_with_source(older.CODE_RAW, older.seed.CODE, expected)
    archived = {r["id"]: r for r in raw}
    cases = {c["row"]["id"]: c["row"] for c in queue}
    tok = Tokenizer.from_file(source["settings"]["tokenizer"])
    eligible = []
    for uid, c in cases.items():
        if c["task"] != "gsm_diag":
            continue
        r = archived[uid]
        score = prior.score(c | {"gold": c["answer"].replace(",", "")}, tok, r["generated"], r["finish"])
        if score["premature_wrong"]:
            eligible.append(uid)
    if tuple(eligible) != TARGETS or len(expected) != 80 or len(source["cohort"]["pool"]) != 72:
        raise ValueError(f"Wrong frozen early-EOS cohort: {eligible}")
    model_file = older.seed.receipt(older.seed.CODE)
    model = read(model_file)
    shards = {
        e["path"]: e["lfs"]["oid"]
        for e in model["entries"]
        if e["path"].endswith(".safetensors") and e.get("lfs")
    }
    if len(shards) != 3 or model["revision"] != older.CODE_REV:
        raise ValueError("The archived Code3.1 source is not the expected full model")
    settings = source["settings"]
    context = max(
        settings["cache_length"], ((max(len(c["input"]) + c["limit"] for c in queue) + 63) // 64) * 64
    )
    files = (
        Path(__file__),
        older.seed.LOCK,
        older.LOCK,
        older.CODE_RAW,
        Path(older.__file__),
        prior.LOCK,
        prior.OUT,
        Path(prior.__file__),
        Path(native.__file__),
        model_file,
        Path(settings["tokenizer"]),
        model_file.parent / "config.json",
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/generation.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path("scripts/math_rollout_transfer.py"),
        Path("scripts/ifeval_rollout_margin.py"),
    )
    p = {
        "sources": {str(f): sha(f) for f in files},
        "model": {"path": str(model_file.parent), "revision": older.CODE_REV, "shards": shards},
        "archived_queue": expected,
        "targets": list(TARGETS),
        "batch": settings["batch_size"],
        "context": context,
        "stops": settings["stops"],
        "tokenizer": settings["tokenizer"],
        "seed": settings["seed"],
        "early_cutoff": prior.EARLY,
        "device": DEVICE,
        "archived_target_emissions": {
            uid: {
                "ids": archived[uid]["generated"],
                "finish": archived[uid]["finish"],
                "eos_zero_based_position": len(archived[uid]["generated"]),
            }
            for uid in TARGETS
        },
        "scope": "Existing author-train diagnostics, independently distinct from new 1767. Retain the original 80-prompt "
        "native queue, batch, context, tokenizer, seed and text heuristic on the other 77 rows. For the three "
        "targeted author-train traces disable text stopping in both arms. First match all original raw sequences and "
        "finishes with natural EOS. Only then override native terminal argmax before 32 generated tokens on those three rows "
        "with the highest nonterminal, leaving other logits and target states untouched until each decision. "
        "Require original target prefix, EOS position and first pre-override full BF16 logits checksum to match. "
        "If any of these checks fails, no confirmed effects are reported.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("archived EOS bridge frozen", sha(LOCK), p["archived_target_emissions"], flush=True)
    return p


def run_queue(p, model, tok, queue, delayed):
    active = {}
    captured = {uid: [] for uid in p["targets"]}
    items = [(c["row"], c["input"], c["limit"]) for c in queue]
    prompts = {tuple(ids): r["id"] for r, ids, _ in items}
    with decoder_layer_rope():
        dec, logits = native.graph_decoder(model, p)
        check = dec.verify(items[0][1][:40])
        ordinary_prefill, ordinary_step = dec.prefill, dec.step

        def prefill(seqs, slots):
            active.update(
                (slot, (prompts[tuple(ids)], len(ids))) for ids, slot in zip(seqs, slots, strict=True)
            )
            return ordinary_prefill(seqs, slots)

        def step(tokens, lengths):
            results = ordinary_step(tokens, lengths)
            for slot, (uid, start) in active.items():
                if uid not in captured or lengths[slot] < start or results[slot] not in p["stops"]:
                    continue
                index = lengths[slot] - start + 1
                if index >= p["early_cutoff"]:
                    continue
                values = logits["logits"][slot]
                stop = results[slot]
                if int(values.argmax()) != stop:
                    raise ValueError("CUDA graph logits do not produce the witnessed terminal ID")
                nonterminal = values.clone()
                nonterminal[p["stops"]] = -torch.inf
                best = int(nonterminal.argmax())
                data = {
                    "position": index,
                    "eos": stop,
                    "best_nonterminal": best,
                    "margin": float(values[stop].float() - values[best].float()),
                    "native_logits_sha256": sha256(
                        values.cpu().contiguous().view(torch.int16).numpy().tobytes()
                    ).hexdigest(),
                }
                captured[uid].append(data)
                if delayed:
                    results[slot] = best
            return results

        witness = WitnessTokenizer(tok)
        rows = {}
        with patch.object(dec, "prefill", prefill), patch.object(dec, "step", step):
            for case, text, n, finish in dec.generate(
                items,
                p["stops"],
                witness,
                lambda row, text: False if row["id"] in captured else early_stop(row, text),
            ):
                ids = list(witness.ids)
                if len(ids) != n or tok.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError("The native queue lost exact emitted tokens")
                rows[case["id"]] = {"tokens": ids, "finish": finish}
    if len(rows) != len(queue) or not all(check["top1"]):
        raise ValueError("Incomplete queue or invalid stock-cache parity")
    return rows, captured, check


@torch.inference_mode()
def run():
    p = checked()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    source, queue = older.seed_cases()
    archive = {
        r["id"]: r for r in older.rows_with_source(older.CODE_RAW, older.seed.CODE, p["archived_queue"])
    }
    cases = {c["row"]["id"]: c["row"] for c in queue}
    begin = monotonic()
    model_dir = Path(p["model"]["path"])
    for name, digest in p["model"]["shards"].items():
        verify(model_dir / name, digest)
    torch.cuda.set_device(DEVICE)
    torch.manual_seed(source["settings"]["seed"])
    torch.set_num_threads(4)
    model = older.load_model(model_dir, DEVICE)
    if sum(x.numel() for x in model.parameters()) != older.independent.PARAMETERS:
        raise ValueError("Unexpected physical Code3.1 count")
    tok = Tokenizer.from_file(p["tokenizer"])
    control, observed, probe = run_queue(p, model, tok, queue, False)
    mismatch = [
        uid
        for uid, r in control.items()
        if (r["tokens"], r["finish"]) != (archive[uid]["generated"], archive[uid]["finish"])
    ]
    events_mismatch = [
        uid
        for uid, x in observed.items()
        if len(x) != 1 or x[0]["position"] != p["archived_target_emissions"][uid]["eos_zero_based_position"]
    ]
    result = {
        "protocol_sha256": sha(LOCK),
        "archive_sha256": sha(older.CODE_RAW),
        "control_preflight": probe,
        "control_count": len(control),
        "control_mismatches": mismatch,
        "terminal_matrix_mismatches": events_mismatch,
        "control_events": observed,
    }
    if mismatch or events_mismatch:
        write_json(
            OUT,
            result | {"matrix_valid": False, "confirmed_rescues": [], "elapsed_seconds": monotonic() - begin},
        )
        print("archived mismatch; no delayed claim", mismatch, events_mismatch, flush=True)
        return
    print("unmodified EOS control exact", len(control), observed, flush=True)
    delayed, changes, probe_delayed = run_queue(p, model, tok, queue, True)
    rows = []
    for uid in p["targets"]:
        first = observed[uid][0]
        a, b = control[uid], delayed[uid]
        pos = first["position"]
        matrix = bool(
            changes[uid]
            and changes[uid][0] == first
            and b["tokens"][:pos] == a["tokens"]
            and len(b["tokens"]) > pos
            and b["tokens"][pos] == first["best_nonterminal"]
        )
        case = cases[uid] | {"gold": cases[uid]["answer"].replace(",", "")}
        rows.append(
            {
                "id": uid,
                "valid_native_matrix": matrix,
                "control": prior.score(case, tok, a["tokens"], a["finish"]),
                "delay": prior.score(case, tok, b["tokens"], b["finish"]),
                "interventions": changes[uid],
            }
        )
    valid = all(r["valid_native_matrix"] for r in rows)
    wins = [r["id"] for r in rows if r["delay"]["strict"]] if valid else []
    proof = result | {
        "matrix_valid": valid,
        "delay_preflight": probe_delayed,
        "cases": rows,
        "confirmed_rescues": wins,
        "elapsed_seconds": monotonic() - begin,
        "delayed_case_tokens": {r["id"]: len(r["delay"]["tokens"]) for r in rows},
        "whole_queue_native_emitted_tokens": {
            name: sum(len(r["tokens"]) for r in arm.values())
            for name, arm in (("control", control), ("delay", delayed))
        },
    }
    write_json(OUT, proof)
    print(
        "archived EOS bridge sealed", sha(OUT), "matrix_valid", valid, "confirmed_rescues", wins, flush=True
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    args = cli.parse_args()
    (freeze if args.stage == "freeze" else run)()
