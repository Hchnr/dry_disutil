"""Measure whether restoring an early dense token branch rescues compact code execution."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import CODE_END, early_stop, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_protected_qk_output_swap_formal as formal
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = formal.swap.REPORT / "code_prefix_counterfactual"
LOCK = REPORT / "protocol.json"
RAW = formal.RAW / "code_prefix_counterfactual"
SALT = "drydistill/compact-code-prefix-observation-v1"
WIDTHS, BATCH = (1, 8), 12


def first_difference(first, second):
    return next((index for index, (a, b) in enumerate(zip(first, second)) if a != b), None)


def checked():
    plan = formal.read(LOCK)
    for file, digest in plan["sources"].items():
        verify(Path(file), digest)
    return plan


def freeze():
    if LOCK.exists():
        return checked()
    parent = formal.freeze()
    proof = formal.read(formal.swap.RECEIPT)
    raw = {
        "compact": (formal.RAW / "formal" / f"{formal.ROLE}.json"),
        "dense": Path(parent["same_full_fused"]["path"]),
    }
    previous = formal.read(formal.REPORT / "scores.json")
    verify(formal.LOCK, previous["protocol_sha256"])
    verify(raw["compact"], previous["raw_sha256"][formal.ROLE])
    verify(raw["dense"], parent["same_full_fused"]["sha256"])
    outputs = {
        role: {row["id"]: row for row in formal.read(path)["rows"] if row["task"] == "humaneval"}
        for role, path in raw.items()
    }
    cfg = parent["settings"]["config"]
    _, prompt_hash, prompts = formal.base.official.prompt_batches(
        parent["settings"], parent["expected_ids"]
    )
    if prompt_hash != parent["prompt_sha256"]:
        raise ValueError("Original prompt sequence changed")
    ids = {row["id"] for row, _, _, _ in prompts if row["task"] == "humaneval"}
    if any(set(items) != ids for items in outputs.values()):
        raise ValueError("Did not cover all archived HumanEval cases exactly")
    models = {
        "compact": {"path": str(formal.swap.ART), "weights": proof["weights_sha256"]},
        "dense": {
            "path": str(formal.swap.ART.parent / "uniform_reciprocal"),
            "weights": parent["same_full_fused"]["weights_sha256"],
        },
    }
    files = [
        Path(__file__),
        formal.LOCK,
        formal.swap.RECEIPT,
        formal.REPORT / "scores.json",
        Path(cfg["tokenizer"]),
        *raw.values(),
        Path("scripts/compression_nll.py"),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/generation.py"),
        Path("src/drydistill/code_test.py"),
        Path("src/drydistill/_isolated_python.py"),
    ]
    eligible, counts = [], Counter()
    for case, prompt_ids, limit, _ in sorted(
        prompts, key=lambda record: sha256(f"{SALT}/{record[0]['id']}".encode()).digest()
    ):
        if case["task"] != "humaneval":
            continue
        a, b = (outputs[k][case["id"]] for k in ("compact", "dense"))
        kind = (
            "both_pass"
            if a["correct"] and b["correct"]
            else "lost"
            if b["correct"]
            else "gained"
            if a["correct"]
            else "both_fail"
        )
        counts[f"archived_{kind}"] += 1
        if kind == "both_fail" or (kind == "both_pass" and counts["selected_both_pass"] >= 8):
            continue
        first = first_difference(a["generated"], b["generated"])
        if first is None or first + 1 >= limit:
            counts[f"no_token_pair_{kind}"] += 1
            continue
        arms = {"compact": a["generated"], "dense": b["generated"]}
        widths = [k for k in WIDTHS if first + k < limit and all(first + k <= len(x) for x in arms.values())]
        if not widths:
            raise ValueError("Cannot force a recorded token across the registered divergence")
        eligible.append(
            {
                "case": case,
                "prompt": prompt_ids,
                "limit": limit,
                "first": first,
                "cohort": kind,
                "original": {
                    k: {
                        "generated": outputs[k][case["id"]]["generated"],
                        "correct": outputs[k][case["id"]]["correct"],
                        "finish": outputs[k][case["id"]]["finish"],
                    }
                    for k in arms
                },
                "widths": widths,
            }
        )
        counts[f"selected_{kind}"] += 1
    if not counts["selected_lost"]:
        raise ValueError("No available token fork in the execution-loss cohort")
    p = {
        "sources": {str(x): sha(x) for x in files},
        "models": models,
        "tokenizer": cfg["tokenizer"],
        "stops": cfg["stops"],
        "context": cfg["cache_length"],
        "batch": BATCH,
        "diagnostic_only": "Formal outputs and labels are used only to stratify read-only intervention. "
        "They must not be used to fit weights, choose training rows, or admit a deployed artifact.",
        "policy": "Compare dense and compact rankings at the same prefix, then force 1 or 8 original tokens "
        "from either trajectory and continue in the same compact model with the same remaining budget.",
        "counts": counts,
        "cohort": eligible,
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print(sha(LOCK), counts, flush=True)
    return p


@torch.inference_mode()
def run(role, device):
    p = checked()
    out = RAW / f"{role}.json"
    if out.exists():
        raise FileExistsError(out)
    spec = p["models"][role]
    model_path = Path(spec["path"])
    verify(model_path / "model.safetensors", spec["weights"])
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    model = load_checkpoint(model_path, device)
    tokenizer = Tokenizer.from_file(p["tokenizer"])
    witness = WitnessTokenizer(tokenizer)
    next_token, outputs = {}, []
    references = {e["case"]["id"]: e for e in p["cohort"]}
    with decoder_layer_rope():
        decoder = Decoder(model, batch=p["batch"], context=p["context"])
        for start in range(0, len(p["cohort"]), p["batch"]):
            batch = p["cohort"][start : start + p["batch"]]
            prefix = [e["prompt"] + e["original"]["dense"]["generated"][: e["first"]] for e in batch]
            logits = decoder.prefill(prefix, list(range(len(prefix)))).float()
            for record, row in zip(batch, logits, strict=True):
                first = record["first"]
                old, teacher = (record["original"][key]["generated"][first] for key in ("compact", "dense"))
                next_token[record["case"]["id"]] = {
                    "old_id": old,
                    "dense_id": teacher,
                    "top1": int(row.argmax()),
                    "dense_minus_compact_logit": float(row[teacher] - row[old]),
                    "dense_rank": 1 + int((row > row[teacher]).sum()),
                    "compact_rank": 1 + int((row > row[old]).sum()),
                }
        if role == "compact":
            for k in WIDTHS:
                for source in ("compact", "dense"):
                    items = []
                    forced = {}
                    for record in p["cohort"]:
                        if k not in record["widths"]:
                            continue
                        case = record["case"]
                        group = record["original"][source]["generated"][: record["first"] + k]
                        forced[case["id"]] = group
                        items.append((case, record["prompt"] + group, record["limit"] - len(group)))

                    def complete(case, _text, forced=forced):
                        return early_stop(
                            case,
                            tokenizer.decode(
                                forced[case["id"]] + list(witness.ids), skip_special_tokens=False
                            ),
                        )

                    for case, _, _, finish in decoder.generate(items, p["stops"], witness, complete):
                        combined = forced[case["id"]] + list(witness.ids)
                        text = tokenizer.decode(combined, skip_special_tokens=False)
                        actual = score(case, text)
                        forced_text = tokenizer.decode(forced[case["id"]], skip_special_tokens=False)
                        forced_pass = score(case, forced_text)["correct"]
                        archived = references[case["id"]]["original"]["compact"]
                        old_text = tokenizer.decode(archived["generated"], skip_special_tokens=False)
                        outputs.append(
                            {
                                "id": case["id"],
                                "source": source,
                                "width": k,
                                "finish": finish,
                                "generated": combined,
                                "forced_prefix_already_passes": forced_pass,
                                "matches_archived_compact": combined == archived["generated"],
                                "scored_source_matches_archived_compact": CODE_END.split(text, maxsplit=1)[0]
                                == CODE_END.split(old_text, maxsplit=1)[0],
                                **actual,
                            }
                        )
                    print(role, source, k, len(items), flush=True)
    RAW.mkdir(parents=True, exist_ok=True)
    write_json(
        out,
        {
            "protocol_sha256": sha(LOCK),
            "weights_sha256": spec["weights"],
            "next_token": next_token,
            "continuations": outputs,
        },
    )
    print(out, sha(out), flush=True)


def report():
    p = checked()
    raw = {role: formal.read(RAW / f"{role}.json") for role in p["models"]}
    for role, result in raw.items():
        verify(LOCK, result["protocol_sha256"])
        if result["weights_sha256"] != p["models"][role]["weights"]:
            raise ValueError("Readout checkpoint changed")
    records = {(row["id"], row["width"], row["source"]): row for row in raw["compact"]["continuations"]}
    pairs, diagnostics = [], []
    table = {}
    for item in p["cohort"]:
        case, group = item["case"]["id"], item["cohort"]
        prefills = {role: data["next_token"][case] for role, data in raw.items()}
        diagnostics.append({"id": case, "cohort": group, "first": item["first"], **prefills})
        for width in item["widths"]:
            a, b = (records[case, width, role] for role in ("compact", "dense"))
            row = table.setdefault(str(width), {}).setdefault(group, Counter())
            row["samples"] += 1
            row["compact_prefix_passes"] += a["correct"]
            row["dense_prefix_passes"] += b["correct"]
            row["dense_only_passes"] += b["correct"] and not a["correct"]
            row["dense_only_requires_new_tokens"] += (
                b["correct"] and not a["correct"] and not b["forced_prefix_already_passes"]
            )
            row["compact_only_passes"] += a["correct"] and not b["correct"]
            row["matched_body_reproduces_archived_verdict"] += (
                a["correct"] == item["original"]["compact"]["correct"]
            )
            pairs.append(
                {
                    "id": case,
                    "cohort": group,
                    "width": width,
                    "compact_verdict": a["verdict"],
                    "dense_verdict": b["verdict"],
                    "dense_forced_prefix_already_passes": b["forced_prefix_already_passes"],
                    "compact_matches_archived_source": a["scored_source_matches_archived_compact"],
                }
            )
    write_json(
        REPORT / "scores.json",
        {
            "protocol_sha256": sha(LOCK),
            "counts": p["counts"],
            "table": table,
            "prefill_and_rank": diagnostics,
            "per_item": pairs,
            "raw_hashes": {role: sha(RAW / f"{role}.json") for role in p["models"]},
        },
    )
    print(table, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    parser.add_argument("--role", choices=("compact", "dense"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage == "run":
        if args.role is None:
            parser.error("run requires --role")
        run(args.role, args.device)
    else:
        {"freeze": freeze, "report": report}[args.stage]()
