"""Replay paired diagnostics across fixed BF16 fusion coefficient intervals."""

import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights
from drydistill.generation import early_stop, load_rows, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import math_code_axis_merge as parent
from scripts import math_code_revision as pilot
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

EPSILON = 2**-12
CENTERS = {"half": 0.5, "offgrid": 0.51}
OUTPUT = Path("results/ifeval_fusion/math_code_dose_replay")
LOCK = REPORTS / "math_code_dose_replay_lock.json"
GEOMETRY = REPORTS / "math_code_dose_precision.json"
AUDIT = REPORTS / "olmo_math_code_deltas/geometry.json"


def freeze():
    parent.freeze(read_json(parent.PLAN))
    verify(GEOMETRY, "35ca78a3652bef653a81236868a56eb9326e20c7574fcb0e873ff109cbac52a8")
    verify(AUDIT, "70cfa2409ce4841011578d88795ba72e56164a9a882e7b7b776e1785d079c611")
    frozen = {
        "script_sha256": sha(Path(__file__)), "axis_lock_sha256": sha(parent.LOCK),
        "diagnostic_sha256": sha(diagnostic.LOCK), "geometry_sha256": sha(GEOMETRY),
        "source_audit_sha256": sha(AUDIT), "centers": CENTERS, "epsilon": EPSILON, "calibration_tokens": 0,
        "primary_outcomes": ["next-token distribution", "decoded UTF-8 prefix agreement"], "diagnostic_only": True,
    }
    if LOCK.exists() and read_json(LOCK) != frozen:
        raise ValueError("The BF16 coefficient replay changed after freeze")
    if not LOCK.exists():
        write_json(LOCK, frozen)


def sample_inputs(settings, tokenizer):
    items = []
    for task, ids in settings["diagnostic_ids"].items():
        cohort = []
        rows = load_rows(task)
        if [row["id"] for row in rows] != ids:
            raise ValueError(f"Replay IDs changed for {task}")
        for row in rows:
            text, budget = prompt(row, settings["archived_code_settings"]["config"])
            cohort.append((row, tokenizer.encode(text, add_special_tokens=False).ids, budget))
        items.extend(sorted(cohort, key=lambda entry: len(entry[1])))
    return items


def decode(model, items, tokenizer, settings):
    cfg = settings["config"]
    with decoder_layer_rope():
        dec = Decoder(model, batch=settings["batch"], context=cfg["cache_length"])
        verification = dec.verify(items[0][1][:40])
        logits = []
        for start in range(0, len(items), dec.batch):
            ids = [entry[1] for entry in items[start:start + dec.batch]]
            logits.append(dec.prefill(ids, list(range(len(ids)))).float().cpu())
        rows = [
            {"id": row["id"], "task": row["task"], "text": text, "tokens": tokens, "finish": reason} | score(row, text)
            for row, text, tokens, reason in dec.generate(items, cfg["stops"], tokenizer, early_stop)
        ]
    return torch.cat(logits), sorted(rows, key=lambda row: row["id"]), verification


def compare(left, right):
    rows = []
    for a, b in zip(left, right, strict=True):
        if a["id"] != b["id"]:
            raise ValueError("Candidate replay IDs differ")
        x, y = (r["text"].encode("utf-8") for r in (a, b))
        prefix = next((i for i, (u, v) in enumerate(zip(x, y, strict=False)) if u != v), min(len(x), len(y)))
        rows.append({
            "id": a["id"], "task": a["task"], "same_decoded_text": x == y,
            "common_prefix_bytes": prefix, "relative_prefix": prefix / max(len(x), len(y), 1),
            "finish": [a["finish"], b["finish"]], "correct": [a["correct"], b["correct"]],
        })
    return rows


@torch.inference_mode()
def run(name, device):
    freeze()
    torch.cuda.set_device(device)
    settings = read_json(diagnostic.LOCK)
    generation = settings["archived_code_settings"]
    torch.manual_seed(generation["config"]["seed"])
    tokenizer = Tokenizer.from_file(generation["config"]["tokenizer"])
    items = sample_inputs(settings, tokenizer)
    cfg = read_json(parent.PLAN)
    sources = {role: Weights(pilot.MODELS / cfg["sources"][role][0]) for role in ("anchor", "donor", "base")}
    hashes = read_json(AUDIT)["sources"]
    for role, audit_role in (("anchor", "code"), ("donor", "math31"), ("base", "base")):
        for shard, digest in hashes[audit_role]["verified_weights_sha256"].items():
            verify(sources[role].path / shard, digest)
    model, loading = AutoModelForCausalLM.from_pretrained(
        sources["anchor"].path, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True, trust_remote_code=False,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("The anchor did not strictly load")
    model = model.to(device).eval()
    params = dict(model.named_parameters())
    if sum(p.numel() for p in params.values()) != cfg["parameter_count"]:
        raise ValueError("Wrong parameter inventory")
    keys = [k for k in sources["anchor"].keys if k.startswith("model.layers.")
            and k.split(".")[-2] in cfg["projections"] and k.endswith(".weight")]
    if len(keys) != 224:
        raise ValueError("Wrong projection inventory")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    changes = 0
    logits, trajectories, verifications = [], [], []
    for side, dose in (("left", CENTERS[name] - EPSILON), ("right", CENTERS[name] + EPSILON)):
        for key in keys:
            point, donor, base = (sources[role].tensor(key, device).float() for role in ("anchor", "donor", "base"))
            rounded = (point + dose * (donor - base)).to(torch.bfloat16)
            if side == "right":
                changes += int((params[key] != rounded).count_nonzero())
            params[key].copy_(rounded)
        print(name, side, "BF16 coefficients applied", flush=True)
        scores, rows, verification = decode(model, items, tokenizer, generation)
        logits.append(scores)
        trajectories.append(rows)
        verifications.append(verification)
        write_json(OUTPUT / f"{name}_{side}.json", rows)
        print(name, side, "64 complete responses", flush=True)
    if changes != read_json(GEOMETRY)["metrics"][str(CENTERS[name])]["jump_coordinates"]:
        raise ValueError("Actual replay weight changes do not match the geometric audit")
    before, after = (x.double() for x in logits)
    p, q = (torch.log_softmax(x, dim=-1) for x in (before, after))
    sym_kl = ((p.exp() - q.exp()) * (p - q)).sum(dim=1) / 2
    pairs = compare(*trajectories)
    by_id = {row["id"]: row for row in pairs}
    for (row, _, _), a, b, kl in zip(items, before.argmax(dim=1), after.argmax(dim=1), sym_kl, strict=True):
        by_id[row["id"]].update(first_tokens=[int(a), int(b)], first_token_sym_kl=float(kl))
    write_json(OUTPUT / f"{name}_result.json", {
        "lock_sha256": sha(LOCK), "center": CENTERS[name], "weight_changes": changes,
        "decoder_verification": verifications, "rows": pairs,
    })


def report():
    freeze()
    contrasts = {}
    for name in CENTERS:
        data = read_json(OUTPUT / f"{name}_result.json")
        verify(LOCK, data["lock_sha256"])
        summary = {}
        for task in ("gsm_diag", "mbpp_diag"):
            rows = [r for r in data["rows"] if r["task"] == task]
            if len(rows) != 32 or len({row["id"] for row in rows}) != 32:
                raise ValueError(f"Unexpected replay cohort {task}")
            summary[task] = {
                "first_token_matches": sum(r["first_tokens"][0] == r["first_tokens"][1] for r in rows),
                "first_token_median_sym_kl_nats": float(np.median([r["first_token_sym_kl"] for r in rows])),
                "identical_outputs": sum(r["same_decoded_text"] for r in rows),
                "median_common_prefix_bytes": float(np.median([r["common_prefix_bytes"] for r in rows])),
                "correct_left_right": [sum(r["correct"][i] for r in rows) for i in (0, 1)],
            }
        contrasts[name] = data | {"summary": summary, "source_outputs_sha256": {
            side: sha(OUTPUT / f"{name}_{side}.json") for side in ("left", "right")
        }}
    write_json(REPORTS / "math_code_dose_replay_scores.json", contrasts)
    print({name: result["summary"] for name, result in contrasts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("name", nargs="?", choices=tuple(CENTERS))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "report":
        report()
    elif args.name is not None:
        run(args.name, args.device)
    else:
        parser.error("run requires a center")
