"""Freeze a fresh arithmetic cohort and record exact natural or forced trajectories."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.generation import early_stop, load_rows, prompt, score
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_math_code_external as external
from scripts import math_code_revision_diagnostic as diagnostic
from scripts import math_phase_transfer as phase
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_rollout_transfer import WitnessTokenizer

LOCK = REPORTS / "math_counterfactual_lock.json"
BRANCHES = REPORTS / "math_counterfactual_replay_lock.json"
WORK = Path("results/ifeval_fusion/math_counterfactual")
ARTIFACTS = Path("/tmp/dry_disutil_20261218/math_counterfactual")
FIT_NAMES = ("code", "math31")
SCORED_NAMES = (*FIT_NAMES, "witness", "unfiltered")
CONSTRUCTION_LIMIT = 16_384
DISCOVERY_LIMIT = 352
CODE_GUARDS = [
    "# Retain scores that appear once.\ndef once(scores):\n    return [x for x in scores if scores.count(x) == 1]\n",
    "# Give the ordered keys whose numeric values are nonzero.\ndef live(table):\n    return [key for key in sorted(table) if table[key]]\n",
    "# Return the first item of each group in a list of nonempty lists.\ndef leaders(groups):\n    return [group[0] for group in groups]\n",
]


def receipt(role):
    if role in FIT_NAMES:
        alias = {"code": "olmo-code", "math31": "olmo-math31"}[role]
        return Path("data/models") / alias / "source.json"
    return ARTIFACTS / role / "fusion.json"


def sealed_rows():
    archives = read_json(external.LOCK)
    asdiv_prior = [case["row"]["question"] for case in archives["math"]]
    previous_math = [r["question"] for t in ("gsm8k", "gsm_diag") for r in load_rows(t)]
    previous_math += [r["Body"] + " " + r["Question"] for r in read_json(Path("data/diagnostics/svamp.json"))]
    previous_math += asdiv_prior
    previous_math += [q for q, *_ in read_json(Path("configs/math_branch_transfer.json"))["fit"]]
    previous_math += [q for q, *_ in read_json(Path("configs/math_branch_transfer.json"))["assessment"]]
    verify(external.ASDIV, external.ASDIV_SHA256)
    verify(external.old_mbpp.CORPUS, external.old_mbpp.DATA_SHA256)
    pool = list(external.math_pool(previous_math))
    pool.sort(key=lambda row: sha256(f"drydistill/counterfactual/v1/{row['id']}".encode()).digest())
    groups = [], []
    seen = set()
    for item in pool:
        parts = external.old_math.grams(item["question"])
        if seen & parts:
            continue
        seen |= parts
        dst = groups[0] if len(groups[0]) < 14 else groups[1]
        dst.append(item)
        if len(groups[1]) == 48:
            break
    if tuple(map(len, groups)) != (14, 48):
        raise ValueError("Insufficient new disjoint ASDiv rows")
    guard_pool = external.code_pool(
        [r["question"] for t in ("humaneval", "mbpp_diag") for r in load_rows(t)]
        + [case["row"]["question"] for case in archives["code"]],
        {case["row"]["id"] for case in archives["code"] + read_json(external.old_mbpp.LOCK)["cohort"]},
    )
    guard_pool = sorted(guard_pool, key=lambda row: sha256(f"drydistill/counterfactual/code/v1/{row['id']}".encode()).digest())
    code = []
    for row in guard_pool:
        if external.check(row.pop("author_reference"), row["tests"]) == "pass":
            code.append(row)
        if len(code) == 16:
            break
    if len(code) != 16:
        raise ValueError("Missing independently executable program tests")
    return groups[0], groups[1] + code


def freeze():
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    tok = Tokenizer.from_file(settings["tokenizer"])
    discovery, development = sealed_rows()

    def pack(rows, max_new=None):
        packed = []
        for row in rows:
            text, limit = prompt(row, settings)
            packed.append({"row": row, "input": phase.ids(tok, text), "limit": max_new or limit})
        return packed

    meta = {
        "script_sha256": sha(__file__), "asdiv_sha256": sha(external.ASDIV), "mbpp_sha256": sha(external.old_mbpp.CORPUS),
        "excluded_previous_evaluation_sha256": sha(external.LOCK), "settings_sha256": sha(diagnostic.LOCK),
        "teacher_receipts": {n: sha(receipt(n)) for n in FIT_NAMES}, "construction_limit": CONSTRUCTION_LIMIT,
        "discovery": pack(discovery, DISCOVERY_LIMIT), "screen": pack(development),
        "code_guard": [phase.ids(tok, text) for text in CODE_GUARDS],
        "qualification": "Better completed and raw math than Code, code pass count maintained, macro above both teachers.",
    }
    if LOCK.exists() and read_json(LOCK) != meta:
        raise ValueError("Frozen cohort changed")
    if not LOCK.exists():
        write_json(LOCK, meta)
    return meta, settings, tok


def load(role, device):
    if role in FIT_NAMES:
        return phase.load(role, device)
    manifest = read_json(receipt(role))
    verify(LOCK, manifest["lock_sha256"])
    for file, digest in manifest["shards"].items():
        verify(receipt(role).parent / file, digest)
    model = load_model(receipt(role).parent, device)
    if sum(p.numel() for p in model.parameters()) != 7_298_011_136:
        raise ValueError("Same-size fusion changed the physical budget")
    return model


def generate(model, records, tok, settings):
    items = [(case["row"], case["input"], case["limit"]) for case in records]
    prompts = {case["row"]["id"]: case for case in records}
    cache = max(settings["cache_length"], ((max(len(ids) + limit for _, ids, limit in items) + 63) // 64) * 64)
    witness = WitnessTokenizer(tok)
    rows = []

    def handler(row, text):
        original = prompts[row["id"]].get("prefix", [])
        return early_stop(row, tok.decode(original + list(witness.ids), skip_special_tokens=False) if original else text)

    with decoder_layer_rope():
        dec = Decoder(model, batch=min(settings["batch_size"], len(items)), context=cache)
        preflight = dec.verify(items[0][1][:40])
        for row, text, n, finish in dec.generate(items, settings["stops"], witness, handler):
            generated = list(witness.ids)
            if len(generated) != n or tok.decode(generated, skip_special_tokens=False) != text:
                raise ValueError("The recorded continuation differs from the exact emitted tokens")
            prefix = prompts[row["id"]].get("prefix", [])
            text = tok.decode(prefix + generated, skip_special_tokens=False) if prefix else text
            rows.append({"id": row["id"], "task": row["task"], "text": text, "generated": generated,
                         "finish": finish, "total_new": len(prefix) + n} | score(row, text))
    if len(rows) != len(records) or {r["id"] for r in rows} != set(prompts):
        raise ValueError("The paired generation count changed")
    return rows, preflight


@torch.inference_mode()
def run(stage, role, device):
    locked, settings, tok = freeze()
    torch.cuda.set_device(device)
    outfile = WORK / f"{stage}_{role}.json"
    if outfile.exists():
        raise FileExistsError(outfile)
    model = load(role, device)
    rows, preflight = generate(model, locked[stage], tok, settings)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(outfile, {"lock_sha256": sha(LOCK), "checkpoint_sha256": sha(receipt(role)),
                         "rows": rows, "preflight": preflight})
    print(stage, role, len(rows), sha(outfile), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "discovery", "screen"))
    parser.add_argument("role", nargs="?", choices=SCORED_NAMES)
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.role is None or (args.stage == "discovery" and args.role not in FIT_NAMES):
        parser.error("Missing or invalid model for this stage")
    else:
        run(args.stage, args.role, args.device)
