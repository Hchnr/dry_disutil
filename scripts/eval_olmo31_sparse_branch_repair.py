"""Freeze and execute independent code trials for a sparse token-branch repair."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_compact_guarded_readout as prior
from scripts.audit_olmo31_compact_code_forks import first_difference
from scripts.compression_nll import load_checkpoint
from scripts.eval_olmo31_fusion_independent_domains import CODE_SUFFIX
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = prior.REPORT.parent / "branch_supervision"
WORK = prior.WORK.parent / "olmo31_sparse_branch_repair"
COHORTS, LOCK = REPORT / "cohorts.json", REPORT / "protocol.json"
PROBE, RECEIPTS = REPORT / "fit_probe.json", REPORT / "checkpoints.json"
FIT_FORKS = WORK / "fit_forks.json"
HEAD = "lm_head.weight"
BATCH, CONTEXT, CAP, FIRST_LIMIT = 12, 896, 384, 96
ROLES = ("compact", "dense", "repair", "control")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked():
    plan = read(LOCK)
    for filename, digest in plan["files"].items():
        verify(Path(filename), digest)
    return plan


def freeze():
    if LOCK.exists():
        return checked()
    dataset = read(COHORTS)
    if not {"schema_version", "fit", "blind"} <= dataset.keys():
        raise ValueError("Missing cohort specification")
    cases = [case for split in ("fit", "blind") for case in dataset[split]]
    for key in ("id", "prompt", "prompt_sha256"):
        if len({case[key] for case in cases}) != len(cases):
            raise ValueError(f"Code trials share {key}")
    if min(len(dataset[split]) for split in ("fit", "blind")) < 24:
        raise ValueError("Each split needs at least 24 executable problems")
    models = read(prior.LOCK)["models"]
    models = {"compact": models["fixed_masked"], "dense": models["code31"]}
    tokenizer_path = Path(models["compact"]["path"]) / "tokenizer.json"
    verify(Path(models["dense"]["path"]) / tokenizer_path.name, sha(tokenizer_path))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for case in cases:
        actual = hashlib.sha256(case["prompt"].encode()).hexdigest()
        if actual != case["prompt_sha256"]:
            raise ValueError(f"Prompt fingerprint changed for {case['id']}")
        if len(tokenizer.encode(case["prompt"], add_special_tokens=False).ids) > CONTEXT - CAP:
            raise ValueError(f"Too long for the frozen context: {case['id']}")
        if check(case["reference"], case["tests"]) != "pass":
            raise ValueError(f"Reference execution failed: {case['id']}")
    sources = [
        Path(__file__),
        Path("scripts/fit_olmo31_sparse_branch_repair.py"),
        Path("scripts/compression_nll.py"),
        Path("src/drydistill/code_test.py"),
        Path("src/drydistill/_isolated_python.py"),
        Path("src/drydistill/olmo_decode.py"),
        prior.LOCK,
        prior.PROBE,
        COHORTS,
        tokenizer_path,
        *(Path(model["path"]) / "config.json" for model in models.values()),
    ]
    plan = {
        "files": {str(path): sha(path) for path in sources},
        "models": models,
        "guard": str(prior.WORK / "fixed_masked_features.pt"),
        "tokenizer": str(tokenizer_path),
        "stops": [100257, 100265],
        "batch": BATCH,
        "context": CONTEXT,
        "new_tokens": CAP,
        "first_difference_limit": FIRST_LIMIT,
        "cohorts": {split: [c["id"] for c in dataset[split]] for split in ("fit", "blind")},
        "fit": {
            "eligible": "correct dense and failing compact, branch before token 96 and on both trajectories",
            "causal": "force own or dense first divergent token, then freely generate the same unused budget; "
            "own execution must fail, dense forced execution must pass, and the dense forced prefix alone "
            "must fail. Capture only branch states where compact still ranks its own token first.",
            "guard": "project away fixed math fit states then check the independent math shadow NLL",
            "min_branches": 2,
            "gap_bonus": 0.125,
            "ridge": 0.005,
            "max_relative_row_l2": 0.02,
            "math_shadow_nll_allowance": 0.005,
            "control": "fixed seeded random directions in the same protected complement, same token rows, "
            "match BF16 realized row and total update energy",
        },
        "statistic": "paired bootstrap over all blind problems versus compact, dense and the equal-dose control",
        "authorization": "Never use blind model outputs or tests to select the fit support or choose settings",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print(sha(LOCK), {key: len(value) for key, value in plan["cohorts"].items()}, flush=True)
    return plan


def cases(split, tokenizer=None):
    examples = read(COHORTS)[split]
    if tokenizer is None:
        return examples
    return [
        (case, tokenizer.encode(case["prompt"], add_special_tokens=False).ids, CAP)
        for case in examples
    ]


def specification(plan, role):
    if role in plan["models"]:
        entry = plan["models"][role]
        return Path(entry["path"]), entry["shards"]["model.safetensors"], entry["parameters"]
    receipts = read(RECEIPTS)
    verify(LOCK, receipts["protocol_sha256"])
    verify(PROBE, receipts["fit_probe_sha256"])
    entry = receipts["models"][role]
    return Path(entry["path"]), entry["weights_sha256"], entry["parameters"]


def load_model(plan, role, device):
    path, digest, parameters = specification(plan, role)
    verify(path / "model.safetensors", digest)
    verify(path / "tokenizer.json", plan["files"][plan["tokenizer"]])
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    model = load_checkpoint(path, device)
    if sum(parameter.numel() for parameter in model.parameters()) != parameters:
        raise ValueError("Physical parameter count differs from the registered checkpoint")
    return model, digest


def verdict(case, completion):
    return check(case["prompt"] + CODE_SUFFIX.split(completion, maxsplit=1)[0], case["tests"])


def generate(model, plan, tokenizer, items, role):
    witness = WitnessTokenizer(tokenizer)
    rows = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
        for case, output, _, finish in decoder.generate(
            items, plan["stops"], witness, lambda _case, _text: False
        ):
            rows.append(
                {"id": case["id"], "verdict": verdict(case, output), "finish": finish,
                 "tokens": list(witness.ids)}
            )
            if len(rows) % 16 == 0:
                print(role, len(rows), len(items), flush=True)
    return rows


@torch.inference_mode()
def run(split, role, device):
    plan = checked()
    if split == "fit" and role not in plan["models"]:
        raise ValueError("Candidates are evaluated independently on the blind cohort")
    destination = WORK / f"{split}_{role}.json"
    if destination.exists():
        raise FileExistsError(destination)
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    model, digest = load_model(plan, role, device)
    rows = generate(model, plan, tokenizer, cases(split, tokenizer), role)
    if Counter(row["id"] for row in rows) != Counter(plan["cohorts"][split]):
        raise ValueError("Incomplete or duplicated code executions")
    write_json(destination, {"protocol_sha256": sha(LOCK), "weights_sha256": digest, "rows": rows})
    print(role, split, dict(Counter(row["verdict"] for row in rows)), sha(destination), flush=True)


def read_results(plan, split, role):
    path = WORK / f"{split}_{role}.json"
    data = read(path)
    verify(LOCK, data["protocol_sha256"])
    if data["weights_sha256"] != specification(plan, role)[1]:
        raise ValueError("Results refer to the wrong weights")
    if Counter(row["id"] for row in data["rows"]) != Counter(plan["cohorts"][split]):
        raise ValueError("Incomplete or duplicated code executions")
    return {row["id"]: row for row in data["rows"]}


@torch.inference_mode()
def fit_forks(device):
    plan = checked()
    if FIT_FORKS.exists():
        raise FileExistsError(FIT_FORKS)
    compact, dense = (read_results(plan, "fit", role) for role in ROLES[:2])
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    model, digest = load_model(plan, "compact", device)
    witness = WitnessTokenizer(tokenizer)
    eligible, counts = [], Counter()
    for case, prompt, _ in cases("fit", tokenizer):
        own, ref = compact[case["id"]], dense[case["id"]]
        counts[str((own["verdict"] == "pass", ref["verdict"] == "pass"))] += 1
        if own["verdict"] == "pass" or ref["verdict"] != "pass":
            continue
        first = first_difference(own["tokens"], ref["tokens"])
        if first is None or first >= plan["first_difference_limit"]:
            continue
        eligible.append((case, prompt, own["tokens"][:first + 1], ref["tokens"][:first + 1]))
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
        outcomes = {}
        for role, column in (("compact", 2), ("dense", 3)):
            forced = {row[0]["id"]: row[column] for row in eligible}
            items = [(case, prompt + forced[case["id"]], CAP - len(forced[case["id"]]))
                     for case, prompt, _, _ in eligible]
            results = {}
            for case, _, _, finish in decoder.generate(
                items, plan["stops"], witness, lambda _case, _text: False
            ):
                prefix = forced[case["id"]]
                full = prefix + list(witness.ids)
                results[case["id"]] = {
                    "ids": full,
                    "finish": finish,
                    "prefix_verdict": verdict(case, tokenizer.decode(prefix, skip_special_tokens=False)),
                    "verdict": verdict(case, tokenizer.decode(full, skip_special_tokens=False)),
                }
            outcomes[role] = results
        features, records = {}, []
        captured = []
        hook = model.lm_head.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
        try:
            for case, prompt, own_prefix, dense_prefix in eligible:
                key = case["id"]
                old_arm, dense_arm = (outcomes[role][key] for role in ROLES[:2])
                old, target = own_prefix[-1], dense_prefix[-1]
                common = prompt + own_prefix[:-1]
                logits = decoder.prefill([common], [0])[0].float()
                hidden = captured.pop()[0].cpu().clone()
                top = int(logits.argmax())
                supported = (old_arm["verdict"] != "pass" and dense_arm["verdict"] == "pass"
                             and dense_arm["prefix_verdict"] != "pass" and top == old)
                if supported:
                    features[key] = hidden
                records.append({
                    "id": key, "first_token": len(own_prefix), "compact_token": old,
                    "dense_token": target, "compact_top_token": top, "pre_repair_gap": float(logits[old] - logits[target]),
                    "dense_rank": 1 + int((logits > logits[target]).sum()),
                    "compact_replay_matches": old_arm["ids"] == compact[key]["tokens"],
                    "compact_arm": old_arm["verdict"], "dense_arm": dense_arm["verdict"],
                    "dense_prefix_alone": dense_arm["prefix_verdict"], "supported": supported,
                })
        finally:
            hook.remove()
    path = WORK / "fit_forks.pt"
    torch.save(features, path)
    write_json(FIT_FORKS, {
        "protocol_sha256": sha(LOCK), "weights_sha256": digest, "features_sha256": sha(path),
        "sources": {r: sha(WORK / f"fit_{r}.json") for r in ROLES[:2]}, "fit_pass_patterns": counts,
        "rows": records,
    })
    print("eligible", len(eligible), "supported", len(features), counts, flush=True)


def report():
    plan = checked()
    order = plan["cohorts"]["blind"]
    arms = {role: read_results(plan, "blind", role) for role in ROLES}
    outcomes = {role: np.array([rows[i]["verdict"] == "pass" for i in order]) for role, rows in arms.items()}
    values = np.stack(list(outcomes.values())).astype(float)
    _, draws = bootstrap({"code": values}, 10_000, 20261219)
    sampled = draws["code"]
    comparisons = {}
    for index, role in enumerate(ROLES):
        if role == "repair":
            continue
        diff = outcomes["repair"].astype(int) - outcomes[role]
        comparisons[role] = {
            "gained": int((diff == 1).sum()), "lost": int((diff == -1).sum()),
            "difference_pp": 100 * float(diff.mean()),
            "ci95_pp": np.quantile(sampled[2] - sampled[index], [0.025, 0.975]).tolist(),
        }
    counts = {role: int(ys.sum()) for role, ys in outcomes.items()}
    output = {
        "protocol_sha256": sha(LOCK), "checkpoint_receipt_sha256": sha(RECEIPTS),
        "raw_sha256": {role: sha(WORK / f"blind_{role}.json") for role in ROLES},
        "n": len(order), "pass": counts, "repair_vs": comparisons,
        "rows": [{"id": i, "passed": {role: arms[role][i]["verdict"] == "pass" for role in ROLES}}
                 for i in order],
    }
    write_json(REPORT / "scores.json", output)
    print({"pass": counts, "repair_vs": comparisons}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("freeze")
    runner = command.add_parser("run")
    runner.add_argument("split", choices=("fit", "blind"))
    runner.add_argument("role", choices=ROLES)
    runner.add_argument("device")
    command.add_parser("forks").add_argument("device")
    command.add_parser("report")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    elif args.command == "run":
        run(args.split, args.role, args.device)
    elif args.command == "forks":
        fit_forks(args.device)
    else:
        report()


if __name__ == "__main__":
    main()
