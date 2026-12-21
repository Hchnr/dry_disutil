"""Independent executable APPS guard for the five frozen blind128 checkpoints."""

import argparse
import fcntl
import gc
from collections import Counter
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_gsm_train_blind128 as blind
from scripts import eval_olmo31_history_preserving_code_merge as history
from scripts import eval_olmo31_sparse_branch_repair as code
from scripts import prepare_olmo31_branch_supervision_expansion as selection
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = blind.REPORT.with_name("independent_apps_code")
WORK = Path("/tmp/dry_disutil_20261218/olmo31_two_row_apps_gate")
LOCK, REGISTRY, RESULT = REPORT / "protocol.json", REPORT / "checkpoints.json", REPORT / "scores.json"
ROLES = ("candidate", "mean_control", "code31", "math31", "fixed_masked")
TEACHERS = ("code31", "math31")
SIZE, SEED, REPLICATES = 80, 202612191922, 10000
SALT = "drydistill/olmo31-two-row-independent-apps-code-guard-20261219-v1"
THRESHOLD_PP = -5.0
read = blind.read


def frozen_cases():
    author = selection.original
    verify(author.SRC, author.SOURCE_SHA)
    subjects, ids = selection.prior_sources()
    for path in (selection.PRIOR, selection.REPORT / "cohorts.json", history.LOCK):
        catalog = read(path)
        root = catalog["test"] if path == history.LOCK else catalog
        listed = [r for rows in root.values() if isinstance(rows, list) for r in rows if "source" in r]
        ids[path] = {r["source"]["source_id"] for r in listed if "source_id" in r["source"]}
        subjects[path] = [r["question"] for r in listed]
    known = set().union(*ids.values())
    upstream = author.jsonl(author.SRC)
    if len(upstream) != 5000 or len({int(r["id"]) for r in upstream}) != 5000:
        raise ValueError("Unexpected APPS identity inventory")
    raw_known = [r for r in upstream if int(r["id"]) in known]
    old_urls = {selection.url_key(r["url"]) for r in raw_known}
    all_blocked = known | {int(r["id"]) for r in upstream if selection.url_key(r["url"]) in old_urls}
    audit_subjects = subjects | {author.SRC: [r["question"] for r in raw_known]}
    baseline = blind.checked()
    tokfile = Path(baseline["canonical_tokenizer"])
    tok = Tokenizer.from_file(str(tokfile))
    with patch.multiple(history, COUNTS=history.COUNTS | {"code": SIZE}, SALT=SALT):
        selected = history.choose_code(audit_subjects, all_blocked, tok)
    if any(r["source"]["source_id"] in all_blocked or selection.url_key(r["source"]["problem_url"]) in old_urls for r in selected):
        raise ValueError("Selected an old problem ID or canonical URL")
    prior = read(history.LOCK)
    caps = {q["cap"] for q in prior["test"]["code"]}
    if len(caps) != 1:
        raise ValueError("Expected one original APPS cap")
    cap = next(iter(caps))
    cases = []
    for row in selected:
        prompt_ids = tok.encode(row["prompt"], add_special_tokens=False).ids
        if len(prompt_ids) + cap > prior["context"] or set(prompt_ids) & set(prior["stops"]):
            raise ValueError("A selected original APPS template exceeds the fixed context")
        if len(prompt_ids) != row["prompt_tokens"]:
            raise ValueError("Selection and grading tokenizer disagree on APPS prompts")
        cases.append(row | {"input_ids": prompt_ids, "cap": cap})
    material = {"dataset": "codeparrot/apps author train, introductory pure callable functions",
                "revision": author.REV, "dataset_sha256": author.SOURCE_SHA, "selection_salt": SALT,
                "number": SIZE, "cases": cases, "batch": prior["batch"], "context": prior["context"],
                "stops": prior["stops"], "cap": cap, "smoke_inputs": prior["smoke_inputs"],
                "canonical_tokenizer": str(tokfile), "excluded_apps_ids": sorted(all_blocked),
                "history_file_count": len(subjects), "historical_known_apps_ids": len(known),
                "historical_canonical_urls": len(old_urls),
                "blind_math_protocol_sha256": sha(blind.LOCK),
                "checkpoints": list(ROLES), "thresholds": {"point_non_negative_vs_fixed_fusion": True,
                   "paired_ci95_low_pp_at_least_vs_best_teacher_and_fixed_fusion": THRESHOLD_PP},
                "metric": "Execute the existing truncated function-completion adjudicator against all chosen official hidden assertions. "
                          "Report executable including a cap, executable with actual EOS, verdict types and cap rate.",
                "analysis": {"paired_resamples": REPLICATES, "seed": SEED,
                             "teacher_comparator": "maximum of both teachers within each item bootstrap replicate"},
                "scope": "New project-held-out callable algorithmic APPS items; the existing pure reference, safety screening, "
                         "function-header, author test conversion and isolated runner stay unchanged. Exclude historical APPS IDs/URLs, "
                         "canonical full and cleaned question, numeric templates, and two shared eight-word pieces. "
                         "Cohort comes from the public author train partition; any teacher pretraining exposure is unknown. "
                         "This is one separate code retention guard, not the original full math/code/general project gate."}
    paths = {Path(__file__), Path(history.__file__), Path(selection.__file__), Path(author.__file__),
             Path(code.__file__), Path(blind.__file__), history.LOCK, blind.LOCK, tokfile, author.SRC,
             Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
             Path("scripts/recover_olmo31_answer_boundary_preflight.py"), Path("scripts/ifeval_rollout_margin.py"),
             Path("scripts/math_rollout_transfer.py"), *subjects}
    material["sources"] = {str(path): sha(path) for path in sorted(paths)}
    return material


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for f, digest in plan["sources"].items():
            verify(Path(f), digest)
        return plan
    if REGISTRY.exists() or WORK.exists() or RESULT.exists():
        raise ValueError("The code text must freeze before physical registration or inference")
    plan = frozen_cases()
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print("APPS gate frozen", sha(LOCK), len(plan["cases"]), len(plan["excluded_apps_ids"]),
          sum(len(r["tests"]) for r in plan["cases"]), flush=True)
    return plan


def register():
    p = freeze()
    _source, original = blind.registry()
    if sha(blind.LOCK) != p["blind_math_protocol_sha256"] or set(original["models"]) != set(ROLES):
        raise ValueError("The official blind128 five-arm registry changed")
    bound = {"protocol_sha256": sha(LOCK), "blind_registry_sha256": sha(blind.MODELS),
             "blind_math_gate_source_sha256": sha(blind.LOCK), "models": original["models"]}
    for role, spec in bound["models"].items():
        path = Path(spec["path"])
        receipt = read(Path(spec["receipt"]))
        if role in ROLES[:2] and (receipt["role"] != role or receipt["parameters"] != blind.independent.PARAMETERS):
            raise ValueError(f"Unexpected staged two-row artifact {role}")
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        if any(tok.encode(case["prompt"], add_special_tokens=False).ids != case["input_ids"] for case in p["cases"]):
            raise ValueError(f"A tokenizer disagreed on the APPS gate for {role}")
    if REGISTRY.exists() and read(REGISTRY) != bound:
        raise ValueError("Cannot alter the five-arm APPS registration after inference")
    if not REGISTRY.exists():
        if WORK.exists() or RESULT.exists():
            raise ValueError("Five arms must register before any inference")
        write_json(REGISTRY, bound)
    print("APPS physical registry", sha(REGISTRY), list(bound["models"]), flush=True)
    return p, bound


def evidence(role, plan, bound):
    path = WORK / f"{role}.json"
    saved = read(path)
    verify(LOCK, saved["protocol_sha256"])
    verify(REGISTRY, saved["registry_sha256"])
    if (saved["model"] != bound["models"][role] or saved["role"] != role
            or Counter(r["id"] for r in saved["rows"]) != Counter(c["id"] for c in plan["cases"])):
        raise ValueError(f"Wrong artifact or coverage for {role}")
    return saved


@torch.inference_mode()
def run_one(plan, bound, role, device):
    output = WORK / f"{role}.json"
    if output.exists():
        evidence(role, plan, bound)
        return
    spec = bound["models"][role]
    root = Path(spec["path"])
    for shard, digest in spec["shards"].items():
        verify(root / shard, digest)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    model = load_model(root, f"cuda:{device}")
    if sum(p.numel() for p in model.parameters()) != blind.independent.PARAMETERS:
        raise ValueError(f"Physical parameter count mismatch: {role}")
    begin = monotonic()
    rows = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
        native = history.native_probe(decoder, plan["smoke_inputs"], role)
        witness = WitnessTokenizer(tok)
        entries = [(q, q["input_ids"], q["cap"]) for q in plan["cases"]]
        print(role, "native APPS ready", len(entries), flush=True)
        for q, text, n, finish in decoder.generate(entries, plan["stops"], witness, lambda *_: False):
            tokens = list(witness.ids)
            if len(tokens) != n or tok.decode(tokens, skip_special_tokens=False) != text or set(tokens) & set(
                plan["stops"]
            ) or (finish == "length") != (n == q["cap"]):
                raise ValueError(f"Invalid natural completion receipt: {role} {q['id']}")
            verdict = code.verdict(q, text)
            rows.append({"id": q["id"], "tokens": tokens, "finish": finish, "verdict": verdict})
            if len(rows) % 20 == 0:
                print(role, "executed", len(rows), "/", len(entries), "pass", sum(v["verdict"] == "pass" for v in rows),
                      flush=True)
    payload = {"protocol_sha256": sha(LOCK), "registry_sha256": sha(REGISTRY), "model": spec,
               "role": role, "device": device, "native_probe": native, "runtime_seconds": monotonic() - begin,
               "rows": rows}
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(output, payload)
    evidence(role, plan, bound)
    print(role, "done", dict(Counter(r["verdict"] for r in rows)), sha(output), flush=True)


def run(roles, index):
    lease = Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease")
    with lease.open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(4)
        torch.cuda.set_device(index)
        free, _ = torch.cuda.mem_get_info(index)
        if free < 22 * 1024**3:
            raise RuntimeError("Insufficient memory for verified native 7B APPS generation")
        plan, bound = register()
        for role in roles:
            run_one(plan, bound, role, index)
            gc.collect()
            torch.cuda.empty_cache()


def report():
    plan, bound = register()
    ids = [r["id"] for r in plan["cases"]]
    raw = {role: {x["id"]: x for x in evidence(role, plan, bound)["rows"]} for role in ROLES}
    draws = np.random.default_rng(SEED).integers(len(ids), size=(REPLICATES, len(ids)))
    stats = {}
    for metric in ("executed", "executed_with_eos", "hit_cap"):
        vals = {}
        for role, rows in raw.items():
            vals[role] = np.array([((rows[k]["finish"] == "length") if metric == "hit_cap" else
                                   rows[k]["verdict"] == "pass" and (metric != "executed_with_eos" or rows[k]["finish"] == "eos"))
                                  for k in ids], dtype=np.int8)
        idx = {k: 100 * a[draws].mean(axis=1) for k, a in vals.items()}
        point = {k: 100 * a.mean() for k, a in vals.items()}
        pairs = {}
        for role in ROLES:
            local = {}
            for base in (*ROLES, "best_teacher"):
                if base == role:
                    continue
                reference = np.maximum(idx[TEACHERS[0]], idx[TEACHERS[1]]) if base == "best_teacher" else idx[base]
                val = max(point[t] for t in TEACHERS) if base == "best_teacher" else point[base]
                item = {"difference_pp": float(point[role] - val),
                        "paired95_pp": np.quantile(idx[role] - reference, (.025, .975)).tolist()}
                if base != "best_teacher":
                    diff = vals[role] - vals[base]
                    item |= {"gains": int((diff > 0).sum()), "losses": int((diff < 0).sum())}
                local[base] = item
            pairs[role] = {"count": int(vals[role].sum()), "percent": float(point[role]), "versus": local}
        stats[metric] = pairs
    selected = stats["executed"]["candidate"]["versus"]
    passes = (selected["fixed_masked"]["difference_pp"] >= 0
              and all(selected[r]["paired95_pp"][0] >= THRESHOLD_PP for r in ("fixed_masked", "best_teacher")))
    payload = {"protocol_sha256": sha(LOCK), "registry_sha256": sha(REGISTRY), "n": len(ids),
               "artifact_sha256": {role: sha(WORK / f"{role}.json") for role in ROLES},
               "statistics": stats, "verdicts": {r: dict(Counter(x["verdict"] for x in a.values())) for r, a in raw.items()},
               "candidate_code_retention_gate": passes,
               "strict_code_superiority_over_both_teachers": selected["best_teacher"]["paired95_pp"][0] > 0}
    write_json(RESULT, payload)
    print("independent APPS counts", {r: stats["executed"][r]["count"] for r in ROLES}, flush=True)
    print("candidate code retention gate", passes, selected, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "register", "run", "report"))
    cli.add_argument("--roles", nargs="+", choices=ROLES)
    cli.add_argument("--device", choices=(3, 5), type=int)
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "register":
        register()
    elif args.action == "report":
        report()
    elif args.roles and args.device is not None:
        run(args.roles, args.device)
    else:
        cli.error("--roles and --device are needed for evaluation")
