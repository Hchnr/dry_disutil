"""Evaluate exact-budget Math3.1 Q/K repair on two native heldout protocols."""

import argparse
import fcntl
import re
from hashlib import sha256
from itertools import combinations
from math import prod
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_body_head_factorial as factorial
from scripts import eval_olmo31_margin_5098_fifth as prior_fifth
from scripts import eval_olmo31_structured_arithmetic_holdout as fifth
from scripts.ifeval_run import sha, verify

REPORT, WORK = factorial.REPORT / "qk_repair_transfer", factorial.WORK / "qk_repair_transfer"
LOCK, REGISTRY = REPORT / "protocol.json", REPORT / "models.json"
REPAIR, CONTROL = "repair_5098", "control_5098"
BASE, LARGER = "pristine_5098", "reference_1612"
ARMS, REFERENCES = (REPAIR, CONTROL), (BASE, LARGER)
N_TASKS = {"code24": 24, "fifth": 36}
code, native, READ = factorial.code, factorial.native, factorial.READ
SUITES = {"code24": code, "fifth": fifth}
GROUPS = {"code24": code.GROUPS, "fifth": native.GROUPS}
CONTRASTS = ((REPAIR, CONTROL), (REPAIR, BASE), (CONTROL, BASE), (REPAIR, LARGER), (CONTROL, LARGER))
MODEL, KEY = factorial.high_base.MODEL, factorial.high_base.KEY
QK_KEY = re.compile(r"model\.layers\.\d+\.self_attn\.[qk]_(proj|norm)\.weight")
COMPACT_CONFIG = ("compact_query", "compact_key")
PINS = {
    factorial.LOCK: prior_fifth.FACT_SHA,
    factorial.REGISTRY: prior_fifth.REG_SHA,
    factorial.REPORT / "factorial.json": "928f00209588f24e7cf38d9af89e1955fda36df4fa0a5ada3ba57b44664fac87",
    factorial.REPORT
    / "code24/protocol.json": "dc12727311f3321b1b2f28150a93d3ec0187a41066cfcdd221985454c1ddd2e1",
    prior_fifth.LOCK: "9f3fe2b90972529d624c267dd04cf3a452174b92e0cf292ac0e21682f9acc9e8",
    prior_fifth.REPORT
    / "comparison.json": "e36698d3ea2dfe65a9e766ec3d46167da568554585c88b4b72da097e1f4e5544",
    code.LOCK: factorial.PINS[code.LOCK],
    code.REPORT / factorial.low_margin.ROLE / "model.json": factorial.PINS[
        code.REPORT / factorial.low_margin.ROLE / "model.json"
    ],
    fifth.LOCK: prior_fifth.ORIGINAL_SHA,
    fifth.REPORT / prior_fifth.BASE / "model.json": prior_fifth.BASE_ROLE_SHA,
}


def references(suite):
    if suite == "code24":
        return {
            BASE: (
                factorial.NEW_ROLES[1],
                factorial.REPORT / suite,
                factorial.WORK / suite,
                factorial.REPORT / suite / "protocol.json",
            ),
            LARGER: (factorial.low_margin.ROLE, code.REPORT, code.WORK, code.LOCK),
        }
    return {
        BASE: (prior_fifth.ROLE, prior_fifth.REPORT, prior_fifth.WORK, prior_fifth.LOCK),
        LARGER: (prior_fifth.BASE, fifth.REPORT, fifth.WORK, fifth.LOCK),
    }


def archived_packet_hashes(suite):
    expected = (
        READ(factorial.REPORT / "factorial.json")["panels"]["code24"]["packets"]
        if suite == "code24"
        else READ(prior_fifth.REPORT / "comparison.json")["packets"]
    )
    original = READ(SUITES[suite].LOCK)
    receipts = {}
    for role, report, _, lock in references(suite).values():
        archived = READ(lock)
        if any(archived[k] != original[k] for k in factorial.FIELDS):
            raise ValueError("A reference used a different native evaluator or input bank")
        for group in GROUPS[suite]:
            for start in range(0, N_TASKS[suite], original["batch"]):
                file = report / role / f"{group}_{start:02d}.json"
                recorded = expected[str(file)]
                verify(file, recorded)
                receipts[str(file)] = recorded
    return receipts


def freeze():
    for path, digest in PINS.items():
        verify(path, digest)
    factorial_proof, physical = READ(factorial.LOCK), READ(factorial.REGISTRY)
    models = {
        BASE: physical["models"]["margin"],
        LARGER: factorial_proof["fixed_models"][factorial.LOW]["margin"],
    }
    head = physical["pair_audit"]["head_sha256_by_role"]["margin"]
    if head != factorial_proof["full_bf16_head_sha256"]["margin"]:
        raise ValueError("Both archives must have the same complete BF16 margin head")
    panels, receipt_pins = {}, {}
    for suite, module in SUITES.items():
        original = READ(module.LOCK)
        verify(module.ROWS, original["rows_sha256"])
        if (
            original["batch"] != 8
            or original["draws"] != 30_000
            or (suite == "fifth" and original["noninferiority_lower_pp"] != -5)
        ):
            raise ValueError("The score bank's native batch or paired bootstrap changed")
        panels[suite] = {key: original[key] for key in factorial.FIELDS} | {
            "n_tasks": N_TASKS[suite],
            "n_wordings": len(GROUPS[suite]),
            "n_deliveries": N_TASKS[suite] * len(GROUPS[suite]),
        }
        receipt_pins.update(archived_packet_hashes(suite))
        for reference, ctx in references(suite).items():
            known = factorial.read_model("code24" if suite == "code24" else "fourth", ctx)
            if known != models[reference]:
                raise ValueError(f"The native {suite} archive role does not match its fixed checkpoint")
    pins = (
        Path(__file__),
        Path(factorial.__file__),
        Path(factorial.archived.__file__),
        Path(native.__file__),
        Path(code.__file__),
        Path(code.previous.__file__),
        Path(fifth.__file__),
    )
    plan = {
        "pins": {str(p): digest for p, digest in PINS.items()} | {str(p): sha(p) for p in pins},
        "references": models,
        "archived_packets": receipt_pins,
        "panels": panels,
        "reserved_candidate_roles": list(ARMS),
        "physical_parameters": factorial.high_base.COUNT,
        "exact_bf16_head_sha256": head,
        "allowed_qk_tensors": QK_KEY.pattern,
        "allowed_compact_config": list(COMPACT_CONFIG),
        "contrasts": [list(pair) for pair in CONTRASTS],
        "math_primary_reference": LARGER,
        "math_secondary_reference": BASE,
        "math_lower_ci_gate_pp": -5.0,
        "scope": "Prespecified repair and fixed control. Parameter budget, complete BF16 LM head, tokenizer, "
        "feed-forward tensors, and all non-Q/K tensors must match the original 5.098 margin checkpoint. "
        "The historical native banks retain all prompt bytes and decoding settings. Code24 strict means "
        "complete verified code with natural EOS; fifth strict means an exact marked integer with natural EOS. "
        "Bootstrap the underlying task with both wordings together using the original 30,000 draws and seed. "
        "Apply a lower 95 percent endpoint of at least -5 pp for fifth arithmetic against the prior 1.612 "
        "margin checkpoint; disclose same-budget retention too. Also report Bonferroni percentile intervals "
        "for five fixed contrasts within each panel. Reused holdouts do not select construction. Candidate "
        "artifacts are bound independently after the development-only fit.",
    }
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    factorial.write_once(LOCK, plan)
    return plan


def qk_config(base, edited):
    a, b = (READ(Path(m["path"]) / "config.json") for m in (base, edited))
    for config in COMPACT_CONFIG:
        old, new = a.pop(config), b.pop(config)
        for old_layer, new_layer in zip(old, new, strict=True):
            keep_old, keep_new = old_layer["keep"], new_layer["keep"]
            others_old = {k: v for k, v in old_layer.items() if k != "keep"}
            others_new = {k: v for k, v in new_layer.items() if k != "keep"}
            if (
                others_old != others_new
                or len(keep_old) != len(keep_new)
                or keep_new != sorted(set(keep_new))
                or min(keep_new) < 0
                or max(keep_new) >= a["hidden_size"]
            ):
                raise ValueError("A compact Q/K layer changed width, rank, legal coordinates or compact mode")
    if a != b:
        raise ValueError("An output-loader field outside the compact Q/K plan changed")
    if {k: v for k, v in base["metadata"].items() if k != "config.json"} != {
        k: v for k, v in edited["metadata"].items() if k != "config.json"
    }:
        raise ValueError("Tokenizer or generation settings changed in a fixed-dose Q/K checkpoint")


def tensor_digests(model):
    path, head, _, _, tensors = factorial.extents(model)
    verify(path, model["shards"][MODEL])
    data_start = head - tensors[KEY]["data_offsets"][0]
    if sum(prod(row["shape"]) for row in tensors.values()) != model["parameters"]:
        raise ValueError("The native BF16 tensor inventory disagrees with the declared parameter budget")
    digests = {}
    with path.open("rb") as file:
        for name, row in tensors.items():
            lower, upper = row["data_offsets"]
            digest = sha256()
            for block in factorial.high_base.region(file, data_start + lower, data_start + upper):
                digest.update(block)
            digests[name] = (row["dtype"], tuple(row["shape"]), digest.hexdigest(), upper - lower)
    return digests


def audit_model(base, base_digest, edited, plan):
    if edited["parameters"] != plan["physical_parameters"]:
        raise ValueError("The repaired model does not have the original 5.098 percent total budget")
    qk_config(base, edited)
    current = tensor_digests(edited)
    if current.keys() != base_digest.keys() or any(
        row[:2] != base_digest[k][:2] for k, row in current.items()
    ):
        raise ValueError("Repair changes the BF16 inventory or shape of a native tensor")
    changed = [name for name, row in current.items() if row != base_digest[name]]
    if any(not QK_KEY.fullmatch(name) for name in changed):
        raise ValueError("A native tensor outside the predeclared Q/K scope changed")
    if current[KEY][2] != plan["exact_bf16_head_sha256"]:
        raise ValueError("The complete BF16 margin head failed exact rehashing")
    return {
        "physical_parameters": edited["parameters"],
        "actual_changed_tensor_keys": changed,
        "exact_output_head_sha256": current[KEY][2],
        "same_tensor_bytes_outside_qk": sum(v[3] for key, v in current.items() if not QK_KEY.fullmatch(key)),
        "same_model_tensor_count": len(current) - len(changed),
        "model_shard_sha256": edited["shards"][MODEL],
        "config_sha256": edited["metadata"]["config.json"],
    }


def register(plan, bindings):
    pristine = plan["references"][BASE]
    baseline = tensor_digests(pristine)
    models, audit, source = {}, {}, {}
    for role, (path, digest, key) in zip(ARMS, bindings, strict=True):
        file = Path(path).resolve(strict=True)
        verify(file, digest)
        model = native.model_record(READ(file)["models"][key])
        models[role] = model
        audit[role] = audit_model(pristine, baseline, model, plan)
        source[role] = {"path": str(file), "sha256": digest, "role": key}
    record = {
        "protocol_sha256": sha(LOCK),
        "models": models,
        "source_receipts": source,
        "physical_audit": audit,
    }
    factorial.write_once(REGISTRY, record)
    print(REGISTRY, sha(REGISTRY), flush=True)
    return record


def local(suite):
    original = READ(SUITES[suite].LOCK)
    receipt = READ(REGISTRY)
    verify(LOCK, receipt["protocol_sha256"])
    for source in receipt["source_receipts"].values():
        verify(source["path"], source["sha256"])
    out, work = REPORT / suite, WORK / suite
    lock = out / "protocol.json"
    plan = original | {
        "models": original["models"] | receipt["models"],
        "repair_protocol_sha256": sha(LOCK),
        "repair_model_registry_sha256": sha(REGISTRY),
    }
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    factorial.write_once(lock, plan)
    return plan, out, work, lock


def run(suite, role, group, gpu):
    plan, report, work, lock = local(suite)
    if suite == "code24":
        with patch.multiple(code, REPORT=report, WORK=work, LOCK=lock):
            code.run(plan, role, group, gpu)
    else:
        lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            lease.open("a") as device,
            patch.multiple(native, REPORT=report, WORK=work, LOCK=lock, ROWS=fifth.ROWS),
        ):
            fcntl.flock(device, fcntl.LOCK_EX)
            native.run(plan, role, group, gpu)


def collect(plan, suite, include_new):
    banks = READ(SUITES[suite].ROWS)
    ids = [row["id"] for row in banks[GROUPS[suite][0]]]
    if len(ids) != N_TASKS[suite] or any([row["id"] for row in banks[g]] != ids for g in GROUPS[suite]):
        raise ValueError("Original underlying tasks must align exactly across both wordings")
    contexts = references(suite)
    if include_new:
        _, report, work, lock = local(suite)
        contexts.update({role: (role, report, work, lock) for role in ARMS})
    evidence, scores = {}, {}
    for arm, (role, report, work, lock) in contexts.items():
        scores[arm] = {}
        for group in GROUPS[suite]:
            scores[arm][group], receipts = factorial.archived.load_group(
                "code24" if suite == "code24" else "fourth",
                role,
                group,
                READ(lock),
                report,
                work,
                lock,
                SUITES[suite],
            )
            if arm in REFERENCES and any(
                plan["archived_packets"].get(key) != val for key, val in receipts.items()
            ):
                raise ValueError("A historical paired source receipt changed since freezing")
            evidence.update(receipts)
    return ids, scores, evidence


def summarize(plan, suite, include_new):
    ids, rows, evidence = collect(plan, suite, include_new)
    groups = GROUPS[suite]
    strict = "joint" if suite == "code24" else "strict"
    outcomes = {
        role: np.array([[every[g][i][strict] for i in ids] for g in groups], dtype=np.int8)
        for role, every in rows.items()
    }
    scope = plan["panels"][suite]
    seed = np.random.default_rng(scope["seed"])
    index = seed.integers(len(ids), size=(scope["draws"], len(ids)))
    contrasts = {}
    for left, right in CONTRASTS if include_new else ((BASE, LARGER),):
        delta = outcomes[left] - outcomes[right]
        effect = 100 * delta.mean(axis=0)
        draws = effect[index].mean(axis=1)
        ci = np.quantile(draws, [0.025, 0.975]).tolist()
        alpha = 0.025 / len(CONTRASTS)
        item = {
            "delta_pp": float(effect.mean()),
            "ci95_pp": ci,
            "ci95_bonferroni_over_five_pp": np.quantile(draws, [alpha, 1 - alpha]).tolist(),
            "gains_losses_by_wording": {
                g: [int((d > 0).sum()), int((d < 0).sum())] for g, d in zip(groups, delta, strict=True)
            },
        }
        if suite == "fifth" and right in REFERENCES:
            item["passes_minus_5_pp"] = ci[0] >= plan["math_lower_ci_gate_pp"]
            item["primary_math_gate"] = right == plan["math_primary_reference"] and left in ARMS
        if suite == "fifth":
            families = [row["family"] for row in READ(fifth.ROWS)[groups[0]]]
            strata = READ(fifth.LOCK)["strata"]
            item["diagnostic_strata_delta_pp"] = {
                name: float(effect[np.array([f in values["families"] for f in families])].mean())
                for name, values in strata.items()
            }
        contrasts[f"{left}_vs_{right}"] = item

    def trajectory(row):
        return row["tokens"], row["finish"]

    exact = {
        f"{left}_vs_{right}": {
            group: sum(
                trajectory(rows[left][group][key]) == trajectory(rows[right][group][key]) for key in ids
            )
            for group in groups
        }
        for left, right in combinations(rows, 2)
    }
    return {
        "n_underlying_tasks": len(ids),
        "n_deliveries": len(ids) * len(groups),
        "wording_order": list(groups),
        "counts": {
            role: {
                "strict": int(a.sum()),
                "both_wordings": int(a.all(axis=0).sum()),
                "by_wording": {
                    group: {
                        "strict": int(a[i].sum()),
                        "correct": sum(rows[role][group][k]["correct"] for k in ids),
                        "natural_eos": sum(rows[role][group][k]["finish"] == "eos" for k in ids),
                    }
                    for i, group in enumerate(groups)
                },
            }
            for role, a in outcomes.items()
        },
        "paired": contrasts,
        "exact_tokens_and_finish_by_wording": exact,
        "packets": evidence,
    }


def publish(plan, include_new):
    path = REPORT / ("comparison.json" if include_new else "archived_references.json")
    data = {
        "protocol_sha256": sha(LOCK),
        "registry_sha256": sha(REGISTRY) if include_new else None,
        "panels": {suite: summarize(plan, suite, include_new) for suite in SUITES},
    }
    factorial.write_once(path, data)
    print(path, sha(path), flush=True)
    for suite, proof in data["panels"].items():
        print(
            suite, {role: row["strict"] for role, row in proof["counts"].items()}, proof["paired"], flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    for name in ("freeze", "archive-report", "report"):
        sub.add_parser(name)
    reg = sub.add_parser("register")
    reg.add_argument("--repair", nargs=3, metavar=("RECEIPT", "SHA", "KEY"), required=True)
    reg.add_argument("--control", nargs=3, metavar=("RECEIPT", "SHA", "KEY"), required=True)
    score = sub.add_parser("run")
    score.add_argument("suite", choices=tuple(SUITES))
    score.add_argument("role", choices=ARMS)
    score.add_argument("group", choices=tuple(group for groups in GROUPS.values() for group in groups))
    score.add_argument("--gpu", required=True, type=int)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.stage == "register":
        register(plan, (args.repair, args.control))
        for suite in SUITES:
            local(suite)
    elif args.stage == "run":
        if args.group not in GROUPS[args.suite]:
            cli.error("Use an original wording from the selected frozen bank")
        run(args.suite, args.role, args.group, args.gpu)
    else:
        publish(plan, include_new=args.stage == "report")
