"""Prospectively score a physical donor-FFN checkpoint against topology-matched parents."""

import argparse
import fcntl
import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_compact_arithmetic_holdout as arithmetic
from scripts import eval_olmo31_independent_compact_code as code36
from scripts import eval_olmo31_native_math_holdout as math
from scripts import eval_olmo31_transport_validation as code24
from scripts.ifeval_run import sha, verify, write_json

HOME = Path("reports/delta_geometry")
REPORT = HOME / "olmo31_teacher_donor_ffn" / "joint_gate"
WORK = Path("/tmp/dry_disutil_20261218/olmo31_teacher_donor_ffn/joint_gate")
LOCK = REPORT / "protocol.json"
DONOR_LOCK = HOME / "olmo31_teacher_donor_development" / "protocol.json"
DONOR_SHA256 = "6f627672b21e0787345aeef52e2a12d60d5d44138dc301a2b30e274ff2620882"
PANELS = {
    "code24": (code24, "2d3aab52fc81231d9c7d428c6d4fb597de0593768818c23233c8a00d4296418d", 24),
    "code36": (code36, "c928e6f937ee3902e99125978f0459d6a1f7542805aaa51bd7db05dc56f87e44", 36),
    "math_fourth": (arithmetic, "b66fa8bf0468779a1ac1c0bb0a597c545806c723d3580a0e21c556373f5d75a5", 36),
}
SLOTS = {"donor_ffn_dense": "role_readout_fit", "donor_ffn_compact": "role_readout_fit_compact"}
CORE = ("code24", "math_fourth")
TOKEN_PROJECTION = "[to_entries[] as $g | $g.value[] | {group:$g.key,id,entry,input_ids}]"
READ = math.read


def project(path, query):
    """Keep only IDs or score flags and never materialize task text in this process."""
    result = subprocess.run(["jq", "-c", query, str(path)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def digest_tokens(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def panel_inputs(name):
    module, lock_sha, n = PANELS[name]
    verify(module.LOCK, lock_sha)
    protocol = READ(module.LOCK)
    verify(module.ROWS, protocol["rows_sha256"])
    rows = project(module.ROWS, TOKEN_PROJECTION)
    groups = {g: [q["id"] for q in rows if q["group"] == g] for g in protocol["groups"]}
    ids = next(iter(groups.values()))
    if (
        len(groups) != 2
        or len(ids) != n
        or len(set(ids)) != n
        or len(rows) != n * 2
        or any(view != ids for view in groups.values())
    ):
        raise ValueError(f"{name} lost exact underlying-task pairing")
    return protocol, rows, ids


def exclusion_audit(all_inputs):
    verify(DONOR_LOCK, DONOR_SHA256)
    manifest = READ(DONOR_LOCK)
    payload = Path(manifest["private_payload"])
    verify(payload, manifest["private_payload_sha256"])
    donor = project(payload, ".future_exclusions")
    function_keys = {n.strip().casefold() for n in donor["underlying_function_names"]}
    case_keys = set(donor["case_ids"])
    token_hash = set(donor["prompt_token_digests"])
    if (
        len(function_keys) != manifest["underlying_functions"]
        or len(case_keys) != manifest["requests"]
        or token_hash != {d["prompt_ids_sha256"] for d in manifest["entries"]}
    ):
        raise ValueError("Anonymous donor evidence disagrees with its fixed exclusions")
    hits = {}
    for name, rows in all_inputs.items():
        ids = {q["id"] for q in rows}
        entries = {q["entry"].strip().casefold() for q in rows if q["entry"] is not None}
        tokens = {digest_tokens(q["input_ids"]) for q in rows}
        hits[name] = {
            "task_id_matches": len(ids & case_keys),
            "function_name_matches": len(entries & function_keys),
            "exact_prompt_token_matches": len(tokens & token_hash),
        }
        if any(hits[name].values()):
            raise ValueError(
                f"Registered donor evidence overlaps {name}; do not reinterpret the frozen score"
            )
    code_entries = [
        {q["entry"].strip().casefold() for q in all_inputs[name]} for name in ("code24", "code36")
    ]
    if set.intersection(*code_entries):
        raise ValueError("Code panels share a named underlying callable")
    return {
        "manifest_sha256": DONOR_SHA256,
        "private_payload_sha256": manifest["private_payload_sha256"],
        "requests": manifest["requests"],
        "underlying_functions": manifest["underlying_functions"],
        "historical_positive_control_requests": sum(
            r["older_weight_transfer_reuse"] for r in manifest["entries"]
        ),
        "code_panel_function_name_overlap": 0,
        "counts_by_panel": hits,
    }


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            p = READ(LOCK)
            for path, digest in p["pins"].items():
                verify(path, digest)
            return p
        data = {name: panel_inputs(name) for name in PANELS}
        reference = data["code24"][0]
        anchors = {r: reference["models"][r] for r in SLOTS.values()}
        for name, (p, _, _) in data.items():
            if p["batch"] != 8 or any(p["models"][r] != v for r, v in anchors.items()):
                raise ValueError(f"Topology-matched references differ on {name}")
        panels = {
            name: {
                "protocol_sha256": sha(module.LOCK),
                "rows_sha256": sha(module.ROWS),
                "ids_sha256": digest_tokens(data[name][2]),
                "n_tasks": n,
                "groups": data[name][0]["groups"],
                "shape": data[name][0]["shape"],
                "seed": data[name][0]["seed"],
                "draws": data[name][0]["draws"],
            }
            for name, (module, _, n) in PANELS.items()
        }
        if data["math_fourth"][0]["noninferiority_lower_pp"] != -5.0:
            raise ValueError("The locked mathematical endpoint changed")
        files = [Path(__file__), DONOR_LOCK]
        for module, _, _ in PANELS.values():
            files.extend((Path(module.__file__), module.LOCK, module.ROWS))
        files.extend(
            (
                Path(math.__file__),
                Path(code36.native.__file__),
                Path(code36.native.official.__file__),
                Path(code36.native.official.BASE.scoring.__file__),
                Path(code36.fmt.__file__),
                Path("src/drydistill/olmo_fixed_shape_decode.py"),
                Path("src/drydistill/olmo_decode.py"),
                Path("src/drydistill/code_test.py"),
                Path("src/drydistill/_isolated_python.py"),
                Path("src/drydistill/width_search.py"),
            )
        )
        p = {
            "pins": {str(path): sha(path) for path in files},
            "panels": panels,
            "models": anchors,
            "primary_slot": "donor_ffn_dense",
            "role_slots": SLOTS,
            "donor_exclusions": exclusion_audit({n: p[1] for n, p in data.items()}),
            "endpoints": {
                "code24_strict": "Paired 95% lower endpoint > 0 percentage points for strict successes "
                "averaged over the two fixed wordings.",
                "code24_robust": "Paired point difference > 0 and 95% lower endpoint >= 0 percentage "
                "points for successes in both wordings of the same function.",
                "math_fourth_strict": "Paired 95% lower endpoint >= -5 percentage points for exact "
                "marked integer with natural EOS, averaged over the two wordings.",
                "code36": "Separately report strict and robust effects. This secondary bank cannot "
                "replace code24 for the primary decision.",
            },
            "scope": "Prospective matched-parent validation for fixed donor FFN artifacts. The dense slot "
            "is primary. The compact slot is a separately labelled transfer check with its own "
            "matched compact parent. Use existing BF16 native B8, stop IDs and scoring rules, and "
            "bootstrap underlying tasks, not individual prompts. Only IDs, SHA digests, and "
            "aggregated score flags are required for analysis. No held-out text, outcome or token "
            "stream may enter construction or candidate selection. Archive replay uses existing "
            "baselines; all new model outputs are kept under the joint evaluation namespace.",
        }
        write_json(LOCK, p)
        return p


def candidate_file(slot):
    return REPORT / "models" / f"{slot}.json"


def register(p, slot, receipt, digest, key):
    source = Path(receipt).resolve(strict=True)
    verify(source, digest)
    artifact = READ(source)["models"][key]
    model = math.model_record(artifact)
    parent = p["models"][p["role_slots"][slot]]
    if (
        model["parameters"] != parent["parameters"]
        or model["metadata"].get("config.json") != parent["metadata"]["config.json"]
        or model["metadata"].get("tokenizer.json") != parent["metadata"]["tokenizer.json"]
    ):
        raise ValueError(
            "Candidate and frozen baseline do not have the same parameter budget, config and tokenizer"
        )
    # The evaluator's normal verification checks the physical shards on registration and again before generation.
    math.verify_model(model, {"models": {math.BASE: parent}})
    path = candidate_file(slot)
    record = {
        "protocol_sha256": sha(LOCK),
        "external": str(source),
        "external_sha256": digest,
        "external_key": key,
        "role": slot,
        "baseline_role": p["role_slots"][slot],
        "model": model,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with (WORK / f"{slot}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if path.exists():
            if READ(path) != record:
                raise ValueError("The prospective role is already registered to a different artifact")
        else:
            write_json(path, record)


def candidate(slot):
    record = READ(candidate_file(slot))
    verify(LOCK, record["protocol_sha256"])
    verify(record["external"], record["external_sha256"])
    if record["role"] != slot or record["baseline_role"] != SLOTS[slot]:
        raise ValueError("Candidate registry changed its prospective role")
    return record["model"]


def run(name, slot, group, gpu):
    protocol, _, _ = panel_inputs(name)
    if group not in protocol["groups"]:
        raise ValueError("Unknown frozen wording")
    model = candidate(slot)
    anchors = protocol | {"models": protocol["models"] | {slot: model}}
    results, raw = REPORT / name, WORK / name
    results.mkdir(exist_ok=True)
    raw.mkdir(exist_ok=True, mode=0o700)
    lease_path = code36.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if name == "math_fourth":

            def resolve(_plan, _role):
                return model, sha(candidate_file(slot))

            with patch.multiple(
                math, REPORT=results, WORK=raw, LOCK=LOCK, ROWS=arithmetic.ROWS, model_for=resolve
            ):
                math.run(anchors, slot, group, gpu)
        else:
            module = PANELS[name][0]
            compact = slot == "donor_ffn_compact"
            with patch.multiple(
                code36,
                REPORT=results,
                WORK=raw,
                LOCK=LOCK,
                ROWS=module.ROWS,
                GROUPS=(group,),
                ROLES=(math.BASE, slot if compact else None, None),
            ):
                code36.run(anchors, slot, gpu)


def readiness(name, slot, use_candidate, protocol):
    module, _, n = PANELS[name]
    role = slot if use_candidate else SLOTS[slot]
    folder = (REPORT / name if use_candidate else module.REPORT) / role
    return [folder / f"{g}_{i:02d}.json" for g in protocol["groups"] for i in range(0, n, protocol["batch"])]


def packet_scores(name, slot, protocol, ids, use_candidate):
    module, _, _ = PANELS[name]
    role = slot if use_candidate else SLOTS[slot]
    registry = candidate_file(slot) if use_candidate else module.LOCK
    anchor = LOCK if use_candidate else module.LOCK
    model = candidate(slot) if use_candidate else protocol["models"][role]
    lock_sha, registry_sha = sha(anchor), sha(registry)
    pins = {str(registry): registry_sha}
    group_rows = {}
    files = iter(readiness(name, slot, use_candidate, protocol))
    for group in protocol["groups"]:
        scores = {}
        for start in range(0, len(ids), protocol["batch"]):
            path = next(files)
            record = READ(path)
            if record["protocol_sha256"] != lock_sha:
                raise ValueError("A packet belongs to another frozen protocol")
            verify(record["raw"], record["sha256"])
            pins[str(path)] = sha(path)
            if name == "math_fourth":
                if record["model_receipt_sha256"] != registry_sha:
                    raise ValueError("Math packet belongs to another registered artifact")
            elif record["model"] != model:
                raise ValueError("Code packet belongs to another physical checkpoint")
            partial = project(record["raw"], "[.[] | {id,correct,strict,finish,joint,single_python_block}]")
            expected = ids[start : start + protocol["batch"]]
            if len(partial) != len(expected) or {q["id"] for q in partial} != set(expected):
                raise ValueError("Scores failed exact frozen task pairing")
            for q in partial:
                strict = q["correct"] and q["finish"] == "eos"
                if q["strict"] != strict:
                    raise ValueError("A strict score drifted from the native execution and EOS witness")
                if name != "math_fourth" and q["joint"] != (strict and q["single_python_block"]):
                    raise ValueError("A code score drifted from the frozen strict format witness")
                scores[q["id"]] = q
        group_rows[group] = scores
    return group_rows, pins


def paired(delta, draws):
    return {
        "delta_pp": float(100 * delta.mean()),
        "ci95_pp": np.quantile(100 * delta[draws].mean(axis=1), (0.025, 0.975)).tolist(),
    }


def score_panel(name, slot):
    protocol, _, ids = panel_inputs(name)
    before, old_pins = packet_scores(name, slot, protocol, ids, False)
    after, new_pins = packet_scores(name, slot, protocol, ids, True)
    key = "strict" if name == "math_fourth" else "joint"
    groups = protocol["groups"]
    a, b = [np.array([[r[g][i][key] for i in ids] for g in groups], dtype=int) for r in (before, after)]
    draws = np.random.default_rng(protocol["seed"]).integers(len(ids), size=(protocol["draws"], len(ids)))
    differences = b - a
    result = {
        "n_tasks": len(ids),
        "by_wording": {
            g: {
                "baseline": int(a[i].sum()),
                "candidate": int(b[i].sum()),
                "gains": int((differences[i] > 0).sum()),
                "losses": int((differences[i] < 0).sum()),
                **paired(differences[i], draws),
            }
            for i, g in enumerate(groups)
        },
        "strict": {
            "baseline": int(a.sum()),
            "candidate": int(b.sum()),
            "gains": int((differences > 0).sum()),
            "losses": int((differences < 0).sum()),
            **paired(differences.mean(axis=0), draws),
        },
        "both_wordings": {
            "baseline": int(a.all(axis=0).sum()),
            "candidate": int(b.all(axis=0).sum()),
            **paired(b.all(axis=0).astype(int) - a.all(axis=0).astype(int), draws),
        },
        "packets": old_pins | new_pins,
    }
    return result


def report(p, slot):
    comparisons, missing = {}, {}
    for name in PANELS:
        protocol, _, _ = panel_inputs(name)
        paths = [
            path for use_candidate in (False, True) for path in readiness(name, slot, use_candidate, protocol)
        ]
        missing[name] = sum(not path.exists() for path in paths)
        if missing[name] == 0:
            comparisons[name] = score_panel(name, slot)
    gate = {"status": "pending primary packets"}
    if all(k in comparisons for k in CORE):
        code, arith = (comparisons[k] for k in CORE)
        flags = {
            "code_strict_positive_lower": code["strict"]["ci95_pp"][0] > 0,
            "code_robust_gain_without_negative_lower": code["both_wordings"]["delta_pp"] > 0
            and code["both_wordings"]["ci95_pp"][0] >= 0,
            "math_strict_noninferior": arith["strict"]["ci95_pp"][0] >= -5,
        }
        gate = {"status": "pass" if all(flags.values()) else "fail", "criteria": flags}
    proof = {
        "protocol_sha256": sha(LOCK),
        "slot": slot,
        "primary_slot": p["primary_slot"],
        "candidate_registration_sha256": sha(candidate_file(slot)),
        "matched_reference": SLOTS[slot],
        "gate": gate,
        "missing_packet_counts": missing,
        "panels": comparisons,
    }
    path = REPORT / f"comparison_{slot}.json"
    write_json(path, proof)
    print(json.dumps({"out": str(path), "sha256": sha(path), "gate": gate, "missing_packet_counts": missing}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("freeze")
    sub.add_parser("status")
    add = sub.add_parser("register")
    add.add_argument("slot", choices=SLOTS)
    add.add_argument("receipt")
    add.add_argument("sha256")
    add.add_argument("key")
    execute = sub.add_parser("run")
    execute.add_argument("panel", choices=PANELS)
    execute.add_argument("slot", choices=SLOTS)
    execute.add_argument("group")
    execute.add_argument("--gpu", required=True, type=int)
    score = sub.add_parser("report")
    score.add_argument("slot", choices=SLOTS)
    args = parser.parse_args()
    p = freeze()
    if args.mode == "freeze":
        print(sha(LOCK), json.dumps(p["donor_exclusions"]), flush=True)
    elif args.mode == "status":
        for slot in SLOTS:
            for name in PANELS:
                panel, _, _ = panel_inputs(name)
                counts = [sum(x.is_file() for x in readiness(name, slot, v, panel)) for v in (False, True)]
                print(slot, name, "baseline/candidate packet counts", *counts, flush=True)
    elif args.mode == "register":
        register(p, args.slot, args.receipt, args.sha256, args.key)
    elif args.mode == "run":
        run(args.panel, args.slot, args.group, args.gpu)
    else:
        report(p, args.slot)


if __name__ == "__main__":
    main()
