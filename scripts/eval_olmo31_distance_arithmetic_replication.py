"""Evaluate independently frozen near/far arithmetic pairs on exact-budget repairs."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from scripts import eval_olmo31_distance_arithmetic_holdout as previous
from scripts.ifeval_run import sha, verify

REPORT = previous.REPORT.with_name("olmo31_distance_arithmetic_replication")
WORK = previous.WORK.with_name(REPORT.name)
LOCK, ROWS, AUTHOR = REPORT / "protocol.json", WORK / "cases.json", WORK / "author.py"
READ = previous.READ
WRITE = previous.qk.factorial.write_once
NATIVE = previous.native
ACTION, PRISTINE, WIDE = previous.REFERENCES
REFERENCES = (ACTION, PRISTINE, WIDE)
FREQUENCY = "frequency_repair_5098"
CONTROL = "matched_control_5098"
JOINT = "joint_repair_5098"
CANDIDATES = (FREQUENCY, CONTROL, JOINT)
FAMILY_UNITS = {
    "carton_capacity_ceiling": "cartons",
    "elapsed_days_with_shutdown": "days",
    "piecewise_meter_tariff": "cents",
    "three_tag_inclusion_exclusion": "members",
}
PREVIOUS_PROTOCOL_SHA = "4c32e7a0ebd3bcc54365314e288719c3b51892ea99e6623a7b97871444b3e418"


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            plan = READ(LOCK)
            for path, digest in plan["pins"].items():
                verify(path, digest)
            verify(ROWS, plan["rows_sha256"])
            return plan

        verify(previous.LOCK, PREVIOUS_PROTOCOL_SHA)
        archive = previous.freeze()
        model_records = {r: archive["models"][r] for r in (NATIVE.BASE, *REFERENCES)}
        vocab = Path(model_records[ACTION]["path"]) / "tokenizer.json"
        verify(vocab, model_records[ACTION]["metadata"]["tokenizer.json"])
        tok = Tokenizer.from_file(str(vocab))
        with patch.multiple(previous, AUTHOR=AUTHOR, FAMILY_UNITS=FAMILY_UNITS):
            banks, counts, distance = previous.make_bank(tok, archive)
        if distance["additional_fact_distance_tokens_range"][0] < 70:
            raise ValueError("Each replication pair must move its necessary facts by at least 70 tokens")
        older = (*previous.OLD, (previous.ROWS, previous.LOCK, PREVIOUS_PROTOCOL_SHA))
        with patch.object(previous, "OLD", older):
            novelty, cohort_sizes = previous.exclude(banks, tok)

        fields = ("batch", "shape", "stops", "groups", "draws", "noninferiority_lower_pp")
        if archive["batch"] != 8 or any(
            s != {"prompt_width": 192, "cap": 2048, "context": 2304}
            for s in archive["shape"].values()
        ):
            raise ValueError("The replication must use the frozen native B8/192/2048 decoder")
        geometry = {field: archive[field] for field in fields}
        files = (
            Path(__file__), AUTHOR, previous.LOCK, previous.ROWS, Path(previous.__file__),
            Path(NATIVE.__file__), Path(NATIVE.native.__file__), vocab,
            Path("src/drydistill/generation.py"), Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/width_search.py"),
        )
        NATIVE.PRIVATE_WRITE(ROWS, banks)
        plan = geometry | {
            "pins": novelty | archive["pins"] | {str(p): sha(p) for p in files},
            "rows_sha256": sha(ROWS),
            "models": model_records,
            "references": list(REFERENCES),
            "candidate_slots": list(CANDIDATES),
            "n_underlying_tasks": 48,
            "n_deliveries_per_model": 96,
            "families": {
                name: {"tasks": size, "exact_unit": FAMILY_UNITS[name]} for name, size in counts.items()
            },
            "token_distance": distance,
            "wording_distance_roles": previous.VIEWS,
            "exclusion_counts": cohort_sizes,
            "prompt_template": NATIVE.TEMPLATES[0],
            "seed": 790371,
            "candidate_primary_endpoint": "paired far strict scores versus fixed action host",
            "candidate_secondary_endpoints": [
                "near strict paired scores",
                "far-minus-near paired interaction",
                "pooled near and far strict scores",
                "explicit integer correctness and natural EOS separately",
                "each fixed candidate versus 1.612% same-head reference",
                "frequency and joint repair each versus the independently fixed matched control if present",
            ],
            "scope": (
                "Independently authored original arithmetic pairs with identical facts, distractor, question "
                "and token count. The two factual paragraphs exchange positions to shift the required "
                "facts away from the question. Keep prompts, labels, outputs and aggregate results out of "
                "candidate construction and selection. Preserve the original B8 free-generation "
                "geometry and exact integer plus natural EOS criterion. Pair by underlying task, use one "
                "seed for 30,000 stratification-free paired bootstrap draws, report every evaluated arm, "
                "and require at least -5 percentage points at the pooled 95% lower endpoint for the "
                "same-head wider-reference noninferiority comparison."
            ),
        }
        WRITE(LOCK, plan)
        return plan


def register(plan, role, path, digest, key):
    artifact = Path(path).resolve(strict=True)
    verify(artifact, digest)
    record = NATIVE.model_record(READ(artifact)["models"][key])
    parent = plan["models"][ACTION]
    if record["parameters"] != parent["parameters"] or any(
        record["metadata"][k] != parent["metadata"][k]
        for k in ("tokenizer.json", "generation_config.json")
    ):
        raise ValueError("A replication candidate changed the physical parameter budget or shared frontend")
    expected_head = READ(previous.qk.LOCK)["exact_bf16_head_sha256"]
    retained = previous.qk.tensor_digests(record)[previous.qk.KEY]
    if retained[0] != "BF16" or retained[2] != expected_head:
        raise ValueError("A replication candidate must keep the original full BF16 readout byte-identical")
    NATIVE.register(plan, role, artifact, digest, key, parent["parameters"])
    print(role, sha(REPORT / role / "model.json"), flush=True)


def gather(plan, role, ids):
    _, digest = NATIVE.model_for(plan, role)
    evidence, endpoints = {}, {}
    for group in NATIVE.GROUPS:
        result = {}
        for start in range(0, len(ids), plan["batch"]):
            lanes = ids[start : start + plan["batch"]]
            rows = NATIVE.read_result(role, group, start, digest, lanes)
            result.update((row["id"], row) for row in rows)
            public, private = NATIVE.packet_paths(role, group, start)
            if private.stat().st_mode & 0o777 != 0o600:
                raise ValueError("Private raw generation escaped the frozen file-mode boundary")
            evidence[str(public)] = sha(public)
        ordered = [result[ident] for ident in ids]
        endpoints[group] = {
            "strict": [row["strict"] for row in ordered],
            "explicit_correct": [row["correct"] for row in ordered],
            "natural_eos": [row["finish"] == "eos" for row in ordered],
        }
        if endpoints[group]["strict"] != [
            ok and eos for ok, eos in zip(
                endpoints[group]["explicit_correct"], endpoints[group]["natural_eos"], strict=True
            )
        ]:
            raise ValueError("Stored strict grade differs from correct value and natural EOS")
    return {
        key: np.array([endpoints[g][key] for g in NATIVE.GROUPS], dtype=int)
        for key in endpoints[NATIVE.GROUPS[0]]
    }, evidence


def paired(diff, draws):
    values = 100 * np.array(diff, dtype=float)
    return {"delta_pp": float(values.mean()),
            "ci95_pp": np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()}


def compare(plan, cohorts):
    roles = (*REFERENCES, *cohorts)
    banks = READ(ROWS)
    ids = [row["id"] for row in banks[NATIVE.GROUPS[0]]]
    if len(ids) != plan["n_underlying_tasks"] or any(
        [r["id"] for r in banks[g]] != ids for g in NATIVE.GROUPS
    ):
        raise ValueError("The replication must use identical ordered IDs in both distance conditions")

    endpoints, counts, evidence = {}, {}, {}
    for role in roles:
        endpoints[role], receipts = gather(plan, role, ids)
        evidence |= receipts
        counts[role] = {
            key: {previous.VIEWS[g]: int(matrix[i].sum()) for i, g in enumerate(NATIVE.GROUPS)}
            for key, matrix in endpoints[role].items()
        }
        counts[role]["strict_both_distances"] = int(endpoints[role]["strict"].all(axis=0).sum())

    comparisons = [(ACTION, PRISTINE), (ACTION, WIDE), (PRISTINE, WIDE)]
    comparisons += [(role, reference) for role in cohorts for reference in REFERENCES]
    comparisons += [
        (role, CONTROL) for role in (FREQUENCY, JOINT)
        if role in cohorts and CONTROL in cohorts
    ]
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    effects = {}
    for left, right in comparisons:
        delta = endpoints[left]["strict"] - endpoints[right]["strict"]
        pooled = paired(delta.mean(axis=0), draws)
        effects[f"{left}_vs_{right}"] = {
            "strict": {
                "near": paired(delta[0], draws),
                "far": paired(delta[1], draws),
                "pooled": pooled,
                "far_minus_near": paired(delta[1] - delta[0], draws),
                "gains_losses": {
                    previous.VIEWS[g]: [int((d > 0).sum()), int((d < 0).sum())]
                    for g, d in zip(NATIVE.GROUPS, delta, strict=True)
                },
            },
        }
        if right == WIDE:
            effects[f"{left}_vs_{right}"]["passes_wider_minus_5"] = (
                pooled["ci95_pp"][0] >= plan["noninferiority_lower_pp"]
            )

    comparisons_name = "_".join(cohorts) if cohorts else "references"
    output = REPORT / f"comparison_{comparisons_name}.json"
    WRITE(output, {
        "protocol_sha256": sha(LOCK), "task_count": len(ids), "counts": counts,
        "paired": effects, "packets": evidence,
    })
    print(output, sha(output), counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("freeze")
    enrollment = sub.add_parser("register")
    enrollment.add_argument("role", choices=CANDIDATES)
    enrollment.add_argument("receipt")
    enrollment.add_argument("digest")
    enrollment.add_argument("key")
    score = sub.add_parser("run")
    score.add_argument("role", choices=(*REFERENCES, *CANDIDATES))
    score.add_argument("group", choices=NATIVE.GROUPS)
    score.add_argument("--gpu", type=int, required=True)
    paired_score = sub.add_parser("compare")
    paired_score.add_argument("--candidates", nargs="*", choices=CANDIDATES, default=[])
    args = parser.parse_args()
    plan = freeze()
    with patch.multiple(NATIVE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=ROWS):
        if args.mode == "run":
            lease = NATIVE.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
            with lease.open("a") as resource:
                fcntl.flock(resource, fcntl.LOCK_EX | fcntl.LOCK_NB)
                torch.set_num_threads(4)
                NATIVE.run(plan, args.role, args.group, args.gpu)
        elif args.mode == "register":
            register(plan, args.role, args.receipt, args.digest, args.key)
        elif args.mode == "compare":
            selected = set(args.candidates)
            compare(plan, tuple(r for r in CANDIDATES if r in selected))
        else:
            print(LOCK, sha(LOCK), plan["token_distance"], flush=True)


if __name__ == "__main__":
    main()
