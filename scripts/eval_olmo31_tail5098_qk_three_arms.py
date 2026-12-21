"""Enroll the prespecified action, teacher-delta and local-KL exact-budget artifacts."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_tail5098_qk_repair as primary
from scripts.ifeval_run import sha, verify

REPORT, WORK = primary.REPORT / "three_arms", primary.WORK / "three_arms"
LOCK = REPORT / "protocol.json"
READ, native, code = primary.READ, primary.native, primary.code
REPAIR, CONTROL, KL = primary.REPAIR, primary.CONTROL, "kl_5098"
ROLES = (REPAIR, CONTROL, KL)
SOURCE = primary.factorial.STRUCTURAL.parent
SOURCE_FILES = {
    REPAIR: SOURCE / "plane_exchange/checkpoints.json",
    CONTROL: SOURCE / "qk_teacher_delta_planes/checkpoints.json",
    KL: SOURCE / "plane_exchange/checkpoints.json",
}
SOURCE_KEYS = {
    REPAIR: "tail_qk_action_exchange",
    CONTROL: "margin_math31_tail5098_teacher_delta_planes",
    KL: "tail_qk_kl_exchange",
}
TEACHER_SHA = "9da6b34cd03191743d9e5ced93412a6133cac680b519c328c07c32b121c87368"
PARENT_SHA = "bd237e1fca3d37c1fed6e2d5625f5dac47801c3e721cc5000e3e8f700ddbeda0"
MATCHES = (*primary.CONTRASTS, (REPAIR, KL), (KL, CONTROL), (KL, primary.BASE), (KL, primary.LARGER))


def freeze():
    plan = primary.freeze()
    verify(primary.LOCK, PARENT_SHA)
    verify(SOURCE_FILES[CONTROL], TEACHER_SHA)
    record = {
        "protocol_sha256": PARENT_SHA,
        "scorer_sha256": sha(Path(__file__)),
        "roles": {role: {"receipt": str(SOURCE_FILES[role]), "key": SOURCE_KEYS[role]} for role in ROLES},
        "teacher_delta_receipt_sha256": TEACHER_SHA,
        "per_arm_joint_rope_plane_swaps": 256,
        "paired_contrasts": [list(pair) for pair in MATCHES],
        "scope": "Prespecified action, zero-data teacher delta and local KL. The three share exact "
        "per-head Q/K budget, complete margin head and non-Q/K tensors. Both archive references, "
        "case hashes, strict metrics and -5 pp arithmetic retention endpoint stay identical to the primary "
        "protocol. Pair all nine predeclared contrasts by underlying task and report every arm. "
        "No role or checkpoint selection uses evaluation outputs.",
    }
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    primary.factorial.write_once(LOCK, record)
    return plan


def per_head_swaps(pristine, candidate):
    old, new = (READ(Path(x["path"]) / "config.json") for x in (pristine, candidate))
    width = old["hidden_size"] // old["num_attention_heads"]
    if width != 128 or old["num_attention_heads"] != old["num_key_value_heads"]:
        raise ValueError("Unexpected frozen RoPE split layout")
    selected = []
    for side in primary.COMPACT_CONFIG:
        changes = {}
        for layer, (before, after) in enumerate(zip(old[side], new[side], strict=True)):
            original, edited = set(before["keep"]), set(after["keep"])
            for head in range(old["num_attention_heads"]):
                offsets = range(head * width, (head + 1) * width)
                a, b = original.intersection(offsets), edited.intersection(offsets)
                removed, restored = sorted(a - b), sorted(b - a)
                if not removed and not restored:
                    continue
                if (
                    len(removed) != 2
                    or len(restored) != 2
                    or removed[1] - removed[0] != width // 2
                    or restored[1] - restored[0] != width // 2
                ):
                    raise ValueError("Every changed head must replace one complete two-coordinate RoPE plane")
                changes[layer, head] = (removed, restored)
        selected.append(changes)
    if selected[0] != selected[1] or len(selected[0]) != READ(LOCK)["per_arm_joint_rope_plane_swaps"]:
        raise ValueError("Expected identical 256 full-plane substitutions across Q/K")
    return {
        "joint_rope_plane_swaps": len(selected[0]),
        "projection_exact_rows_removed_per_side": 2 * len(selected[0]),
        "projection_exact_rows_restored_per_side": 2 * len(selected[0]),
        "per_head_width_unchanged": True,
    }


def local(suite):
    original = READ(primary.SUITES[suite].LOCK)
    report, work = REPORT / suite, WORK / suite
    lock = report / "protocol.json"
    plan = original | {"parent_repair_sha256": PARENT_SHA, "three_arm_sha256": sha(LOCK)}
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    primary.factorial.write_once(lock, plan)
    return plan, report, work, lock


def register(plan, role, expected_sha):
    path, key = SOURCE_FILES[role], SOURCE_KEYS[role]
    verify(path, expected_sha)
    if role == CONTROL and expected_sha != TEACHER_SHA:
        raise ValueError("Zero-data control identity cannot be changed")
    source = READ(path)
    model = native.model_record(source["models"][key])
    pristine = plan["references"][primary.BASE]
    dose = per_head_swaps(pristine, model)
    audit = primary.audit_model(pristine, primary.tensor_digests(pristine), model, plan)
    physical = {
        "protocol_sha256": sha(LOCK),
        "role": role,
        "source_receipt": str(path.resolve()),
        "source_receipt_sha256": expected_sha,
        "source_key": key,
        "model": model,
        "dose": dose,
        "physical_audit": audit,
    }
    primary.factorial.write_once(REPORT / f"{role}.json", physical)
    for suite in primary.SUITES:
        _, report, _, lock = local(suite)
        proof = {
            "protocol_sha256": sha(lock),
            "model": model,
            "external_receipt": str(path.resolve()),
            "external_sha256": expected_sha,
            "external_key": key,
        }
        primary.factorial.write_once(report / role / "model.json", proof)
    print(role, sha(REPORT / f"{role}.json"), dose, flush=True)


def run(suite, role, group, gpu):
    plan, report, work, lock = local(suite)
    if suite == "code24":
        with patch.multiple(code, REPORT=report, WORK=work, LOCK=lock):
            code.run(plan, role, group, gpu)
    else:
        lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            lease.open("a") as device,
            patch.multiple(native, REPORT=report, WORK=work, LOCK=lock, ROWS=primary.fifth.ROWS),
        ):
            fcntl.flock(device, fcntl.LOCK_EX)
            native.run(plan, role, group, gpu)


def enrolled(role, suite):
    record = READ(REPORT / f"{role}.json")
    verify(LOCK, record["protocol_sha256"])
    verify(record["source_receipt"], record["source_receipt_sha256"])
    receipt = READ(REPORT / suite / role / "model.json")
    if receipt["model"] != record["model"] or receipt["external_sha256"] != record["source_receipt_sha256"]:
        raise ValueError(
            "The registered native packet role differs from its independently audited physical model"
        )


ARCHIVE_COLLECT = primary.collect


def collect(plan, suite, include_new):
    ids, scores, evidence = ARCHIVE_COLLECT(plan, suite, False)
    if not include_new:
        return ids, scores, evidence
    frozen, report, work, lock = local(suite)
    for role in ROLES:
        enrolled(role, suite)
        scores[role] = {}
        for group in primary.GROUPS[suite]:
            values, receipts = primary.factorial.archived.load_group(
                "code24" if suite == "code24" else "fourth",
                role,
                group,
                frozen,
                report,
                work,
                lock,
                primary.SUITES[suite],
            )
            scores[role][group] = values
            evidence.update(receipts)
    return ids, scores, evidence


def report(plan):
    with patch.multiple(primary, collect=collect, CONTRASTS=MATCHES, ARMS=ROLES):
        tables = {suite: primary.summarize(plan, suite, True) for suite in primary.SUITES}
    for table in tables.values():
        for contrast in table["paired"].values():
            contrast["ci95_bonferroni_over_nine_pp"] = contrast.pop("ci95_bonferroni_over_five_pp")
    file = REPORT / "comparison.json"
    primary.factorial.write_once(
        file,
        {
            "protocol_sha256": sha(LOCK),
            "registries": {role: sha(REPORT / f"{role}.json") for role in ROLES},
            "panels": tables,
        },
    )
    print(file, sha(file), flush=True)
    for suite, data in tables.items():
        print(
            suite,
            {role: count["strict"] for role, count in data["counts"].items()},
            data["paired"],
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("freeze")
    sub.add_parser("report")
    bind = sub.add_parser("register")
    bind.add_argument("role", choices=ROLES)
    bind.add_argument("sha256")
    evaluate = sub.add_parser("run")
    evaluate.add_argument("suite", choices=tuple(primary.SUITES))
    evaluate.add_argument("role", choices=ROLES)
    evaluate.add_argument(
        "group", choices=tuple(group for groups in primary.GROUPS.values() for group in groups)
    )
    evaluate.add_argument("--gpu", type=int, required=True)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "register":
        register(plan, args.role, args.sha256)
    elif args.stage == "run":
        if args.group not in primary.GROUPS[args.suite]:
            cli.error("Use an original wording for the selected suite")
        enrolled(args.role, args.suite)
        run(args.suite, args.role, args.group, args.gpu)
    elif args.stage == "report":
        report(plan)
    else:
        print(LOCK, sha(LOCK), flush=True)
