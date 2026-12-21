"""Cross two exact BF16 heads with three frozen OLMo checkpoint bodies."""

import argparse
import fcntl
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import eval_olmo31_compact_arithmetic_holdout as fourth
from scripts import eval_olmo31_margin_transport_larger_fourth as low_margin
from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_projected_axes_matched as archived
from scripts import eval_olmo31_projected_larger_fourth as low_two_line
from scripts import eval_olmo31_transport_validation as code
from scripts import export_olmo31_tail5098_head_pair as high_base
from scripts.ifeval_run import sha, verify, write_json

REPORT = high_base.REPORT.with_name("body_head_factorial")
WORK = high_base.WORK.with_name(REPORT.name)
LOCK, REGISTRY, PHYSICAL = (
    REPORT / name for name in ("protocol.json", "structural_models.json", "archive_physical.json")
)
STRUCTURAL = high_base.REPORT.with_name("tail5098_math31_transplant") / "checkpoints.json"
LOW = "math31_1612"
BASE = "olmo_base_5098"
HIGH = "math31_5098"
HEADS = ("two_line", "margin")
BODIES = (LOW, BASE, HIGH)
NEW_ROLES = ("two_line_math31_tail5098", "margin_math31_tail5098")
SUITES = {"fourth": fourth, "code24": code}
GROUPS = {"fourth": native.GROUPS, "code24": code.GROUPS}
N_TASKS = {"fourth": 36, "code24": 24}
FIELDS = ("batch", "stops", "shape", "groups", "draws", "seed", "rows_sha256")
READ = high_base.READ
PINS = {
    code.LOCK: "2d3aab52fc81231d9c7d428c6d4fb597de0593768818c23233c8a00d4296418d",
    fourth.LOCK: "b66fa8bf0468779a1ac1c0bb0a597c545806c723d3580a0e21c556373f5d75a5",
    low_two_line.LOCK: "66811a7054fc20f21187883ec3c132af87099b348dca2e4eb156b5e7bb714bd4",
    low_margin.LOCK: "3daeb7c1c3ca10d7b4cd777a3c3c6f681a8a37edc1df1617679be7eb17ccd8ae",
    high_base.LOCK: "e7fd41829b05c16d31cd819e3cafb57de434f1a9ad721f0d12e33dcd90918d1b",
    high_base.RECEIPT: "4b140bccdbc0eaf2591153d9f1aa0c433176230a35d51ef23cfad73e63baf9ea",
    high_base.REPORT / "code24/protocol.json": "de21ad0f00ca5de54970855ec22ebba97c987e07b173102a8a82a5323170437d",
    high_base.REPORT
    / "fourth/protocol.json": "2dd4e6d15d9d73fec21c7bc4f8b73ae2184e58879e166816e54914a9d4f8d0ae",
    code.REPORT / "role_readout_fit_larger_compact/model.json": (
        "6fd1f719291b7b859a965b4d460277421727ef0578de2d9316488cb76be58d90"
    ),
    code.REPORT
    / low_margin.ROLE
    / "model.json": "00d9990cd539ba3bbfe25c9bdb702a37fd11e4f249b1a2317172f148c6aa1b2b",
}
COUNTS = {LOW: high_base.SOURCE_COUNT, BASE: high_base.COUNT, HIGH: high_base.COUNT}
HEAD_DIGESTS = dict(zip(HEADS, (high_base.HEADS[key] for key in high_base.ROLES), strict=True))


def archived_contexts(suite):
    tail_report, tail_work = high_base.REPORT / suite, high_base.WORK / suite
    tail_lock = tail_report / "protocol.json"
    pair = {BASE: [(key, tail_report, tail_work, tail_lock) for key in high_base.ROLES]}
    if suite == "fourth":
        pair[LOW] = [
            (low_two_line.BASE, low_two_line.REPORT, low_two_line.WORK, low_two_line.LOCK),
            (low_margin.ROLE, low_margin.REPORT, low_margin.WORK, low_margin.LOCK),
        ]
    else:
        pair[LOW] = [
            (key, code.REPORT, code.WORK, code.LOCK)
            for key in ("role_readout_fit_larger_compact", low_margin.ROLE)
        ]
    return pair


def read_model(suite, context):
    role, report, work, lock = context
    prior = READ(lock)
    instrumentation = {"REPORT": report, "WORK": work, "LOCK": lock}
    if suite == "fourth":
        with patch.multiple(native, **instrumentation):
            return native.model_for(prior, role)[0]
    with patch.multiple(code, **instrumentation):
        return code.registered(prior, role)


def identity(suite, context):
    role, _, _, lock = context
    original = READ(SUITES[suite].LOCK)
    historic = READ(lock)
    if any(historic[key] != original[key] for key in FIELDS):
        raise ValueError(f"Native input, decoding or resampling differs for archive role {role}")
    return read_model(suite, context)


def fixed_models():
    contexts = archived_contexts("fourth")
    models = {}
    for body, context in contexts.items():
        expected = archived_contexts("code24")[body]
        models[body] = {head: identity("fourth", ctx) for head, ctx in zip(HEADS, context, strict=True)}
        for head, ctx in zip(HEADS, expected, strict=True):
            if models[body][head] != identity("code24", ctx):
                raise ValueError(
                    "The historical arithmetic and code packets use different physical checkpoints"
                )
    source = READ(high_base.RECEIPT)
    verify(high_base.LOCK, source["protocol_sha256"])
    if models[BASE] != {
        head: native.model_record(source["models"][key])
        for head, key in zip(HEADS, high_base.ROLES, strict=True)
    }:
        raise ValueError("The historical high-compression roles differ from their source-admitted pair")
    return models


def cell(body, head):
    return f"{body}/{head}"


def contrasts():
    result = {f"head_on_{body}": {cell(body, "margin"): 1, cell(body, "two_line"): -1} for body in BODIES}
    for right in (BASE, LOW):
        for head in HEADS:
            result[f"{HIGH}_minus_{right}_at_{head}"] = {cell(HIGH, head): 1, cell(right, head): -1}
        result[f"head_interaction_{HIGH}_minus_{right}"] = result[f"head_on_{HIGH}"] | {
            key: -value for key, value in result[f"head_on_{right}"].items()
        }
    return result


def write_once(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / f"{path.parent.name}_{path.stem}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if path.exists():
            if READ(path) != record:
                raise ValueError(f"Existing frozen record has independent content: {path}")
        else:
            write_json(path, record)


def freeze():
    for path, digest in PINS.items():
        verify(path, digest)
    models = fixed_models()
    protocols = {}
    for suite, module in SUITES.items():
        original = READ(module.LOCK)
        verify(module.ROWS, original["rows_sha256"])
        if original["batch"] != 8:
            raise ValueError("The factorial requires the original physical B8 banks")
        protocols[suite] = {key: original[key] for key in FIELDS}
    dependencies = (
        Path(__file__),
        Path(archived.__file__),
        Path(native.__file__),
        Path(code.__file__),
        Path(code.previous.__file__),
        Path(high_base.__file__),
    )
    plan = {
        "pins": {str(path): digest for path, digest in PINS.items()}
        | {str(path): sha(path) for path in dependencies},
        "original_panels": protocols,
        "fixed_models": models,
        "body_counts": COUNTS,
        "full_bf16_head_sha256": HEAD_DIGESTS,
        "reserved_receipt": str(STRUCTURAL),
        "reserved_model_roles": list(NEW_ROLES),
        "contrasts": contrasts(),
        "diagnostic_control": "A fixed budget comparison requires identical names/dtypes/shapes for every tensor "
        "in the two realized 5.098 percent bodies. Compressed coordinates can come from different original weights.",
        "scope": "Cross exact two-line and margin heads with Math3.1 1.612 percent, OLMo Base 5.098 percent, "
        "and the paired Math3.1 5.098 percent bodies. Existing Code24 and fourth math reuse the original "
        "complete batches and packet evidence. Pair both wordings jointly by original task. Primary summaries "
        "are native strict labels, two-sided paired 95 percent intervals, and simultaneous Bonferroni percentile "
        "intervals over the nine fixed contrasts within each full panel. Body contrasts compare the realized "
        "checkpoints, including their lineage and compression-map transfer. Preserve archive protocols and "
        "avoid any outcomes in physical construction or enrollment.",
    }
    write_once(LOCK, plan)
    return plan


def extents(model):
    folder = Path(model["path"])
    if set(model["shards"]) != {high_base.MODEL}:
        raise ValueError("The matched factorial requires one complete native BF16 shard per cell")
    file = folder / high_base.MODEL
    start, end, shape, inventory = high_base.overlay.head_extent(file)
    if any(value["dtype"] != "BF16" for value in inventory.values()):
        raise ValueError("Any mixed precision would confound the physical body comparison")
    return file, start, end, shape, inventory


def audit_pair(body, models, tokenizer):
    if any(model["parameters"] != COUNTS[body] for model in models.values()) or (
        models["two_line"]["metadata"] != models["margin"]["metadata"]
        or models["two_line"]["metadata"]["tokenizer.json"] != tokenizer
    ):
        raise ValueError("The pair changes parameter count, tokenizer or loader config when swapping heads")
    extent = {head: extents(model) for head, model in models.items()}
    l, lo, hi, shape, header = extent["two_line"]
    r, rlo, rhi, right_shape, right_header = extent["margin"]
    if (lo, hi, shape, header) != (rlo, rhi, right_shape, right_header):
        raise ValueError("Same-body head assignment changed the model layout")
    original, edited, unchanged = high_base.audit_body(l, r, lo, hi)
    if {head: next(iter(m["shards"].values())) for head, m in models.items()} != {
        "two_line": original,
        "margin": edited,
    }:
        raise ValueError("The measured native shards disagree with frozen physical identities")
    for head, (path, start, stop, _, _) in extent.items():
        digest = sha256()
        with path.open("rb") as stream:
            for data in high_base.region(stream, start, stop):
                digest.update(data)
        if digest.hexdigest() != HEAD_DIGESTS[head]:
            raise ValueError(f"Complete BF16 vocabulary head changed for {body}/{head}")
    return {
        "parameters": COUNTS[body],
        "head_bytes": hi - lo,
        "unchanged_shard_bytes_outside_head": unchanged,
        "head_sha256_by_role": HEAD_DIGESTS,
        "actual_model_sha256": {"two_line": original, "margin": edited},
    }


def audit_archives(plan):
    if PHYSICAL.exists():
        record = READ(PHYSICAL)
        verify(LOCK, record["protocol_sha256"])
        return record
    tokenizer = plan["fixed_models"][BASE]["two_line"]["metadata"]["tokenizer.json"]
    record = {
        "protocol_sha256": sha(LOCK),
        "pair_audits": {
            body: audit_pair(body, models, tokenizer) for body, models in plan["fixed_models"].items()
        },
    }
    write_once(PHYSICAL, record)
    return record


def tensor_shapes(model):
    *_, inventory = extents(model)
    return {key: (entry["dtype"], entry["shape"]) for key, entry in inventory.items()}


def register(plan, digest):
    verify(STRUCTURAL, digest)
    physical = READ(STRUCTURAL)
    if set(physical["models"]) != set(NEW_ROLES):
        raise ValueError("The physical artifact must be the two predeclared Math3.1 high-compression cells")
    spec = {
        head: native.model_record(physical["models"][role])
        for head, role in zip(HEADS, NEW_ROLES, strict=True)
    }
    original = plan["fixed_models"][BASE]["two_line"]
    if tensor_shapes(original) != tensor_shapes(spec["two_line"]):
        raise ValueError("Base and Math3.1 at 5.098 percent do not match every named tensor width")
    evidence = audit_pair(HIGH, spec, original["metadata"]["tokenizer.json"])
    record = {
        "protocol_sha256": sha(LOCK),
        "receipt_sha256": digest,
        "models": spec,
        "pair_audit": evidence,
        "same_5098_tensor_shapes": True,
    }
    write_once(REGISTRY, record)
    return record


def local(suite):
    original = READ(SUITES[suite].LOCK)
    model_receipt = READ(REGISTRY)
    verify(LOCK, model_receipt["protocol_sha256"])
    verify(STRUCTURAL, model_receipt["receipt_sha256"])
    report, work = REPORT / suite, WORK / suite
    lock = report / "protocol.json"
    plan = original | {
        "models": original["models"]
        | {role: model_receipt["models"][head] for head, role in zip(HEADS, NEW_ROLES, strict=True)},
        "factorial_protocol_sha256": sha(LOCK),
        "physical_registry_sha256": sha(REGISTRY),
    }
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_once(lock, plan)
    return plan, report, work, lock


def run(suite, role, group, gpu):
    plan, report, work, lock = local(suite)
    if suite == "code24":
        with patch.multiple(code, REPORT=report, WORK=work, LOCK=lock):
            code.run(plan, role, group, gpu)
    else:
        lease_path = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with (
            lease_path.open("a") as device,
            patch.multiple(native, REPORT=report, WORK=work, LOCK=lock, ROWS=fourth.ROWS),
        ):
            fcntl.flock(device, fcntl.LOCK_EX)
            native.run(plan, role, group, gpu)


def collect(suite, include_new):
    banks = READ(SUITES[suite].ROWS)
    groups = GROUPS[suite]
    ids = [row["id"] for row in banks[groups[0]]]
    if len(ids) != N_TASKS[suite] or any([row["id"] for row in banks[g]] != ids for g in groups):
        raise ValueError("All original IDs must align exactly across both wordings")
    contexts = archived_contexts(suite)
    if include_new:
        _, report, work, lock = local(suite)
        contexts[HIGH] = [(role, report, work, lock) for role in NEW_ROLES]
    book, packets = {}, {}
    for body, ctx in contexts.items():
        for head, (role, report, work, lock) in zip(HEADS, ctx, strict=True):
            key = cell(body, head)
            book[key] = {}
            for group in groups:
                data, evidence = archived.load_group(
                    suite, role, group, READ(lock), report, work, lock, SUITES[suite]
                )
                book[key][group] = [data[i] for i in ids]
                packets.update(evidence)
    return groups, ids, book, packets


def compare_suite(plan, suite, include_new):
    groups, ids, book, evidence = collect(suite, include_new)
    metric = "joint" if suite == "code24" else "strict"
    scores = {
        key: np.array([[row[metric] for row in by_group[g]] for g in groups], dtype=np.int8)
        for key, by_group in book.items()
    }
    counts = {}
    for key, a in scores.items():
        counts[key] = {
            "strict": int(a.sum()),
            "both_wordings": int(a.all(axis=0).sum()),
            "by_wording": {
                g: {
                    "strict": int(a[i].sum()),
                    "correct": sum(row["correct"] for row in book[key][g]),
                    "natural_eos": sum(row["finish"] == "eos" for row in book[key][g]),
                }
                for i, g in enumerate(groups)
            },
        }
    settings = plan["original_panels"][suite]
    index = np.random.default_rng(settings["seed"]).integers(len(ids), size=(settings["draws"], len(ids)))
    alpha = 0.025 / len(plan["contrasts"])
    estimates = {}
    for label, coefficients in plan["contrasts"].items():
        if not coefficients.keys() <= scores.keys():
            continue
        delta = sum(scores[name] * coefficient for name, coefficient in coefficients.items())
        per_task = 100 * delta.mean(axis=0)
        sample = per_task[index].mean(axis=1)
        result = {
            "delta_pp": float(per_task.mean()),
            "ci95_pp": np.quantile(sample, [0.025, 0.975]).tolist(),
            "ci95_bonferroni_pp": np.quantile(sample, [alpha, 1 - alpha]).tolist(),
            "by_wording_delta_pp": {g: float(100 * delta[i].mean()) for i, g in enumerate(groups)},
        }
        if len(coefficients) == 2:
            result["gains_losses_by_wording"] = {
                g: [int((d > 0).sum()), int((d < 0).sum())] for g, d in zip(groups, delta, strict=True)
            }
        estimates[label] = result

    def sequence(row):
        return row["tokens"], row["finish"]

    exact = {
        f"{left}_vs_{right}": {
            g: sum(sequence(a) == sequence(b) for a, b in zip(book[left][g], book[right][g], strict=True))
            for g in groups
        }
        for left, right in combinations(book, 2)
    }
    return {
        "n_tasks": len(ids),
        "wording_order": list(groups),
        "strict_metric": metric,
        "counts": counts,
        "paired": estimates,
        "exact_tokens_and_finish_by_wording": exact,
        "packets": evidence,
    }


def report(plan, include_new):
    audit_archives(plan)
    name = "factorial" if include_new else "archived_four_cells"
    output = {
        "protocol_sha256": sha(LOCK),
        "archive_physical_sha256": sha(PHYSICAL),
        "structural_registry_sha256": sha(REGISTRY) if include_new else None,
        "panels": {suite: compare_suite(plan, suite, include_new) for suite in SUITES},
    }
    path = REPORT / f"{name}.json"
    write_once(path, output)
    print(path, sha(path), flush=True)
    for suite, data in output["panels"].items():
        print(suite, {key: row["strict"] for key, row in data["counts"].items()}, data["paired"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    stages.add_parser("archive-report")
    stages.add_parser("report")
    bind = stages.add_parser("register")
    bind.add_argument("sha256")
    evaluate = stages.add_parser("run")
    evaluate.add_argument("suite", choices=tuple(SUITES))
    evaluate.add_argument("role", choices=NEW_ROLES)
    evaluate.add_argument("group", choices=tuple(group for groups in GROUPS.values() for group in groups))
    evaluate.add_argument("--gpu", required=True, type=int)
    args = cli.parse_args()
    plan = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    elif args.stage == "archive-report":
        report(plan, include_new=False)
    elif args.stage == "register":
        register(plan, args.sha256)
        for suite in SUITES:
            local(suite)
        print(REGISTRY, sha(REGISTRY), flush=True)
    elif args.stage == "run":
        if args.group not in GROUPS[args.suite]:
            cli.error("Use an original wording from the selected panel")
        run(args.suite, args.role, args.group, args.gpu)
    else:
        report(plan, include_new=True)


if __name__ == "__main__":
    main()
