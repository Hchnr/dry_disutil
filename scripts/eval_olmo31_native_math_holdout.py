"""Run the independent arithmetic holdout through the frozen native B8 scorer."""

import argparse
import fcntl
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.width_search import load_variable
from scripts import eval_olmo31_closed_loop_held as native
from scripts import eval_olmo31_output_contract as contract
from scripts import eval_olmo31_paired_format_readout as previous
from scripts import olmo31_math_forward_qk_transfer as qk
from scripts import olmo31_native_math_holdout_cases as author
from scripts.ifeval_run import sha, verify, write_json

REPORT = Path("reports/delta_geometry/olmo31_native_math_holdout")
WORK = Path("/tmp/dry_disutil_20261218/olmo31_native_math_holdout")
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
BASE = "math_forward"
GROUPS = ("math_canonical", "math_reordered")
TEMPLATES = (
    (
        "Solve the following math problem step by step. Give the exact final value on a separate "
        "line headed Answer:.\n\n{question}\n"
    ),
    (
        "{question}\n\nShow the calculations needed to solve this problem. On the last line "
        "write Answer: followed by the exact final number.\n"
    ),
)
OVERLAY = qk.row.REPORT / "length_aligned_sided_qk" / "static_body_overlay"
PRIVATE_WRITE = native.official.linear.controls.panel.probe.safety.reserved.write_private
ROLE_NAME = re.compile(r"[a-z][a-z0-9_]*")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_record(spec):
    folder = Path(spec["path"]).resolve(strict=True)
    shards = spec["shards"]
    if not shards or set(shards) != {p.name for p in folder.glob("*.safetensors")}:
        raise ValueError("Checkpoint shard list must exactly describe all local safetensors")
    metadata = ("config.json", "tokenizer.json", "generation_config.json", "model.safetensors.index.json")
    return {
        "path": str(folder),
        "shards": shards,
        "parameters": spec["parameters"],
        "metadata": {name: sha(folder / name) for name in metadata if (folder / name).is_file()},
    }


def freeze():
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            p = read(LOCK)
            for path, digest in p["pins"].items():
                verify(path, digest)
            verify(ROWS, p["rows_sha256"])
            return p

        official = read(previous.LOCK)
        source = read(contract.LOCK)["models"][BASE]
        dense = model_record(source)
        vocab = Path(dense["path"]) / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(vocab))
        shapes = {group: official["shape"]["official"][group] for group in GROUPS}
        if official["batch"] != 8 or any(shape["cap"] != 2048 for shape in shapes.values()):
            raise ValueError("Native arithmetic guide must retain the physical B8 and 2048-token budget")
        tasks = author.fixtures()
        families = Counter(family for family, *_ in tasks)
        if (
            len(families) != 6
            or set(families.values()) != {6}
            or len({slug for _, slug, _, _ in tasks}) != 36
        ):
            raise ValueError("Expected 36 unique independent problems in six equally sized families")
        encoded = set()
        by_group = {}
        for group, template in zip(GROUPS, TEMPLATES, strict=True):
            by_group[group] = []
            for family, slug, question, answer in tasks:
                prompt = template.format(question=question)
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                if not ids or len(ids) > shapes[group]["prompt_width"] or tuple(ids) in encoded:
                    raise ValueError(f"Independent prompt violates the original fixed layout: {slug}/{group}")
                encoded.add(tuple(ids))
                case = {
                    "id": slug,
                    "family": family,
                    "question": question,
                    "answer": str(answer),
                    "prompt": prompt,
                    "input_ids": ids,
                }
                for value, expected in ((answer, True), (answer + 1, False)):
                    if native.official.judge(group, case, f"Answer: {value}")["correct"] != expected:
                        raise ValueError(f"Native judge failed the integer oracle: {slug}/{group}")
                by_group[group].append(case)

        overlay_receipt = OVERLAY / "physical_audit.json"
        overlay = read(overlay_receipt)
        verify(OVERLAY / "protocol.json", overlay["protocol_sha256"])
        compact = model_record(
            {
                "path": overlay["checkpoint"],
                "parameters": overlay["physical_parameters"],
                "shards": {"model.safetensors": overlay["model_sha256"]},
            }
        )
        pins = (
            Path(__file__),
            Path(author.__file__),
            Path(native.__file__),
            Path(native.official.__file__),
            Path(native.official.BASE.scoring.__file__),
            previous.LOCK,
            contract.LOCK,
            overlay_receipt,
            vocab,
            Path("src/drydistill/generation.py"),
            Path("src/drydistill/olmo_decode.py"),
            Path("src/drydistill/olmo_fixed_shape_decode.py"),
            Path("src/drydistill/width_search.py"),
        )
        PRIVATE_WRITE(ROWS, by_group)
        p = {
            "pins": {str(path): sha(path) for path in pins},
            "rows_sha256": sha(ROWS),
            "batch": 8,
            "stops": official["stops"],
            "shape": shapes,
            "models": {BASE: dense, "compact25": compact},
            "groups": list(GROUPS),
            "families": dict(families),
            "draws": 30000,
            "seed": 712369,
            "noninferiority_lower_pp": -5.0,
            "scope": "Independent arithmetic author did not see fitting inputs or model generations. "
            "Freeze both original wordings, all 36 underlying tasks, exact marked answer with natural EOS, "
            "and the old dense Math-forward reference before evaluating. No panel data or outcomes may be "
            "used for candidate construction, selection or protocol changes. Bootstrap underlying task IDs "
            "jointly across both wordings and require a 95% lower endpoint at or above -5 percentage points.",
        }
        write_json(LOCK, p)
        return p


def verify_model(record, plan):
    root = Path(record["path"])
    if model_record(record) != record:
        raise ValueError("Checkpoint inventory or loader metadata has changed")
    if record["metadata"].get("tokenizer.json") != plan["models"][BASE]["metadata"]["tokenizer.json"]:
        raise ValueError("The external model must preserve the frozen tokenizer bytes")
    for filename, digest in record["shards"].items():
        verify(root / filename, digest)


def register(plan, role, receipt_path, receipt_sha, key, parameters=None):
    if not ROLE_NAME.fullmatch(role) or role in plan["models"]:
        raise ValueError("External role must be a new lowercase identifier")
    receipt_path = Path(receipt_path).resolve(strict=True)
    verify(receipt_path, receipt_sha)
    artifact = read(receipt_path)["models"][key].copy()
    count = artifact.get("parameters", artifact.get("physical_parameters", parameters))
    if type(count) is not int or count <= 0 or (parameters is not None and parameters != count):
        raise ValueError("Expected independently auditable physical parameter count")
    record = model_record(artifact | {"parameters": count})
    verify_model(record, plan)
    folder = REPORT / role
    folder.mkdir(exist_ok=True)
    proof = {
        "protocol_sha256": sha(LOCK),
        "model": record,
        "external_receipt": str(receipt_path),
        "external_sha256": receipt_sha,
        "external_key": key,
    }
    path = folder / "model.json"
    with (folder / "model.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if path.exists():
            if read(path) != proof:
                raise ValueError("A registered role cannot be changed")
        else:
            write_json(path, proof)


def model_for(plan, role):
    if not ROLE_NAME.fullmatch(role):
        raise ValueError("Invalid role identifier")
    if role in plan["models"]:
        return plan["models"][role], sha(LOCK)
    path = REPORT / role / "model.json"
    proof = read(path)
    verify(LOCK, proof["protocol_sha256"])
    verify(proof["external_receipt"], proof["external_sha256"])
    return proof["model"], sha(path)


def packet_paths(role, group, start):
    name = f"{group}_{start:02d}.json"
    return REPORT / role / name, WORK / role / name


def read_result(role, group, start, model_sha, expected_ids):
    path, raw = packet_paths(role, group, start)
    proof = read(path)
    verify(LOCK, proof["protocol_sha256"])
    if proof["model_receipt_sha256"] != model_sha or proof["raw"] != str(raw):
        raise ValueError("Native packet physical checkpoint or path changed")
    verify(raw, proof["sha256"])
    rows = read(raw)
    if len(rows) != len(expected_ids) or {r["id"] for r in rows} != set(expected_ids):
        raise ValueError("Native packet does not match its frozen IDs")
    return rows


@torch.inference_mode()
def run(plan, role, group, gpu):
    cases = read(ROWS)[group]
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    record, receipt_sha = model_for(plan, role)
    verify_model(record, plan)
    root = Path(record["path"])
    cfg = read(root / "config.json")
    compact = any(k in cfg for k in ("compact_query", "compact_key", "compact_value", "intermediate_sizes"))
    loader = load_variable if compact else native.official.BASE.common.load_model
    model = loader(root, device)
    if sum(parameter.numel() for parameter in model.parameters()) != record["parameters"]:
        raise ValueError("Loaded checkpoint parameter inventory differs from its physical receipt")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in cases):
        raise ValueError("Checkpoint changed the fixed token stream")
    (REPORT / role).mkdir(exist_ok=True)
    (WORK / role).mkdir(exist_ok=True, mode=0o700)
    b = plan["batch"]
    for start in range(0, len(cases), b):
        batch = cases[start : start + b]
        path, raw = packet_paths(role, group, start)
        if path.exists():
            read_result(role, group, start, receipt_sha, [q["id"] for q in batch])
            continue
        evaluated = native.packet(model, tok, batch, plan, group)
        PRIVATE_WRITE(raw, evaluated)
        write_json(
            path,
            {
                "protocol_sha256": sha(LOCK),
                "model_receipt_sha256": receipt_sha,
                "raw": str(raw),
                "sha256": sha(raw),
            },
        )
        print(role, group, f"{start + len(batch)}/{len(cases)}", flush=True)


def compare(plan, roles):
    registry = read(ROWS)
    ids = [r["id"] for r in registry[GROUPS[0]]]
    if len(ids) != 36 or any([r["id"] for r in registry[g]] != ids for g in GROUPS):
        raise ValueError("Both arms must be paired over the 36 author task IDs")
    book, evidence = {}, {}
    for role in dict.fromkeys([BASE, *roles]):
        _, digest = model_for(plan, role)
        book[role] = {}
        for group in GROUPS:
            items = registry[group]
            rows = {}
            for start in range(0, len(items), plan["batch"]):
                expected = [r["id"] for r in items[start : start + plan["batch"]]]
                packet = read_result(role, group, start, digest, expected)
                rows.update((r["id"], r) for r in packet)
                path, _ = packet_paths(role, group, start)
                evidence[str(path)] = sha(path)
            book[role][group] = rows
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    base = np.array([[book[BASE][g][key]["strict"] for key in ids] for g in GROUPS], dtype=int)
    output = {}
    for role, groups in book.items():
        a = np.array([[groups[g][key]["strict"] for key in ids] for g in GROUPS], dtype=int)
        diff = 100 * (a - base).mean(axis=0)
        ci = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975]).tolist()
        output[role] = {
            "by_wording": {
                g: {
                    "strict": int(a[n].sum()),
                    "exact_answer": sum(r["correct"] for r in groups[g].values()),
                    "eos": sum(r["finish"] == "eos" for r in groups[g].values()),
                    "gains": int((a[n] > base[n]).sum()),
                    "losses": int((a[n] < base[n]).sum()),
                }
                for n, g in enumerate(GROUPS)
            },
            "both_strict": int(a.all(axis=0).sum()),
            "rate_pct": float(100 * a.mean()),
            "delta_pp": float(diff.mean()),
            "ci95_pp": ci,
            "passes": ci[0] >= plan["noninferiority_lower_pp"],
        }
    name = "_".join(book)
    report = {"protocol_sha256": sha(LOCK), "n_tasks": len(ids), "results": output, "packets": evidence}
    write_json(REPORT / f"comparison_{name}.json", report)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    run_args = sub.add_parser("run")
    run_args.add_argument("role")
    run_args.add_argument("group", choices=GROUPS)
    run_args.add_argument("--gpu", type=int, required=True)
    register_args = sub.add_parser("register")
    register_args.add_argument("role")
    register_args.add_argument("receipt")
    register_args.add_argument("sha256")
    register_args.add_argument("key")
    register_args.add_argument("--parameters", type=int)
    compare_args = sub.add_parser("compare")
    compare_args.add_argument("roles", nargs="*")
    args = parser.parse_args()
    plan = freeze()
    if args.command == "freeze":
        print(sha(LOCK), plan["families"], flush=True)
    elif args.command == "register":
        register(plan, args.role, args.receipt, args.sha256, args.key, args.parameters)
    elif args.command == "compare":
        compare(plan, args.roles)
    else:
        lease_path = native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with lease_path.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            run(plan, args.role, args.group, args.gpu)


if __name__ == "__main__":
    main()
