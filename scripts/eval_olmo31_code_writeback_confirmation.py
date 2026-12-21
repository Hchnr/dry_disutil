"""Sealed, two-completion confirmation for unchanged Math3.1 and physical checkpoints."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill import generation
from drydistill.code_test import check
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo31_ffn_tie_replication as old
from scripts import olmo31_code_writeback_confirmation_cases as author
from scripts.ifeval_run import sha, verify, write_json

REPORT = old.REPORT.parent / "code_writeback_confirmation"
WORK = old.WORK.parent / "code_writeback_confirmation"
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"
READ = old.READ
PRIVATE = old.linear.controls.panel.probe.safety.reserved.write_private
SOURCES = ("math31", "code")
LIMITS = {"math": 2048, "code_signature": 512, "code_alternate": 512}
HISTORICAL = (
    old.linear.controls.panel.CASES,
    old.CASES,
    old.WORK.parent / "winning_prefix_splice/physical_pair/output_rows/prefix_guard/confirmation/cases.json",
    old.WORK.parent / "winning_prefix_splice/lexical_code_branches/functional_forks/zero_based_runs/new_role_pairs/cases.json",
    old.WORK.parent / "reciprocal_late_handoff/novel.json",
    old.WORK.parent / "reciprocal_late_handoff/native_code_completion/cases.json",
    old.WORK.parent / "numeric_counterfactual_transfer/cases.json",
)


def entries(data):
    if isinstance(data, list):
        yield from data
    else:
        for group in data.values():
            yield from entries(group)


def prompt_code(row, group):
    head = row["signature"]
    if group == "code_signature":
        return head + '\n    """' + row["description"] + '\n    """\n'
    request = "# Complete the Python function below by continuing its body.\n"
    return request + head + '\n    """' + row["alternate"] + '\n    """\n'


def code_record(row, group):
    prefix = prompt_code(row, group)
    tests = row["tests"]
    if check(prefix + row["body"], tests) != "pass":
        raise ValueError(f"Reference failed in isolation for {row['id']}/{group}")
    scored = generation.score({"task": "humaneval", "question": prefix, "tests": tests}, row["body"])
    if scored["verdict"] != "pass":
        raise ValueError(f"Reference failed through the completion scorer for {row['id']}/{group}")
    return {"id": row["id"], "family": row["name"], "question": prefix,
            "prompt": prefix, "task": "humaneval", "tests": tests}


def tokenizer(path):
    return Tokenizer.from_file(str(Path(path) / "tokenizer.json"))


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        verify(CASES, plan["cases_sha256"])
        for source, digest in plan["pins"].items():
            verify(Path(source), digest)
        return plan
    archived = READ(old.LOCK)
    tok = {role: tokenizer(archived["sources"][role]["path"]) for role in SOURCES}
    past = [q for path in HISTORICAL for q in entries(READ(path))]
    old_ids = {q["id"] for q in past}
    old_inputs = {tuple(q["input_ids"]) for q in past if "input_ids" in q}
    old_questions = {old.stable_text(q["question"]) for q in past if "question" in q}
    old_names = {m.group(1) for q in past for m in re.finditer(r"(?m)^def (\w+)\(", q.get("question", ""))}
    math = author.arithmetic()
    for q in math:
        q["prompt"] = ("Solve the following math problem step by step. Give the exact final value on a separate "
                       f"line headed Answer:.\n\n{q['question']}\n")
    functions = author.functions()
    if {q["name"] for q in functions} & old_names:
        raise ValueError("A new completion reuses a prior function name")
    safe = old.linear.controls.panel.probe.safety.outside_scope
    if any(safe(q["question"]) for q in math) or any(
        safe(q["description"]) or safe(q["alternate"]) for q in functions
    ):
        raise ValueError("Non-audited scope in confirmation tasks")
    code = [(q, g) for q in functions for g in LIMITS if g.startswith("code")]
    with ThreadPoolExecutor(8) as threads:
        code_rows = dict(zip(((q["id"], g) for q, g in code),
                             threads.map(lambda pair: code_record(*pair), code), strict=True))
    groups = {"math": math} | {g: [code_rows[q["id"], g] for q in functions]
                             for g in LIMITS if g.startswith("code")}
    encoded = set()
    for g, rows in groups.items():
        for q in rows:
            q["input_ids"] = ids = tok["math31"].encode(q["prompt"], add_special_tokens=False).ids
            if ids != tok["code"].encode(q["prompt"], add_special_tokens=False).ids:
                raise ValueError(f"Teacher prompt token mismatch in {q['id']}/{g}")
            key = tuple(ids)
            if not ids or key in encoded or key in old_inputs or q["id"] in old_ids:
                raise ValueError(f"Duplicate confirmation in {q['id']}/{g}")
            if old.stable_text(q["question"]) in old_questions:
                raise ValueError(f"Repeated question in {q['id']}/{g}")
            encoded.add(key)
        rows.sort(key=lambda q: old.order("blind-writeback-v1", q["id"]))
    sizes = {g: len(items) for g, items in groups.items()}
    if sizes != {"math": 32, "code_signature": 14, "code_alternate": 14}:
        raise ValueError(f"Incomplete cohort {sizes}")
    code_width = max(len(q["input_ids"]) for g, rows in groups.items() if g.startswith("code") for q in rows)
    shapes = {}
    for g, rows in groups.items():
        width = code_width if g.startswith("code") else max(len(q["input_ids"]) for q in rows)
        width = ((width + 63) // 64) * 64
        context = ((width + LIMITS[g] + 127) // 128) * 128
        shapes[g] = {"prompt_width": width, "context": context, "cap": LIMITS[g]}
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True, mode=0o700)
    PRIVATE(CASES, groups)
    files = (Path(__file__), Path(author.__file__), Path(old.__file__), old.LOCK, *HISTORICAL,
             Path("src/drydistill/generation.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path("src/drydistill/olmo_decode.py"),
             Path("src/drydistill/olmo_fixed_shape_decode.py"), Path(old.BASE.scoring.__file__))
    spec = {
        "pins": {str(f): sha(f) for f in files}, "cases_sha256": sha(CASES),
        "models": {role: archived["sources"][role] for role in SOURCES},
        "parameters": archived["parameters"], "stops": archived["stops"], "batch": 8,
        "sizes": sizes, "shapes": shapes, "unique_tasks": 46, "reference_test_assertions": sum(
            len(q["tests"]) for q in functions),
        "scope": "Independent author-defined ordinary integer word problems and pure Python function completions. "
                 "Historical case inventories are accessed only for ID, question, tokenizer and function-name "
                 "exclusion, without their outcomes. The pilot's four role-completion tasks are excluded.",
        "primary": "Math strict final exact answer and EOS. Code executes the original source prefix plus "
                   "generated suffix against the same isolated tests in each of two independently worded completion "
                   "formats. No wrapper extraction. Paired code score averages formats per underlying function. "
                   "Equal-domain composite, paired intervals, and each format are reported. A cluster bootstrap "
                   "always shares the underlying problem index and reselects the strongest full teacher in each draw.",
        "seed": 20387411, "draws": 30000,
    }
    write_json(LOCK, spec)
    print(f"Frozen {sizes}, {spec['reference_test_assertions']} unique code assertions, {sha(LOCK)}", flush=True)
    return spec


def source_state(role, path, plan):
    if role in plan["models"]:
        if path is not None:
            raise ValueError("Teacher endpoint cannot be overridden")
        model = plan["models"][role]
    else:
        if path is None:
            raise ValueError("Supply --checkpoint for a standard external checkpoint")
        path = Path(path).resolve()
        shards = sorted(path.glob("*.safetensors"))
        if not shards:
            raise ValueError("Checkpoint has no standard safetensors")
        model = {"path": str(path), "shards": {f.name: sha(f) for f in shards}}
    location = Path(model["path"])
    for f, digest in model["shards"].items():
        if role in plan["models"]:
            verify(location / f, digest)
    return model | {"metadata": {name: sha(location / name) for name in ("config.json", "tokenizer.json")}}


def register(role, path, plan):
    if not re.fullmatch(r"[a-z][a-z_0-9-]*", role):
        raise ValueError("Invalid role")
    proof = REPORT / f"{role}_model.json"
    spec = source_state(role, path, plan)
    receipt = {"protocol_sha256": sha(LOCK), "model": spec}
    if proof.exists():
        if READ(proof) != receipt:
            raise ValueError(f"Physical role {role} changed between packets")
    else:
        write_json(proof, receipt)
    return spec


def grade(group, row, output, finish):
    mode = "math_canonical" if group == "math" else "code_completion"
    score = old.judge(mode, row, output)
    return score | {"strict": score["correct"] and finish == "eos"}


@torch.inference_mode()
def packet(model, tok, group, rows, plan):
    shape = plan["shapes"][group]
    queue = [(q, q["input_ids"], shape["cap"]) for q in rows]
    stop = generation.early_stop if group.startswith("code") else lambda *_: False
    witness = old.BASE.common.WitnessTokenizer(tok)
    pending = []
    with decoder_layer_rope(), ThreadPoolExecutor(8) as pool:
        decoder = FixedShapeDecoder(model, batch=plan["batch"], physical_batch=plan["batch"],
                                    context=shape["context"], max_prompt=shape["prompt_width"])
        if not decoder.layer_rope:
            raise ValueError("Native per-layer rotary tables were not installed")
        for row, output, count, finish in decoder.generate(queue, plan["stops"], witness, stop):
            ids = list(witness.ids)
            if len(ids) != count or tok.decode(ids, skip_special_tokens=False) != output:
                raise ValueError("Native token witness changed")
            pending.append(({"id": row["id"], "tokens": ids, "finish": finish},
                            pool.submit(grade, group, row, output, finish)))
        return [res | future.result() for res, future in pending]


def get(role, group, start, block, spec=None):
    regfile = REPORT / f"{role}_model.json"
    reg = READ(regfile)
    verify(LOCK, reg["protocol_sha256"])
    if spec is not None and reg["model"] != spec:
        raise ValueError(f"Different registered model for {role}")
    proof = READ(REPORT / f"{role}_{group}_{start:02d}.json")
    verify(LOCK, proof["protocol_sha256"])
    verify(regfile, proof["model_receipt_sha256"])
    verify(proof["path"], proof["sha256"])
    rows = READ(proof["path"])
    if sorted(q["id"] for q in block) != sorted(q["id"] for q in rows):
        raise ValueError(f"Incomplete matched packet for {role}/{group}/{start}")
    return rows


def run(role, path, device, groups):
    plan = freeze()
    spec = register(role, path, plan)
    root = Path(spec["path"])
    model = old.BASE.common.load_model(root, device)
    if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
        raise ValueError("Different native parameter budget")
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("Checkpoint did not load in native BF16")
    tok = tokenizer(root)
    cases = READ(CASES)
    for group in groups:
        rows = cases[group]
        if any(q["input_ids"] != tok.encode(q["prompt"], add_special_tokens=False).ids for q in rows):
            raise ValueError("Physical checkpoint prompt coordinates changed")
        for k in range(0, len(rows), plan["batch"]):
            block = rows[k:k + plan["batch"]]
            prefix = f"{role}_{group}_{k:02d}"
            receipt = REPORT / f"{prefix}.json"
            if receipt.exists():
                get(role, group, k, block, spec)
                continue
            output = packet(model, tok, group, block, plan)
            raw = WORK / f"{prefix}.json"
            PRIVATE(raw, output)
            write_json(receipt, {"protocol_sha256": sha(LOCK), "path": str(raw), "sha256": sha(raw),
                                 "model_receipt_sha256": sha(REPORT / f"{role}_model.json"),
                                 "role": role, "group": group, "start": k})
            get(role, group, k, block, spec)
            key = "strict" if group == "math" else "correct"
            print(role, group, k, f"{sum(q[key] for q in output)}/{len(output)}", flush=True)


def score(roles, name):
    plan = freeze()
    cases = READ(CASES)
    table = {}
    by_role = {}
    for role in roles:
        table[role] = {}
        by_role[role] = {}
        for group, rows in cases.items():
            seen = {}
            for k in range(0, len(rows), plan["batch"]):
                seen.update({q["id"]: q for q in get(role, group, k, rows[k:k + plan["batch"]])})
            summary = [seen[q["id"]] for q in rows]
            field = "strict" if group == "math" else "correct"
            order = [q["id"] for q in rows]
            by_role[role][group] = dict(zip(order, (q[field] for q in summary), strict=True))
            table[role][group] = {"n": len(rows), "pass": sum(q[field] for q in summary),
                                  "eos": sum(q["finish"] == "eos" for q in summary),
                                  "length": sum(q["finish"] == "length" for q in summary)}
            if group == "math":
                table[role][group]["raw_correct"] = sum(q["raw_correct"] for q in summary)

    def vector(role, group, ids):
        return np.asarray([by_role[role][group][k] for k in ids], dtype=float)

    math_ids = [q["id"] for q in cases["math"]]
    code_ids = [q["id"] for q in cases["code_signature"]]
    rng = np.random.default_rng(plan["seed"])
    m = rng.integers(len(math_ids), size=(plan["draws"], len(math_ids)))
    c = rng.integers(len(code_ids), size=(plan["draws"], len(code_ids)))
    all_draws, means = {}, {}
    vectors = {}
    for r in roles:
        av = vector(r, "math", math_ids)
        s = vector(r, "code_signature", code_ids)
        p = vector(r, "code_alternate", code_ids)
        bv = (s + p) / 2
        table[r]["code_pair"] = {"both": int(sum(s * p)), "either": int(sum((s + p) > 0))}
        all_draws[r] = (av[m].mean(1) + bv[c].mean(1)) / 2
        means[r] = (av.mean() + bv.mean()) / 2
        vectors[r] = {"math": av, "code_signature": s, "code_alternate": p}

    def comparison(x, y):
        delta = {g: (vectors[x][g] > vectors[y][g]).sum().item() for g in LIMITS}
        reverse = {g: (vectors[x][g] < vectors[y][g]).sum().item() for g in LIMITS}
        return {"net": float(means[x] - means[y]),
                "paired_interval": np.quantile(all_draws[x] - all_draws[y], (0.025, 0.975)).tolist(),
                "wins": delta, "losses": reverse}

    paired = {r: {s: comparison(r, s) for s in roles if r != s} for r in roles}
    teachers = set(SOURCES)
    if teachers <= set(roles):
        strongest = np.maximum(all_draws["math31"], all_draws["code"])
        top = max(means[r] for r in teachers)
        for r in set(roles) - teachers:
            paired[r]["strongest_teacher"] = {
                "net": float(means[r] - top),
                "paired_interval": np.quantile(all_draws[r] - strongest, (0.025, 0.975)).tolist(),
            }
    result = {"protocol_sha256": sha(LOCK), "table": table, "equal_domain": means, "comparisons": paired}
    write_json(REPORT / f"{name}.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze")
    ev = sub.add_parser("run")
    ev.add_argument("--role", required=True)
    ev.add_argument("--checkpoint")
    ev.add_argument("--device", default="cuda:0")
    ev.add_argument("--groups", nargs="+", choices=LIMITS, default=list(LIMITS))
    final = sub.add_parser("score")
    final.add_argument("roles", nargs="+")
    final.add_argument("--name", default="results")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "run":
        run(args.role, args.checkpoint, args.device, args.groups)
    else:
        score(args.roles, args.name)
