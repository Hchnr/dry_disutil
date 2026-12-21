"""Measure one frozen OLMo 3.1 fusion and both teachers on independent questions."""

import argparse
import ast
import base64
import json
import pickletools
import re
import zlib
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.code_test import check
from drydistill.generation import prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_math500_teacher_complementarity as math500
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.eval_math_delta_gsm1k import tokens_with_numbers_masked
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

PARENT = REPORTS / "olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar"
REPORT = PARENT / "independent_domains"
LOCK = REPORT / "protocol.json"
RESULTS = Path("results/ifeval_fusion/olmo31_fixed_scalar_independent_domains")
LBPP = Path("data/diagnostics/lbpp_python_054f32b.parquet")
LBPP_REV = "054f32b5c7a168003d230e34288f689955fd9866"
LBPP_SHA = "0627ff529d8467154fe38478ae009655f5fea1b097bc25914f586fe894a80b9d"
ROLES = ("fixed_masked", "code31", "math31")
SALT = "drydistill/olmo31-fixed-scalar/sealed-independent-v1"
CAPS = {"math": 1536, "code": 512}
MAX_CASES, MIN_CASES, BATCH = 128, 80, 12
PARAMETERS = 7_298_011_136
CODE_SUFFIX = re.compile(r"\n(?:assert\b|# Example\b|if __name__\b|print\(|```)")


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def question_fields(item):
    if isinstance(item, dict):
        for key, value in item.items():
            if key in {"question", "problem", "prompt"} and isinstance(value, str):
                yield value
            elif isinstance(value, (dict, list)):
                yield from question_fields(value)
    elif isinstance(item, list):
        for value in item:
            yield from question_fields(value)


def history():
    sources = math500.overlap_sources()
    for name in ("mbpp_diag", "humaneval"):
        file = Path(f"data/diagnostics/{name}.jsonl")
        sources[file] = [row["question"] for row in jsonl(file)]
    for folder in (Path("configs"), REPORTS):
        for path in sorted(folder.rglob("*.json")):
            if path in sources or REPORT in path.parents:
                continue
            if folder == REPORTS and not any(
                tag in path.stem for tag in ("protocol", "plan", "selection", "lock", "design", "manifest")
            ):
                continue
            questions = list(question_fields(read(path)))
            if questions:
                sources[path] = questions
    return sources


def math_case(item, settings):
    numeric = item["answer"].strip()
    if not math500.LABEL.fullmatch(numeric):
        return None
    box = math500.REFERENCE_BOX.match(item["solution"], item["solution"].rfind(r"\boxed{"))
    if box is None or Fraction(box["value"].replace(",", "")) != Fraction(numeric.replace(",", "")):
        return None
    row = {
        "id": item["unique_id"],
        "task": "gsm_diag",
        "question": item["problem"],
        "answer": numeric,
        "level": item["level"],
        "subject": item["subject"],
    }
    return row | {"prompt": prompt(row, settings)[0]}


def lbpp_field(item, name):
    binary = zlib.decompress(base64.b64decode(item[name], validate=True))
    ops = list(pickletools.genops(binary))
    names = [op.name for op, _, _ in ops]
    if (
        len(names) != 5
        or names[:2] != ["PROTO", "FRAME"]
        or names[2] not in {"BINUNICODE", "SHORT_BINUNICODE"}
        or names[3:] != ["MEMOIZE", "STOP"]
        or ops[-1][2] != len(binary) - 1
    ):
        raise ValueError(f"Unexpected LBPP string encoding for {name}")
    return json.loads(ops[2][1])


def code_case(item):
    tests = lbpp_field(item, "test_list")
    source = lbpp_field(item, "completion")
    setup = lbpp_field(item, "test_setup")
    if not isinstance(tests, list) or not tests or any(not isinstance(test, str) for test in tests):
        return None
    try:
        signature = ast.parse(item["signature"] + "\n    pass").body
        setup_nodes = ast.parse(setup).body
    except SyntaxError:
        return None
    if len(signature) != 1 or not isinstance(signature[0], ast.FunctionDef) or signature[0].decorator_list:
        return None
    fn = signature[0]
    # The sandbox already shares the candidate's namespace with the assertions.
    imports = [node for node in setup_nodes if isinstance(node, ast.ImportFrom) and node.module == "code"]
    if len(imports) != 1 or [(name.name, name.asname) for name in imports[0].names] != [(fn.name, None)]:
        return None
    setup = ast.unparse(
        ast.Module(body=[node for node in setup_nodes if node not in imports], type_ignores=[])
    )
    tests = ([setup] if setup else []) + tests
    if check(source, tests) != "pass":
        return None
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg):
        if arg is not None:
            arg.annotation = None
    args = ast.unparse(fn.args)
    question = item["instruction"].strip()
    comments = "\n".join("# " + line for line in question.splitlines())
    return {
        "id": item["task_id"],
        "question": question,
        "task": "lbpp_python",
        "tests": tests,
        "prompt": f"{comments}\n\ndef {fn.name}({args}):\n",
    }


def checkpoint_sources():
    models = {}
    for role in ROLES[1:]:
        receipt, shards = math500.source_files(role)
        models[role] = {"path": str(receipt.parent), "shards": shards, "receipt": str(receipt)}
    receipt = PARENT / "fixed_masked.json"
    fixed = read(receipt)
    if fixed["parameters"] != PARAMETERS:
        raise ValueError("The fixed fusion is not the registered same-size model")
    path = Path(fixed["path"])
    verify(path / "config.json", fixed["config_sha256"])
    verify(path / "tokenizer.json", fixed["tokenizer_sha256"])
    models[ROLES[0]] = {
        "path": str(path),
        "shards": {"model.safetensors": fixed["weights_sha256"]},
        "receipt": str(receipt),
    }
    return models


def checked():
    plan = read(LOCK)
    for path, digest in plan["source_hashes"].items():
        verify(Path(path), digest)
    return plan


def freeze():
    if LOCK.exists():
        return checked()
    verify(math500.DATA, math500.DATA_SHA256)
    verify(LBPP, LBPP_SHA)
    originals = history()
    observed = {diagnostic.words(question) for texts in originals.values() for question in texts if question}
    shapes = {tokens_with_numbers_masked(seq) for seq in observed}
    blocked = set().union(*(diagnostic.grams(seq) for seq in observed))
    historical_count = len(observed)
    settings = read(diagnostic.LOCK)["archived_code_settings"]["config"]
    models = checkpoint_sources()
    tok_paths = {role: Path(model["path"]) / "tokenizer.json" for role, model in models.items()}
    toks = {role: Tokenizer.from_file(str(path)) for role, path in tok_paths.items()}
    tok = toks["code31"]
    vocab = tok.get_vocab_size()
    aliases = {i for i in range(vocab) if any(t.id_to_token(i) != tok.id_to_token(i) for t in toks.values())}
    if vocab != 100_278 or any(t.get_vocab_size() != vocab for t in toks.values()) or len(aliases) != 11:
        raise ValueError("Tokenizer revisions or aliases changed")
    if aliases & set(settings["stops"]):
        raise ValueError("Teachers disagree on the stop token")
    original_math, original_code = jsonl(math500.DATA), pq.read_table(LBPP).to_pylist()
    if len(original_math) != 500 or len({row["unique_id"] for row in original_math}) != 500:
        raise ValueError("Unexpected MATH-500 contents")
    if sorted(row["task_id"] for row in original_code) != [f"lbpp/python/{i:03d}" for i in range(162)]:
        raise ValueError("Unexpected author LBPP Python split")
    canary = next(row for row in original_code if row["task_id"] == "lbpp/python/042")
    if canary["title"] != "canary_check":
        raise ValueError("Unexpected LBPP canary identity")
    original_code = [row for row in original_code if row is not canary]
    cohorts, rejected = {}, {}
    for domain, inventory, id_key, question_key, prepare in (
        ("math", original_math, "unique_id", "problem", lambda item: math_case(item, settings)),
        ("code", original_code, "task_id", "instruction", code_case),
    ):
        cohorts[domain], rejected[domain] = [], Counter()
        for item in sorted(
            inventory, key=lambda row: sha256(f"{SALT}/{domain}/{row[id_key]}".encode()).digest()
        ):
            seq = diagnostic.words(item[question_key])
            shape, grams = tokens_with_numbers_masked(seq), diagnostic.grams(seq)
            if seq in observed or shape in shapes or grams & blocked:
                rejected[domain]["historical_or_within_cohort_overlap"] += 1
                continue
            row = prepare(item)
            if row is None:
                rejected[domain]["reference_or_answer_ineligible"] += 1
                continue
            ids = tok.encode(row["prompt"], add_special_tokens=False).ids
            if any(
                t.encode(row["prompt"], add_special_tokens=False).ids != ids for t in toks.values()
            ) or aliases & set(ids):
                raise ValueError(f"Tokenizer mismatch on {row['id']}")
            cohorts[domain].append({"row": row, "input": ids})
            observed.add(seq)
            shapes.add(shape)
            blocked.update(grams)
            if len(cohorts[domain]) == MAX_CASES:
                break
        if len(cohorts[domain]) < MIN_CASES:
            raise ValueError(
                f"Only {len(cohorts[domain])} eligible questions in {domain}: {rejected[domain]}"
            )
    context = max(CAPS[k] + len(c["input"]) for k, rows in cohorts.items() for c in rows)
    files = {
        Path(__file__),
        math500.DATA,
        LBPP,
        diagnostic.LOCK,
        *originals,
        *tok_paths.values(),
        Path(math500.__file__),
        Path(diagnostic.__file__),
        Path("scripts/eval_math_delta_gsm1k.py"),
        Path("scripts/math_rollout_transfer.py"),
        *(Path(model["receipt"]) for model in models.values()),
        *(Path(model["path"]) / "config.json" for model in models.values()),
        *(
            Path("src/drydistill") / name
            for name in (
                "generation.py",
                "generation_report.py",
                "olmo_decode.py",
                "olmo_rope.py",
                "code_test.py",
                "_isolated_python.py",
            )
        ),
    }
    plan = {
        "salt": SALT,
        "batch": BATCH,
        "context": (context + 63) // 64 * 64,
        "caps": CAPS,
        "dataset_revisions": {"math500": math500.REVISION, "lbpp_python": LBPP_REV},
        "models": models,
        "historical_normalized_questions": historical_count,
        "number_masked_and_8gram_overlap": True,
        "recorded_rejections_before_cutoff": rejected,
        "cohorts": cohorts,
        "stops": settings["stops"],
        "tokenizer": str(tok_paths["code31"]),
        "reserved_aliases": sorted(aliases),
        "primary": "Equal weight of MATH-500 last explicit scalar and real EOS, and LBPP author assertions all pass; "
        "compare to strongest single teacher in every paired bootstrap draw.",
        "secondary": "MATH-500 original numeric scoring, math and code against their respective best teachers, "
        "teacher correct-answer union. LBPP prompt contains instruction and the public unannotated callable signature only.",
        "source_hashes": {str(path): sha(path) for path in sorted(files)},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print(
        sha(LOCK),
        {domain: len(rows) for domain, rows in cohorts.items()},
        dict(rejected),
        plan["context"],
        flush=True,
    )
    return plan


@torch.inference_mode()
def run(role, device):
    plan = checked()
    model_spec = plan["models"][role]
    folder = Path(model_spec["path"])
    for shard, digest in model_spec["shards"].items():
        verify(folder / shard, digest)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    model, info = AutoModelForCausalLM.from_pretrained(
        folder,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
        device_map={"": device},
        output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete native checkpoint {role}: {info}")
    if sum(param.numel() for param in model.parameters()) != PARAMETERS:
        raise ValueError("Native parameter count changed")
    model.eval()
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    witness = WitnessTokenizer(tokenizer)
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
        for domain in ("code", "math"):
            out = RESULTS / f"{role}_{domain}.json"
            if out.exists():
                saved = read(out)
                verify(LOCK, saved["protocol_sha256"])
                if saved["role"] != role or saved["domain"] != domain or saved["model"] != model_spec:
                    raise ValueError(f"Existing result differs at {out}")
                continue
            items = [(c["row"], c["input"], plan["caps"][domain]) for c in plan["cohorts"][domain]]
            preflight = decoder.verify(items[0][1][:48])
            if not all(preflight["top1"]):
                raise ValueError(f"Native preflight mismatch at {role}/{domain}")
            rows = []
            for case, text, length, finish in decoder.generate(
                items, plan["stops"], witness, lambda _r, _t: False
            ):
                ids = list(witness.ids)
                if (
                    length != len(ids)
                    or finish not in {"eos", "length"}
                    or text != tokenizer.decode(ids, skip_special_tokens=False)
                ):
                    raise ValueError("Decoded text does not match the native recorded trajectory")
                rows.append({"id": case["id"], "generated": ids, "text": text, "finish": finish})
                if len(rows) % 16 == 0:
                    print(role, domain, len(rows), len(items), round(monotonic() - started, 1), flush=True)
            if Counter(row["id"] for row in rows) != Counter(item[0]["id"] for item in items):
                raise ValueError("Incomplete paired trajectory outputs")
            write_json(
                out,
                {
                    "protocol_sha256": sha(LOCK),
                    "role": role,
                    "domain": domain,
                    "model": model_spec,
                    "device": device,
                    "preflight": preflight,
                    "wall_seconds": monotonic() - started,
                    "rows": rows,
                },
            )
            print(sha(out), out, flush=True)


def scored(plan, role, domain):
    path = RESULTS / f"{role}_{domain}.json"
    raw = read(path)
    verify(LOCK, raw["protocol_sha256"])
    if raw["role"] != role or raw["domain"] != domain or raw["model"] != plan["models"][role]:
        raise ValueError("Result is not from the frozen comparison")
    cases = [item["row"] for item in plan["cohorts"][domain]]
    rows = {row["id"]: row for row in raw["rows"]}
    if len(rows) != len(raw["rows"]) or set(rows) != {case["id"] for case in cases}:
        raise ValueError("Results do not cover the frozen IDs once each")
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    aliases, stops = set(plan["reserved_aliases"]), set(plan["stops"])
    outcomes = []
    for case in cases:
        row = rows[case["id"]]
        ids, text, finish = row["generated"], row["text"], row["finish"]
        cap = plan["caps"][domain]
        if (
            finish not in {"length", "eos"}
            or (len(ids) == cap) != (finish == "length")
            or len(ids) > cap
            or stops.intersection(ids)
            or tokenizer.decode(ids, skip_special_tokens=False) != text
        ):
            raise ValueError(f"Malformed native trajectory at {row['id']}")
        if domain == "math":
            raw_correct = score(case, text)["correct"]
            explicit = math500.explicit_answer(text, finish == "eos")
            primary = finish == "eos" and explicit == Fraction(case["answer"].replace(",", ""))
            verdict = "explicit_correct_eos" if primary else "other"
        else:
            verdict = check(case["prompt"] + CODE_SUFFIX.split(text, maxsplit=1)[0], case["tests"])
            raw_correct = primary = verdict == "pass"
        outcomes.append(
            {
                "id": row["id"],
                "primary": int(primary),
                "raw": int(raw_correct),
                "verdict": verdict,
                "finish": finish,
                "tokens": len(ids),
                "reserved_alias_uses": sum(i in aliases for i in ids),
            }
        )
    return outcomes, sha(path)


def comparison(arrays):
    means, draws = bootstrap(arrays, math500.REP, math500.SEED)

    def difference(point, samples):
        return {"difference_pp": float(point), "interval95_pp": np.quantile(samples, [0.025, 0.975]).tolist()}

    output = {}
    for task in means:
        values, samples = means[task], draws[task]
        output[task] = {
            "scores_percent": dict(zip(ROLES, values.tolist(), strict=True)),
            "vs_best_single_teacher": difference(
                values[0] - values[1:].max(), samples[0] - samples[1:].max(0)
            ),
        }
    for task, arr in arrays.items():
        output[task]["correct_counts"] = dict(zip(ROLES, arr.sum(1).astype(int).tolist(), strict=True))
        output[task]["teacher_union_correct"] = int(np.logical_or(*arr[1:]).sum())
        output[task]["teacher_only_vs_fused"] = [
            int((arm.astype(bool) & ~arr[0].astype(bool)).sum()) for arm in arr[1:]
        ]
    oracle_point = np.mean([v[1:].max() for t, v in means.items() if t != "specialty"])
    oracle_draw = np.mean([v[1:].max(0) for t, v in draws.items() if t != "specialty"], axis=0)
    output["specialty"]["vs_best_teacher_per_task"] = difference(
        means["specialty"][0] - oracle_point, draws["specialty"][0] - oracle_draw
    )
    return output


def report():
    plan = checked()
    results, hashes = {}, {}
    for role in ROLES:
        results[role], hashes[role] = {}, {}
        for domain in CAPS:
            results[role][domain], hashes[role][domain] = scored(plan, role, domain)
    tables = {
        metric: comparison(
            {
                domain: np.array(
                    [[row[metric] for row in results[role][domain]] for role in ROLES], dtype=float
                )
                for domain in CAPS
            }
        )
        for metric in ("primary", "raw")
    }
    write_json(
        REPORT / "scores.json",
        {"protocol_sha256": sha(LOCK), "raw_sha256": hashes, "tables": tables, "per_item": results},
    )
    print(json.dumps(tables, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        if args.role is None:
            parser.error("run requires --role")
        run(args.role, args.device)
    else:
        report()
