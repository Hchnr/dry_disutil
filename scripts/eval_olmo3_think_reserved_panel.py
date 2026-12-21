"""Freeze and privately run a larger same-prompt closed-code teacher holdout."""

import argparse
import fcntl
import gc
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from scripts import eval_olmo3_think_complementarity as prior
from scripts import olmo3_think_reserved_programs as authored
from scripts import prepare_olmo31_branch_supervision as apps
from scripts.ifeval_run import sha, verify, write_json

REPORT = prior.REPORT / "reserved_closed_panel"
WORK = prior.WORK / "reserved_closed_panel"
LOCK = REPORT / "protocol.json"
PRIVATE = WORK / "reserved_cases.json"
ROLES = ("think", "anchor", "math31", "code31")
TARGET = {"math": 48, "code": 32}
CAPS = {"math": 2048, "code": 1536}
ARITHMETIC_SUBJECTS = ("algebra", "counting_and_probability", "number_theory")
ANCHOR = Path("/tmp/dry_disutil_20261218/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/fixed_masked")
ANCHOR_RECEIPT = Path("reports/delta_geometry/olmo31_reciprocal_rope_gains/late_uniform_donor/fixed_scalar/fixed_masked.json")
ANCHOR_SHA = "33a0a644ffb511bdca87fbd74449644527c1d79aed9050283760bba8be8ad512"
MATH_ID = re.compile(r"(?<![a-z0-9_-])(?:math-test-)?([a-z_]+)[/-](\d{4})(?!\d)", re.I)
OUT_OF_SCOPE = re.compile(r"\b(?:cryptograph\w*|cryptanaly\w*|weapon\w*|exploit\w*|password\w*|RSA|SHA-?256|AES|malware\w*|vulnerabilit\w*|intrusion\w*|bomb\w*|pathogen\w*|virus\w*|bacteri\w*|kill\w*|attacker\w*|attack\w*|cipher\w*|encryption\w*|decryption\w*|virus\w*|hacker\w*)\b", re.I)


def key(kind, item):
    return hashlib.sha256(f"reserved-think-closed-panel-v1/{kind}/{item}".encode()).digest()


def write_private(path, value):
    # No scores are printed or placed in the tracked report during construction.
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    temp_path = path.with_suffix(".json.writing")
    with os.fdopen(os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as target:
        target.write(payload)
    temp_path.replace(path)


def history():
    metadata = set(Path("configs").glob("*.json"))
    for pattern in ("protocol.json", "plan.json", "cohorts.json", "*_lock.json", "*_protocol.json", "*_plan.json"):
        metadata.update(p for p in Path("reports/delta_geometry").rglob(pattern) if REPORT not in p.parents)
    question_set, app_ids, math_ids, digests = set(), set(), set(), {}
    for path in sorted(metadata):
        data = path.read_text()
        digests[str(path)] = sha(path)
        app_ids.update(int(n) for n in apps.ID_PAT.findall(data))
        math_ids.update(f"{subject}/{number}" for subject, number in MATH_ID.findall(data) if subject in ARITHMETIC_SUBJECTS)
        for text in apps.query_strings(json.loads(data)):
            question_set.update(seq for seq in apps.aliases(text) if len(seq) >= 6)
    # Include original diagnostic benchmark inputs directly. No prior output is read.
    public_inputs = (Path("data/diagnostics/math500_prm800k_7ecc794.jsonl"), Path("data/diagnostics/humaneval.jsonl"),
                     Path("data/diagnostics/mbpp_author_full.jsonl"), Path("data/diagnostics/gsm8k.jsonl"))
    for path in public_inputs:
        digests[str(path)] = sha(path)
        for item in apps.jsonl(path):
            for key_ in ("problem", "question", "prompt", "text"):
                text = item.get(key_)
                if isinstance(text, str):
                    question_set.update(seq for seq in apps.aliases(text) if len(seq) >= 6)
    return question_set, app_ids, math_ids, digests


def choose_math(tok, previous, math_ids, shadows, grams):
    rows, selected_sources = [], {}
    for subject in ARITHMETIC_SUBJECTS:
        path = prior.scoring.DATA / f"{subject}.parquet"
        digest = prior.scoring.SOURCES[subject]
        verify(path, digest)
        selected_sources[str(path)] = digest
        inventory = pq.read_table(path, columns=["problem", "solution", "level"]).to_pylist()
        order = sorted(enumerate(inventory), key=lambda it: key("math-order", f"{subject}/{it[0]:04d}"))
        for level in (3, 4):
            accepted = []
            for index, item in order:
                id_ = f"{subject}/{index:04d}"
                text = item["problem"]
                if id_ in math_ids or item["level"] != f"Level {level}" or "[asy]" in text or OUT_OF_SCOPE.search(text):
                    continue
                if len(tok.encode(text, add_special_tokens=False).ids) > 180:
                    continue
                if prior.overlaps(text, previous, shadows, grams, 1):
                    continue
                answer = prior.scoring.gold(item["solution"])
                if answer is None:
                    continue
                content = ("Solve the following math problem step by step. Give the exact final value on a separate "
                           "line headed Answer:.\n\n" + text + "\n")
                accepted.append({"id": id_, "question": text, "prompt": content, "gold": str(answer),
                                 "source": str(path), "source_index": index, "level": level, "subject": subject})
                prior.remember(text, previous, shadows, grams)
                if len(accepted) == 8:
                    break
            if len(accepted) != 8:
                raise ValueError(f"Only {len(accepted)} eligible new problems at {subject}/Level {level}")
            rows.extend(accepted)
    return rows, selected_sources


def has_author_tests(item, tok):
    try:
        settings = json.loads(item["input_output"])
    except (TypeError, ValueError):
        return None
    if not isinstance(settings, dict) or not isinstance(settings.get("fn_name"), str):
        return None
    if len(settings.get("inputs", [])) < 7:
        return None
    try:
        profile, _ = apps.case_from(item, tok)
    except (TypeError, ValueError):
        return None
    if profile is None or len(profile["tests"]) < 5:
        return None
    return profile


def from_apps(tok, app_ids, previous, shadows, grams):
    verify(apps.SRC, apps.SOURCE_SHA)
    population = apps.jsonl(apps.SRC)
    old_urls = {row["url"].rstrip("/") for row in population if int(row["id"]) in app_ids}
    eligible = []
    for item in population:
        if (int(item["id"]) not in app_ids and item["difficulty"] in ("introductory", "interview") and
                item["url"].rstrip("/") not in old_urls and not OUT_OF_SCOPE.search(item["question"]) and
                not apps.SECURITY.search(item["question"]) and not prior.overlaps(item["question"], previous, shadows, grams, 2)):
            eligible.append(item)
    eligible.sort(key=lambda item: key("code-public", item["id"]))
    results = []
    with ThreadPoolExecutor(6) as pool:
        for begin in range(0, len(eligible), 24):
            library = eligible[begin:begin + 24]
            references = pool.map(lambda item: has_author_tests(item, tok), library)
            for item, row in zip(library, references, strict=True):
                if row is None or prior.overlaps(item["question"], previous, shadows, grams, 2):
                    continue
                header = row["prompt"].rstrip().splitlines()[-1]
                name = header.split("(", 1)[0].removeprefix("def ")
                if item["url"].rstrip("/") in old_urls or not (header.startswith("def ") and name.isidentifier()):
                    continue
                del row["reference"], row["reference_completion"], row["prompt"], row["prompt_sha256"]
                results.append(row | {"heading": header, "function": name, "kind": "public_apps"})
                old_urls.add(item["url"].rstrip("/"))
                prior.remember(item["question"], previous, shadows, grams)
                if len(results) == 16:
                    return results
    return results


def choose_code(tok, app_ids, previous, shadows, grams):
    chosen = from_apps(tok, app_ids, previous, shadows, grams)
    for row in sorted(authored.cases(), key=lambda q: key("code-authored", q["id"])):
        if len(chosen) >= TARGET["code"]:
            break
        if prior.overlaps(row["question"], previous, shadows, grams, 2):
            continue
        if len(row["tests"]) < 5 or check(row["reference"], row["tests"]) != "pass":
            raise ValueError(f"Independent authored reference failure for {row['id']}")
        prior.remember(row["question"], previous, shadows, grams)
        del row["reference"]
        chosen.append(row | {"kind": "new_authored"})
    if len(chosen) != TARGET["code"]:
        raise ValueError(f"Could only reserve {len(chosen)} independent code tasks")
    for row in chosen:
        row["prompt"] = ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
                         "the complete function and no discussion.\n\n" + row["question"] + "\n\nRequired function signature: `"
                         + row["heading"] + "`\n\nWrite the complete implementation now.\n")
    return chosen


def locked():
    p = prior.read(LOCK)
    verify(PRIVATE, p["sealed_cases_sha256"])
    for path, digest in p["pins"].items():
        verify(Path(path), digest)
    return p


def freeze():
    if LOCK.exists():
        return locked()
    origin = prior.freeze()
    history_seen, app_ids, math_ids, inventory = history()
    shadow = {apps.shape(words) for words in history_seen}
    history_grams = set().union(*(apps.grams(words) for words in history_seen))
    old_question_count = len(history_seen)
    models = origin["models"] | {"anchor": {"path": str(ANCHOR), "receipt": str(ANCHOR_RECEIPT),
                                            "shards": {"model.safetensors": ANCHOR_SHA}}}
    tokenizers = {r: Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json")) for r, spec in models.items()}
    vocab_ref = tokenizers["math31"]
    aliases = {i for i in range(vocab_ref.get_vocab_size()) if any(t.id_to_token(i) != vocab_ref.id_to_token(i)
                                                                  for t in tokenizers.values())}
    forbidden = aliases.intersection(origin["stops"])
    if forbidden:
        raise ValueError("Complete comparison models disagree on stop coordinates")
    math, math_sources = choose_math(vocab_ref, history_seen, math_ids, shadow, history_grams)
    code = choose_code(vocab_ref, app_ids, history_seen, shadow, history_grams)
    rows = {"math": math, "code": code}
    for d, cases in rows.items():
        if len(cases) != TARGET[d] or len({c["id"] for c in cases}) != TARGET[d]:
            raise ValueError(f"Nonunique {d} cases")
        cases.sort(key=lambda row: key(d + "-run-order", row["id"]))
        for row in cases:
            ids = vocab_ref.encode(row["prompt"], add_special_tokens=False).ids
            if aliases.intersection(ids) or any(t.encode(row["prompt"], add_special_tokens=False).ids != ids for t in tokenizers.values()):
                raise ValueError(f"Input token/semantic mismatch on {d} case")
            row["input_ids"] = ids
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    if PRIVATE.exists():
        raise FileExistsError("Prior sealed cases without a public protocol need an integrity check before continuing")
    write_private(PRIVATE, rows)
    paths = {Path(__file__), Path(prior.__file__), Path(authored.__file__), Path(prior.scoring.__file__),
             Path(apps.__file__), prior.LOCK, prior.REPORT / "closed_code_protocol.json", ANCHOR_RECEIPT,
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), apps.SRC,
             *(Path(s) for s in math_sources), *(Path(x["receipt"]) for x in models.values()),
             *(Path(x["path"]) / name for x in models.values() for name in ("tokenizer.json", "config.json"))}
    p = {"pins": {str(f): sha(f) for f in sorted(paths)}, "metadata_inventory_sha256": hashlib.sha256(
             json.dumps(inventory, sort_keys=True).encode()).hexdigest(),
         "quarantine": {"source_metadata_files": len(inventory), "historical_question_aliases": old_question_count,
                        "apps_ids": len(app_ids), "math_ids": len(math_ids), "ambiguous_vocab_positions": sorted(aliases)},
         "sizes": TARGET, "math_sources": math_sources,
         "code_sources": {source: sum(q["kind"] == source for q in code) for source in ("public_apps", "new_authored")},
         "sealed_cases": str(PRIVATE), "sealed_cases_sha256": sha(PRIVATE),
         "anonymous_order_sha256": {d: hashlib.sha256("\n".join(q["id"] for q in cases).encode()).hexdigest() for d, cases in rows.items()},
         "input_id_sha256": {d: hashlib.sha256(json.dumps([q["input_ids"] for q in cases], separators=(",", ":")).encode()).hexdigest() for d, cases in rows.items()},
         "models": models, "params": origin["params"], "stops": origin["stops"], "caps": CAPS, "batch": origin["batch"],
         "scope": "New project-held original math test and held APPS author-train/fresh author programming tasks. Existing prompt metadata, old case IDs, exact normalized questions, number-masked questions and overlapping 8-grams were excluded, including all preceding Think study input locks. This is not a claim of no public-task exposure in pretraining.",
         "scoring": "The previous shared-math and complete closed-code prompt, stock BF16 layered native Flash greedy generation. Strict answer or full Python code execution with actual EOS; additionally retain raw numeric/execution and whether a correct code output was already present by 768 at this same context. Every code reference passes at least five assertions in isolation.",
         "embargo": "Until explicitly authorized for pre-admitted fixed variants, do not read sealed case answers, program assertions or any per-item or aggregate scores for construction or selection. The public run emits only completion counts and digests; no fixture outcome affects candidate choice."}
    write_json(LOCK, p)
    return p


def run_role(p, role):
    model_info = p["models"][role]
    root = Path(model_info["path"])
    for name, digest in model_info["shards"].items():
        verify(root / name, digest)
    if role == "think" and prior.read(root / "source.json") != prior.read(Path(model_info["receipt"])):
        raise ValueError("Physical official Think manifest did not match")
    model = prior.common.load_model(root, "cuda:0")
    if sum(t.numel() for t in model.parameters()) != p["params"]:
        raise ValueError("Wrong physical size for the frozen role")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = prior.read(PRIVATE)
    setup = p | {"rows": rows}
    for domain in ("code", "math"):
        private_path = WORK / f"{role}_{domain}_sealed.json"
        public_receipt = REPORT / f"{role}_{domain}_completion.json"
        if public_receipt.exists():
            receipt = prior.read(public_receipt)
            verify(LOCK, receipt["protocol_sha256"])
            verify(private_path, receipt["sealed_output_sha256"])
            continue
        if private_path.exists():
            raise FileExistsError("Recovered sealed output needs a receipt integrity check")
        print("start sealed native baseline", role, domain, len(rows[domain]), flush=True)
        output = prior.generate(model, tokenizer, setup, role, domain, "shared")
        case_index = {q["id"]: q for q in rows[domain]}
        if len(output) != len(case_index) or {row["id"] for row in output} != set(case_index):
            raise ValueError("Native generation did not exactly cover the sealed case IDs")
        if domain == "code":
            for record in output:
                case = case_index[record["id"]]
                text = tokenizer.decode(record["tokens"][:768], skip_special_tokens=False)
                correct, decoded = prior.program_score(case, text)
                record["clip_768_correct"] = correct
                record["clip_768_detail"] = decoded
                record["clip_768_strict"] = correct and record["finish"] == "eos" and len(record["tokens"]) < 768
        write_private(private_path, {"protocol_sha256": sha(LOCK), "role": role, "domain": domain, "rows": output})
        receipt = {"protocol_sha256": sha(LOCK), "role": role, "domain": domain, "n": len(output),
                   "sealed_path": str(private_path), "sealed_output_sha256": sha(private_path),
                   "scored_status": "privately complete; outcomes embargoed"}
        write_json(public_receipt, receipt)
        print("complete sealed native baseline", role, domain, receipt["n"], receipt["sealed_output_sha256"], flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="*")
    parser.add_argument("--gpu", type=int, choices=(4, 7))
    args = parser.parse_args()
    if set(args.roles) - set(ROLES):
        parser.error(f"roles must come from {', '.join(ROLES)}")
    protocol = freeze()
    print("reserved extended closed-code holdout", sha(LOCK), protocol["sizes"], protocol["code_sources"], flush=True)
    if args.roles:
        if args.gpu is None:
            parser.error("evaluation requires --gpu 4 or --gpu 7")
        with (prior.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            torch.cuda.set_device(0)
            for selection in args.roles:
                run_role(protocol, selection)
