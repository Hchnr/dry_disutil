"""Compare native teachers on a frozen numeric PRM800K MATH-500 subset."""

import argparse
import json
import re
import time
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.generation import prompt, score
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import math_code_revision_diagnostic as diagnostic
from scripts.eval_math_delta_gsm1k import historical_prompts
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import FINAL, NUMBER
from scripts.math_rollout_transfer import WitnessTokenizer


DATA = Path("data/diagnostics/math500_prm800k_7ecc794.jsonl")
REVISION = "7ecc794703b2877f63226f2477a49b34f9b25163"
DATA_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
REPORT = REPORTS / "math500_teacher_complementarity"
LOCK = REPORT / "plan.json"
RESULTS = Path("results/ifeval_fusion/math500_teacher_complementarity")
MODELS = {k: Path("data/models") / ("olmo-" + k) for k in ("code31", "math31")}
VERSIONS = {"code31": "1ca3bb30f0e51b7ef05f7d0fefcf0e6b14eefc90", "math31": "364820b002fc8e81d11a81c7fc9dd6b49c83cd05"}
SALT = "drydistill/math500-teacher-complementarity/20261219/v1"
SHORT, LONG, BATCH, COUNT = 512, 1536, 12, 64
REP, SEED = 10_000, 20261219
LABEL = re.compile(NUMBER)
REFERENCE_BOX = re.compile(rf"\\boxed\{{\s*(?P<value>{NUMBER})\s*\}}")
DECLARATION = re.compile(r"(?:^|\n)[ \t]*(?:\*\*)?(?:Answer[ \t]*:|Final answer[ \t]*:|The final answer is|####)|\\boxed\{", re.I)


def overlap_sources():
    import pyarrow as pa

    originals = historical_prompts()
    gsm1k = Path("data/diagnostics/gsm1k_scale_bc09569.arrow")
    verify(gsm1k, "bf7b848f2badbdcb138d6fbc1f246a1902337ce4c00cc079e4f35baf8ed10764")
    with pa.memory_map(str(gsm1k)) as handle:
        originals[gsm1k] = pa.ipc.open_stream(handle).read_all()["question"].to_pylist()
    extra = REPORTS / "tf_opd_code31_reference" / "plan.json"
    if extra.is_file():
        old = read_json(extra)
        originals[extra] = [case["row"]["question"] for group in (*old["pool"].values(), old["development"]) for case in group]
    return originals


def source_files(name):
    path = MODELS[name] / "source.json"
    m = read_json(path)
    if m["revision"] != VERSIONS[name]:
        raise ValueError(f"Different official checkpoint {name}")
    shards = {e["path"]: e["lfs"]["oid"] for e in m["entries"] if e["path"].endswith(".safetensors") and e.get("lfs")}
    if len(shards) != 3:
        raise ValueError(f"Unexpected shard count for {name}")
    return path, shards


def freeze():
    if LOCK.exists():
        return checked()
    verify(DATA, DATA_SHA256)
    originals = overlap_sources()
    prior = {diagnostic.words(text) for corpus in originals.values() for text in corpus if text}
    grams = set().union(*(diagnostic.grams(x) for x in prior))
    source = [json.loads(line) for line in DATA.read_text().splitlines()]
    if len(source) != 500 or len({r["unique_id"] for r in source}) != 500:
        raise ValueError("Unexpected official MATH-500 inventory")
    order = sorted(source, key=lambda row: sha256(f"{SALT}/{row['unique_id']}".encode()).digest())
    settings = read_json(diagnostic.LOCK)["archived_code_settings"]["config"]
    paths = {name: folder / "tokenizer.json" for name, folder in MODELS.items()}
    tokenizers = {name: Tokenizer.from_file(str(path)) for name, path in paths.items()}
    vocab = tokenizers["code31"].get_vocab_size()
    if vocab != 100_278 or vocab != tokenizers["math31"].get_vocab_size():
        raise ValueError("Mismatched teacher vocabulary sizes")
    aliases = {i for i in range(vocab) if tokenizers["math31"].id_to_token(i) != tokenizers["code31"].id_to_token(i)}
    if len(aliases) != 11 or aliases & set(settings["stops"]):
        raise ValueError("Unexpected tokenizer compatibility boundaries")
    eligible, excluded = [], Counter()
    for item in order:
        numeric = item["answer"].strip()
        if item["level"] not in (3, 4, 5) or not LABEL.fullmatch(numeric):
            excluded["level_or_nonscalar_answer"] += 1
            continue
        box = REFERENCE_BOX.match(item["solution"], item["solution"].rfind(r"\boxed{")) if r"\boxed{" in item["solution"] else None
        if box is None or Fraction(box.group("value").replace(",", "")) != Fraction(numeric.replace(",", "")):
            excluded["author_final_box_disagrees"] += 1
            continue
        key = diagnostic.words(item["problem"])
        if key in prior or diagnostic.grams(key) & grams:
            excluded["historical_overlap"] += 1
            continue
        row = {"id": item["unique_id"], "level": item["level"], "subject": item["subject"],
               "task": "gsm_diag", "question": item["problem"], "answer": numeric}
        text, _ = prompt(row, settings)
        a, b = (t.encode(text, add_special_tokens=False).ids for t in tokenizers.values())
        if a != b or aliases & set(a):
            raise ValueError("Ambiguous token IDs in a fixed prompt")
        eligible.append({"row": row, "input": a})
    cohort = eligible[:COUNT]
    if len(cohort) != COUNT:
        raise ValueError(f"Only {len(eligible)} reliable fresh questions")
    max_context = ((max(len(item["input"]) for item in cohort) + LONG + 63) // 64) * 64
    source_manifest = {role: source_files(role) for role in MODELS}
    fixed = [DATA, diagnostic.LOCK, *paths.values(), Path(__file__), Path("src/drydistill/generation.py"),
             Path("src/drydistill/olmo_decode.py"), Path("scripts/math_natural_finalization.py"),
             Path("scripts/math_rollout_transfer.py"), Path("src/drydistill/generation_report.py"),
             *(x[0] for x in source_manifest.values())]
    plan = {"dataset_revision": REVISION, "source_sha256": DATA_SHA256, "salt": SALT,
            "selection": "First 64 by SHA-256 of fixed salt and upstream unique ID among level-3/4/5 numeric gold with exact final-box agreement and no known prior text/8gram overlap.",
            "eligible": len(eligible), "excluded": dict(excluded), "historical_normalized_prompts": len(prior),
            "batch": BATCH, "context": max_context, "short_tokens": SHORT, "long_tokens": LONG,
            "decode_policy": "Native greedy BF16, exact EOS, no marker-based stop. 512 is a prefix of the same trajectory.",
            "primary_metrics": ["explicit_correct", "eos_explicit_correct"], "stops": settings["stops"],
            "canonical_tokenizer": str(paths["code31"]), "reserved_aliases": sorted(aliases),
            "teacher_sources": {name: data[1] for name, data in source_manifest.items()}, "cohort": cohort,
            "historical_sources": {str(path): sha(path) for path in originals},
            "source_checksums": {str(path): sha(path) for path in fixed}}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    print(sha(LOCK), len(cohort), len(eligible), excluded, Counter(r["row"]["level"] for r in cohort), max_context, flush=True)
    return plan


def checked():
    plan = read_json(LOCK)
    for key in ("source_checksums", "historical_sources"):
        for path, digest in plan[key].items():
            verify(Path(path), digest)
    return plan


def result_path(role):
    return RESULTS / f"trajectory_{role}.json"


@torch.inference_mode()
def evaluate(role, device):
    plan = checked()
    path = result_path(role)
    if path.exists():
        raise FileExistsError(path)
    RESULTS.mkdir(parents=True, exist_ok=True)
    folder = MODELS[role]
    for shard, digest in plan["teacher_sources"][role].items():
        verify(folder / shard, digest)
    torch.set_num_threads(6)
    torch.cuda.set_device(device)
    model, info = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, attn_implementation="sdpa", device_map={"": device}, output_loading_info=True)
    if (any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
            or sum(w.numel() for w in model.parameters()) != 7_298_011_136):
        raise ValueError(f"Native reload did not strictly match at {role}")
    tokenizer = Tokenizer.from_file(plan["canonical_tokenizer"])
    witness = WitnessTokenizer(tokenizer)
    model.eval()
    records = [(x["row"], x["input"], plan["long_tokens"]) for x in plan["cohort"]]
    rows, aliases = [], set(plan["reserved_aliases"])
    started = time.perf_counter()
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
        verification = decoder.verify(records[0][1][:40])
        if not all(verification["top1"]):
            raise ValueError("Cached decoder failed native preflight")
        for case, text, n, finish in decoder.generate(records, plan["stops"], witness, lambda _case, _text: False):
            tokens = list(witness.ids)
            if n != len(tokens) or tokenizer.decode(tokens, skip_special_tokens=False) != text or finish not in ("eos", "length"):
                raise ValueError("Emitted token trajectory is not the frozen EOS-only path")
            rows.append({"id": case["id"], "generated": tokens, "text": text, "finish": finish,
                         "reserved_alias_tokens": len(aliases & set(tokens))})
            if len(rows) % 16 == 0:
                print(role, len(rows), "of", len(records), flush=True)
    if len(rows) != len(records) or {r["id"] for r in rows} != {c["id"] for c, _, _ in records}:
        raise ValueError("Incomplete paired trajectory outputs")
    write_json(path, {"plan_sha256": sha(LOCK), "teacher_manifest_sha256": sha(folder / "source.json"), "device": device,
                     "preflight": verification, "rows": rows, "wall_seconds": time.perf_counter() - started})
    print(role, len(rows), sha(path), flush=True)


def explicit_answer(text, eos):
    marks = list(DECLARATION.finditer(text))
    match = FINAL.match(text, marks[-1].start()) if marks else None
    if match is None:
        return None
    suffix, linebreak, _ = text[match.end():].partition("\n")
    suffix = suffix.strip()
    if suffix.translate(str.maketrans("", "", "$*. ")):
        return None
    if not (match.group("boxed") or linebreak or eos or "." in suffix):
        return None
    return Fraction((match.group("value") or match.group("boxed")).replace(",", ""))


def paired_summary(outcomes):
    c, m = outcomes
    counts = {"both": int((c & m).sum()), "code31_only": int((c & ~m).sum()),
              "math31_only": int((m & ~c).sum()), "neither": int((~c & ~m).sum())}
    point, draws = bootstrap({"accuracy": np.vstack((c, m, c | m)).astype(np.float64)}, REP, SEED)
    q = draws["accuracy"]
    return counts | {"n": len(c), "code31_correct": int(c.sum()), "math31_correct": int(m.sum()),
                     "oracle_correct": int((c | m).sum()),
                     "oracle_minus_best_pp": float(point["accuracy"][2] - point["accuracy"][:2].max()),
                     "oracle_minus_best_95_pp": np.quantile(q[2] - q[:2].max(axis=0), [.025, .975]).tolist(),
                     "math31_minus_code31_95_pp": np.quantile(q[1] - q[0], [.025, .975]).tolist()}


def report():
    plan = checked()
    tk = Tokenizer.from_file(plan["canonical_tokenizer"])
    evidence, trajectories = {}, {}
    cases = {x["row"]["id"]: x["row"] for x in plan["cohort"]}
    for role, folder in MODELS.items():
        path = result_path(role)
        raw = read_json(path)
        verify(LOCK, raw["plan_sha256"])
        verify(folder / "source.json", raw["teacher_manifest_sha256"])
        rows = {x["id"]: x for x in raw["rows"]}
        if set(rows) != set(cases) or len(raw["rows"]) != len(cases):
            raise ValueError("Selection was changed in paired scoring")
        evidence[role] = {"sha256": sha(path), "wall_seconds": raw["wall_seconds"], "preflight": raw["preflight"]}
        trajectories[role] = rows
    reports, per_question = {}, {}
    for budget in (plan["short_tokens"], plan["long_tokens"]):
        outcomes = {metric: [] for metric in ("raw_correct", "explicit_correct", "eos_raw_correct", "eos_explicit_correct")}
        per_question[str(budget)] = {}
        for role, rows in trajectories.items():
            scored = {}
            for item_id, answer in cases.items():
                row = rows[item_id]
                prefix = row["generated"][:budget]
                eos = row["finish"] == "eos" and len(row["generated"]) < budget
                text = tk.decode(prefix, skip_special_tokens=False)
                raw = bool(score(answer, text)["correct"])
                explicit = explicit_answer(text, eos)
                correct = explicit == Fraction(answer["answer"].replace(",", ""))
                scored[item_id] = {"eos": eos, "tokens": len(prefix), "prefix_reserved_alias_tokens": len(set(prefix) &
                    set(plan["reserved_aliases"])), "raw_correct": raw, "explicit_correct": correct,
                    "eos_raw_correct": eos and raw, "eos_explicit_correct": eos and correct,
                    "explicit_answer": str(explicit) if explicit is not None else None}
            for metric in outcomes:
                outcomes[metric].append([row[metric] for row in scored.values()])
            per_question[str(budget)][role] = scored
        reports[str(budget)] = {k: paired_summary(np.asarray(v)) for k, v in outcomes.items()}
        reports[str(budget)]["termination"] = {k: {"eos": sum(r["eos"] for r in v.values()),
             "length": len(v) - sum(r["eos"] for r in v.values()), "tokens_median": float(np.median([r["tokens"] for r in v.values()])),
             "rows_with_reserved_alias": sum(r["prefix_reserved_alias_tokens"] > 0 for r in v.values())}
             for k, v in per_question[str(budget)].items()}
    shorter, longer = per_question[str(SHORT)], per_question[str(LONG)]
    transition = {role: {key: {"newly_correct": sum(longer[role][i][key] and not shorter[role][i][key] for i in cases),
        "lost_correct": sum(shorter[role][i][key] and not longer[role][i][key] for i in cases)}
        for key in ("raw_correct", "explicit_correct", "eos_explicit_correct")} for role in MODELS}
    write_json(REPORT / "scores.json", {"plan_sha256": sha(LOCK), "trajectory_sources": evidence,
               "cohort_levels": dict(Counter(x["level"] for x in cases.values())), "metrics": reports,
               "transitions_512_to_1536": transition, "per_question": per_question})
    print(json.dumps({"metrics": reports, "transitions": transition}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate", "score"))
    parser.add_argument("--role", choices=tuple(MODELS))
    parser.add_argument("--device", choices=("cuda:2", "cuda:3"), default="cuda:2")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "score":
        report()
    elif args.role:
        evaluate(args.role, args.device)
    else:
        parser.error("evaluate requires --role")
