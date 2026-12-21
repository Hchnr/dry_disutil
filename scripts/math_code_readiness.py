"""Compare intact Math and Code teachers on evaluation-only disjoint probes."""

import argparse
import gc
import hashlib
from pathlib import Path

from drydistill.generation import check, early_stop, load_rows, number, prompt, score
from scripts.ifeval_format_calibration import audit_overlap
from scripts.ifeval_layer_rope import read_json
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import DIRECT_CONFIG, REPORTS, sha, verify, write_json

STEM = "math_code_readiness"
PLAN = Path(f"configs/{STEM}.json")
SCRIPT = Path(f"scripts/{STEM}.py")
LOCK = REPORTS / f"{STEM}_lock.json"
SCORES = REPORTS / f"{STEM}_scores.json"
OUT = Path("results/ifeval_fusion/math_code_readiness")
SOURCE = Path("data/diagnostics")
GENERATION = Path("configs/generation.json")
SOURCES = (
    GENERATION,
    Path("src/drydistill/generation.py"),
    Path("src/drydistill/code_test.py"),
    Path("src/drydistill/olmo_decode.py"),
    Path("src/drydistill/olmo_rope.py"),
    Path("configs/generation_data.json"),
    SOURCE / "manifest.json",
)


def data(cfg):
    import pyarrow.parquet as pq

    checks = read_json(SOURCE / "manifest.json")
    registry = read_json(Path("configs/generation_data.json"))
    for name in ("math", "mbpp"):
        file = SOURCE / f"{name}.parquet"
        verify(file, checks[file.name])
        verify(file, registry[name][-1])
    maths = []
    for index, record in enumerate(pq.read_table(SOURCE / "math.parquet").to_pylist()):
        answer = number(record["answer"].rsplit("####", maxsplit=1)[-1])
        if answer is None:
            continue
        maths.append(
            {
                "id": f"gsm-train-{index:05d}",
                "task": "gsm_diag",
                "question": record["question"],
                "answer": answer,
            }
        )
    old_diag = {row["id"] for row in load_rows("mbpp_diag")}
    code = [
        {
            "id": f"mbpp-val-{row['task_id']}",
            "task": "mbpp_diag",
            "question": row["text"],
            "tests": row["test_list"],
            "reference": row["code"],
        }
        for row in pq.read_table(SOURCE / "mbpp.parquet").to_pylist()
        if not row["test_setup_code"].strip()
        and row["test_list"]
        and f"mbpp-val-{row['task_id']}" not in old_diag
    ]
    selected = {}
    for key, pool in (("math", maths), ("code", code)):
        rows = []
        for row in sorted(
            pool, key=lambda r: hashlib.sha256((cfg["selection_salt"] + "/" + r["id"]).encode()).digest()
        ):
            candidate = {"format": row["question"], "plain": row["question"], "response": ""}
            try:
                audit_overlap([candidate], read_json(DIRECT_CONFIG))
            except ValueError as exc:
                if not str(exc).startswith("calibration overlap with "):
                    raise
                continue
            if key == "code" and check(row["reference"], row["tests"]) != "pass":
                continue
            rows.append(row)
            if len(rows) == cfg["examples_per_domain"]:
                break
        if len(rows) != cfg["examples_per_domain"]:
            raise ValueError(f"not enough disjoint audited {key} examples")
        selected[key] = rows
    return selected


def freeze(cfg):
    from tokenizers import Tokenizer

    if LOCK.exists():
        verify_lock(cfg)
        return
    actual = read_json(GENERATION)
    if (actual["math"]["max_new"], actual["mbpp"]["max_new"], actual["cache_length"]) != (
        cfg["math_short_tokens"],
        cfg["code_tokens"],
        cfg["original_cache"],
    ):
        raise ValueError("this probe must retain the locked short task budgets")
    rows = data(cfg)
    vocab = Path(actual["tokenizer"])
    tokenizer = Tokenizer.from_file(str(vocab))
    models = {name: Path("data/models") / name / "source.json" for name in cfg["teachers"]}
    for name, digest in cfg["teachers"].items():
        verify(models[name], digest)
    for name, task in rows.items():
        for row in task:
            phrase, _ = prompt(row, actual)
            row["ids"] = tokenizer.encode(phrase, add_special_tokens=False).ids
            limit = cfg["math_short_tokens"] if name == "math" else cfg["code_tokens"]
            if len(row["ids"]) + limit > cfg["original_cache"]:
                raise ValueError("the original cache cannot fit a frozen prompt")
    mixed = [
        {"format": r["question"], "plain": r["question"], "response": ""}
        for rows_ in rows.values()
        for r in rows_
    ]
    overlap = audit_overlap(mixed, read_json(DIRECT_CONFIG))
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "script_sha256": sha(SCRIPT),
            "source_hashes": {str(p): sha(p) for p in SOURCES},
            "tokenizer": {"path": str(vocab), "sha256": sha(vocab)},
            "evaluation_only_samples": rows,
            "deduplication": overlap,
            "stops": actual["stops"],
        },
    )
    print(
        "fixed Math and Code shared-input probes",
        {k: [r["id"] for r in v] for k, v in rows.items()},
        flush=True,
    )


def verify_lock(cfg):
    lock = read_json(LOCK)
    verify(PLAN, lock["plan_sha256"])
    verify(SCRIPT, lock["script_sha256"])
    for path, digest in lock["source_hashes"].items():
        verify(path, digest)
    verify(lock["tokenizer"]["path"], lock["tokenizer"]["sha256"])
    for name, digest in cfg["teachers"].items():
        verify(Path("data/models") / name / "source.json", digest)
    return lock


def generate(cfg, device):
    import torch
    from tokenizers import Tokenizer

    from drydistill.olmo_decode import Decoder, decoder_layer_rope

    lock = verify_lock(cfg)
    tokenizer = Tokenizer.from_file(lock["tokenizer"]["path"])
    OUT.mkdir(parents=True, exist_ok=True)
    variants = {
        "math512": ("math", cfg["math_short_tokens"], cfg["original_cache"]),
        "code384": ("code", cfg["code_tokens"], cfg["original_cache"]),
        "math2048": ("math", cfg["math_long_tokens"], cfg["long_cache"]),
    }
    for alias in cfg["teachers"]:
        incomplete = [arm for arm in variants if not (OUT / f"{alias}_{arm}.json").exists()]
        if not incomplete:
            continue
        model = load_model(Path("data/models") / alias, device)
        if sum(w.numel() for w in model.parameters()) != cfg["expected_parameters"]:
            raise ValueError("an intact teacher changed its parameter inventory")
        for label in incomplete:
            group, limit, context = variants[label]
            rows = lock["evaluation_only_samples"][group]
            items = sorted(((r, r["ids"], limit) for r in rows), key=lambda item: len(item[1]))
            with torch.inference_mode(), decoder_layer_rope():
                decoder = Decoder(model, batch=cfg["batch"], context=context)
                reference = decoder.verify(items[0][1])
                sequences = decoder.generate(items, lock["stops"], tokenizer, early_stop)
                observed = [
                    {"id": row["id"], "text": text, "tokens": count, "finish": reason, **score(row, text)}
                    for row, text, count, reason in sequences
                ]
            result = {
                "lock_sha256": sha(LOCK),
                "alias": alias,
                "arm": label,
                "preflight": reference,
                "rows": observed,
            }
            write_json(OUT / f"{alias}_{label}.json", result)
            print(alias, label, [r["correct"] for r in observed], flush=True)
            del decoder
            gc.collect()
            torch.cuda.empty_cache()
        del model
        gc.collect()
        torch.cuda.empty_cache()


def report(cfg):
    lock = verify_lock(cfg)
    arms = {}
    for label, group in (("math512", "math"), ("math2048", "math"), ("code384", "code")):
        sources, observed = {}, {}
        for alias in cfg["teachers"]:
            path = OUT / f"{alias}_{label}.json"
            result = read_json(path)
            verify(LOCK, result["lock_sha256"])
            rows = {r["id"]: r for r in result["rows"]}
            if (
                set(rows) != {r["id"] for r in lock["evaluation_only_samples"][group]}
                or result["alias"] != alias
            ):
                raise ValueError("paired result changed the frozen cohort or teacher")
            sources[alias] = sha(path)
            observed[alias] = rows
        a, b = observed["olmo-math"], observed["olmo-code"]
        modes = ("strict_marked", "numeric_fallback") if group == "math" else ("executed",)
        metrics = {}
        for mode in modes:

            def correct(row, metric=mode):
                return bool(row["correct"] and (metric != "strict_marked" or row["has_marker"]))

            combinations = [(correct(a[key]), correct(b[key])) for key in a]
            metrics[mode] = {
                "math": sum(x for x, y in combinations),
                "code": sum(y for x, y in combinations),
                "math_only": sum(x and not y for x, y in combinations),
                "code_only": sum(y and not x for x, y in combinations),
                "oracle_union": sum(x or y for x, y in combinations),
                "oracle_covered_by_both": sum(x and y for x, y in combinations),
            }
        arms[label] = {
            "sources": sources,
            "metrics": metrics,
            "by_teacher": {
                alias: [
                    {
                        "id": r["id"],
                        "correct": r["correct"],
                        "tokens": r["tokens"],
                        "finish": r["finish"],
                        **{k: r[k] for k in ("answer", "has_marker", "verdict") if k in r},
                    }
                    for r in rows.values()
                ]
                for alias, rows in observed.items()
            },
        }
    evidence = {"lock_sha256": sha(LOCK), "arms": arms}
    write_json(SCORES, evidence)
    print({label: value["metrics"] for label, value in arms.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "freeze":
        freeze(cfg)
    elif args.action == "run":
        generate(cfg, args.device)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
