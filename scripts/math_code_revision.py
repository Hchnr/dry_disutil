"""Recheck an official Math teacher on fixed, evaluation-only Math and Code probes."""

import argparse
from pathlib import Path

from scripts import math_code_readiness as baseline
from scripts.fetch_models import digest
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_code_revision.json")
SCRIPT = Path("scripts/math_code_revision.py")
LOCK = REPORTS / "math_code_revision_lock.json"
SCORES = REPORTS / "math_code_revision_scores.json"
ARCHIVED = baseline.OUT
OUT = Path("results/ifeval_fusion/math_code_revision")
MODELS = Path("data/models")


def protocol(cfg):
    verify(baseline.LOCK, cfg["readiness_lock_sha256"])
    verify(baseline.SCORES, cfg["readiness_scores_sha256"])
    options = read_json(baseline.PLAN)
    return options, baseline.verify_lock(options)


def freeze(cfg):
    options, lock = protocol(cfg)
    alias = cfg["model"]["alias"]
    if read_json(Path("configs/models.json"))[alias] != [cfg["model"][k] for k in ("repository", "revision")]:
        raise ValueError("download registry disagrees with the pinned revision")
    expected = {
        "plan_sha256": sha(PLAN),
        "script_sha256": sha(SCRIPT),
        "readiness_lock_sha256": cfg["readiness_lock_sha256"],
        "readiness_scores_sha256": cfg["readiness_scores_sha256"],
        "evaluation_ids": {k: [r["id"] for r in v] for k, v in lock["evaluation_only_samples"].items()},
        "generation": {k: v for k, v in options.items() if k.endswith(("tokens", "cache")) or k == "batch"},
        "parameter_count": options["expected_parameters"],
    }
    if LOCK.exists() and read_json(LOCK) != expected:
        raise ValueError("the revision probe changed after it was frozen")
    if not LOCK.exists():
        write_json(LOCK, expected)
    return options, lock


def inventory(folder):
    from safetensors import safe_open

    indexed = read_json(folder / "model.safetensors.index.json")["weight_map"]
    shapes = {}
    for shard in sorted(set(indexed.values())):
        with safe_open(folder / shard, framework="pt", device="cpu") as handle:
            names = handle.keys()
            for name in names:
                if indexed.get(name) != shard or name in shapes:
                    raise ValueError(f"unindexed or repeated tensor {name} in {shard}")
                section = handle.get_slice(name)
                shapes[name] = (section.get_dtype(), section.get_shape())
    if shapes.keys() != indexed.keys():
        raise ValueError("incomplete tensor inventory")
    return shapes


def verify_source(cfg, lock):
    from tokenizers import Tokenizer

    from drydistill.generation import prompt

    settings = cfg["model"]
    folder = MODELS / settings["alias"]
    source = read_json(folder / "source.json")
    if (source["repo"], source["revision"]) != (settings["repository"], settings["revision"]):
        raise ValueError("local source receipt disagrees with the official revision")
    shards = {e["path"]: e for e in source["entries"] if e["path"].endswith(".safetensors")}
    if set(shards) != set(settings["shards"]):
        raise ValueError("unexpected shard inventory")
    for shard, (length, sha256) in settings["shards"].items():
        entry = shards[shard]
        if [entry["size"], entry["lfs"]["oid"]] != [length, sha256] or not digest(folder / shard, entry):
            raise ValueError(f"unverified model shard {shard}")
    for name, sha256 in settings["metadata_sha256"].items():
        verify(folder / name, sha256)

    root = MODELS / "olmo-base"
    code = MODELS / "olmo-code"
    if read_json(root / "source.json")["repo"] != settings["base_repository"]:
        raise ValueError("local common base is from a different repository")
    shapes = inventory(folder)
    if shapes != inventory(code) or shapes != inventory(root):
        raise ValueError("the teacher changed the tensor names, sizes, or dtypes")
    current = read_json(folder / "config.json")
    differences = {}
    for other in (root, code):
        previous = read_json(other / "config.json")
        delta = {
            k: [previous.get(k), current.get(k)]
            for k in previous.keys() | current.keys()
            if previous.get(k) != current.get(k)
        }
        if delta.keys() - {"use_cache", "transformers_version"}:
            raise ValueError(f"configuration architecture changed versus {other.name}: {delta}")
        differences[other.name] = delta

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    root_tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    protocol_tokenizer = Tokenizer.from_file(lock["tokenizer"]["path"])
    gen = read_json(baseline.GENERATION)
    vocab = tokenizer.get_vocab()
    if vocab != root_tokenizer.get_vocab():
        raise ValueError("Math 3.1 vocab and common-base vocab differ")
    matches = {}
    for group, rows in lock["evaluation_only_samples"].items():
        matches[group] = sum(
            tokenizer.encode(prompt(row, gen)[0], add_special_tokens=False).ids == row["ids"] for row in rows
        )
        if matches[group] != len(rows):
            raise ValueError("Math 3.1 changes a frozen prompt token sequence")
    changed = {
        i: [protocol_tokenizer.id_to_token(i), tokenizer.id_to_token(i)]
        for i in sorted(vocab.values())
        if protocol_tokenizer.id_to_token(i) != tokenizer.id_to_token(i)
    }
    if set(lock["stops"]) & changed.keys() or any(
        set(row["ids"]) & changed.keys() for rows in lock["evaluation_only_samples"].values() for row in rows
    ):
        raise ValueError("a redefined token overlaps the frozen prompts or stops")
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "source_sha256": sha(folder / "source.json"),
        "base_source_sha256": sha(root / "source.json"),
        "weight_shards": settings["shards"],
        "tensor_keys_shapes_dtypes_equal": len(shapes),
        "config_differences": differences,
        "vocabulary_size": len(vocab),
        "protocol_tokenizer_redefined_ids": changed,
        "identical_prompt_token_ids": matches,
        "identical_stop_ids": lock["stops"],
    }
    write_json(OUT / "compatibility.json", result)
    print("Verified three weight shards plus compatibility summary", result, flush=True)
    return result


def run(cfg, device):
    options, lock = freeze(cfg)
    source = verify_source(cfg, lock)
    # Reuse the complete frozen generator with only its teacher and output path changed.
    baseline.OUT = OUT
    baseline.generate(dict(options, teachers={cfg["model"]["alias"]: source["source_sha256"]}), device)


def passed(row, metric):
    if metric == "strict_marked":
        return bool(row["correct"] and row["has_marker"])
    if metric == "completed_numeric":
        return bool(row["correct"] and row["finish"] != "length")
    return bool(row["correct"])


def report(cfg):
    _, lock = freeze(cfg)
    archive = read_json(baseline.SCORES)
    alias = cfg["model"]["alias"]
    arms = {}
    for arm, group in cfg["arm_groups"].items():
        rows, sources = {}, {}
        for name in [alias, *cfg["comparators"]]:
            path = (OUT if name == alias else ARCHIVED) / f"{name}_{arm}.json"
            if name != alias:
                verify(path, archive["arms"][arm]["sources"][name])
            sources[name] = sha(path)
            output = read_json(path)
            expected = {r["id"] for r in lock["evaluation_only_samples"][group]}
            if (output["lock_sha256"], output["alias"], output["arm"]) != (sha(baseline.LOCK), name, arm):
                raise ValueError(f"unexpected output provenance at {path}")
            if len(output["rows"]) != len(expected) or {r["id"] for r in output["rows"]} != expected:
                raise ValueError(f"unexpected cohort at {path}")
            rows[name] = {r["id"]: {k: v for k, v in r.items() if k != "text"} for r in output["rows"]}
        summary = {}
        for metric in cfg["math_metrics"] if group == "math" else ("executed",):
            hits = {
                name: {key for key, row in result.items() if passed(row, metric)}
                for name, result in rows.items()
            }
            new, code = hits[alias], hits["olmo-code"]
            summary[metric] = {
                "totals": {name: len(keys) for name, keys in hits.items()},
                "math31_only_vs_code": sorted(new - code),
                "code_only_vs_math31": sorted(code - new),
                "oracle_union_vs_code": len(new | code),
            }
        arms[arm] = {
            "metrics": summary,
            "length_limited": {
                name: sum(r["finish"] == "length" for r in rs.values()) for name, rs in rows.items()
            },
            "raw_output_sha256": sources,
            "rows": rows,
        }
    write_json(
        SCORES,
        {"lock_sha256": sha(LOCK), "compatibility": read_json(OUT / "compatibility.json"), "arms": arms},
    )
    print({arm: row["metrics"] for arm, row in arms.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "report"))
    parser.add_argument("--device", default="cuda:5")
    args = parser.parse_args()
    cfg = read_json(PLAN)
    if args.action == "run":
        run(cfg, args.device)
    elif args.action == "report":
        report(cfg)
    else:
        freeze(cfg)


if __name__ == "__main__":
    main()
