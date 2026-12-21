"""Validate and generate the fixed channel candidate on original GSM8K/HumanEval."""

import argparse
import hashlib
import json
from contextlib import chdir
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.generation import FORMAL, load_rows, prompt, run
from drydistill.olmo_decode import decoder_layer_rope
from scripts import ifeval_layer_rope as layered
from scripts import math_code_channel_swap as dev
from scripts import math_code_revision as sources
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

PLAN = Path("configs/math_code_channel_formal.json")
LOCK = REPORTS / "math_code_channel_formal_lock.json"
ROOT = Path("results/ifeval_fusion/math_code_channel_formal")
OUTPUTS = ROOT / "results/generation"


def model_paths(cfg, name):
    if name == cfg["candidate"]:
        model = dev.ARTIFACTS / name
        return model, model / "fusion.json"
    if name in cfg["teacher_manifests_sha256"]:
        model = sources.MODELS / name
        return model, model / "source.json"
    raise ValueError(f"unregistered model: {name}")


def validate_rows(folder, cfg, name, expected, protocol):
    raw = folder / "formal.jsonl"
    settings = read_json(folder / "formal.config.json")
    summary = read_json(folder / "formal.done.json")
    if settings != dict(protocol, name=name, model_hash=sha(model_paths(cfg, name)[1])):
        raise ValueError(f"different formal generation settings for {name}")
    verify(raw, summary["sha256"])
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    count = sum(map(len, expected.values()))
    if (len(rows), summary["count"], summary["parameters"], summary["resumed"]) != (
        count,
        count,
        cfg["expected_parameters"],
        0,
    ):
        raise ValueError(f"wrong completion record for {name}")
    if {(r["task"], r["id"]) for r in rows} != {(t, i) for t, ids in expected.items() for i in ids}:
        raise ValueError(f"wrong canonical task IDs for {name}")
    return rows, summary


def freeze(cfg):
    verify(dev.SCORES, cfg["development_scores_sha256"])
    if read_json(dev.SCORES)["development_gate"] is not True:
        raise ValueError("candidate did not reach the original two development thresholds")
    verify(layered.LOCK, cfg["original_layered_rope_lock_sha256"])
    plan = read_json(layered.PLAN)
    layered.verify_protocol(plan)
    position = read_json(layered.LOCK)["position_source_sha256"]
    for name, digest in position.items():
        verify(name, digest)
    cache = Path(cfg["code_layered_formal_cache"])
    for file, digest in cfg["code_cache_sha256"].items():
        verify(cache / file, digest)
    old = read_json(cache / "formal.config.json")
    gen = read_json(layered.GEN_CONFIG)
    if (
        old["config"] != gen
        or old["batch"] != plan["batch_size"]
        or (old["mode"], old["limit"]) != ("formal", None)
    ):
        raise ValueError("original Code cache has a different generation protocol")
    for file, digest in old["scorer_hashes"].items():
        verify(Path("src/drydistill") / file, digest)
    manifest = Path("data/diagnostics/manifest.json")
    verify(manifest, old["input_hash"])
    verify(gen["tokenizer"], old["tokenizer_hash"])
    hashes = {**cfg["teacher_manifests_sha256"], cfg["candidate"]: cfg["candidate_manifest_sha256"]}
    for name, digest in hashes.items():
        verify(model_paths(cfg, name)[1], digest)
    for task in FORMAL:
        file = f"{task}.jsonl"
        verify(manifest.parent / file, read_json(manifest)[file])
    common = {k: v for k, v in old.items() if k not in ("name", "model_hash")}
    facts = {
        "script_sha256": sha(Path(__file__)),
        "plan_sha256": sha(PLAN),
        "development_scores_sha256": sha(dev.SCORES),
        "original_protocol_sha256": sha(layered.PLAN),
        "layered_rope_source_sha256": position,
        "common_settings": common,
        "model_manifests_sha256": hashes,
        "code_cache_sha256": cfg["code_cache_sha256"],
        "bootstrap_seed": plan["bootstrap_seed"],
        "bootstrap_reps": plan["bootstrap_reps"],
        "primary": cfg["primary"],
        "supplemental": cfg["supplemental"],
        "calibration_tokens": 0,
    }
    if LOCK.exists():
        existing = read_json(LOCK)
        if any(existing[k] != v for k, v in facts.items()):
            raise ValueError("formal test changed after its freeze")
        return existing
    inputs = {task: load_rows(task) for task in FORMAL}
    expected = {t: [r["id"] for r in rows] for t, rows in inputs.items()}
    if {k: len(v) for k, v in expected.items()} != cfg["expected_tasks"]:
        raise ValueError("wrong formal question count")
    validate_rows(cache, cfg, "olmo-code", expected, common)
    tk = Tokenizer.from_file(gen["tokenizer"])
    math_tk = Tokenizer.from_file(str(sources.MODELS / "olmo-math31" / "tokenizer.json"))
    sequence = hashlib.sha256()
    for task, rows in inputs.items():
        for row in rows:
            text, budget = prompt(row, gen)
            ids = tk.encode(text, add_special_tokens=False).ids
            if ids != math_tk.encode(text, add_special_tokens=False).ids:
                raise ValueError(f"tokenizer diverged at {row['id']}")
            sequence.update(json.dumps((task, row["id"], ids, budget)).encode())
    lock = {
        **facts,
        "expected_ids": expected,
        "prompt_token_sequences_sha256": sequence.hexdigest(),
        "math31_native_token_ids_match_count": sum(map(len, expected.values())),
    }
    write_json(LOCK, lock)
    return lock


def generate_model(cfg, name, device):
    frozen = freeze(cfg)
    if name == "olmo-code":
        raise ValueError("use the byte-pinned original layered Code cache")
    model, receipt = model_paths(cfg, name)
    meta = read_json(receipt)
    if name == cfg["candidate"]:
        verify(dev.LOCK, meta["lock_sha256"])
        shards = meta["shards"]
    else:
        shards = {e["path"]: e["lfs"]["oid"] for e in meta["entries"] if e["path"].endswith(".safetensors")}
    for file, digest in shards.items():
        verify(model / file, digest)
    candidate, _ = model_paths(cfg, cfg["candidate"])
    for link, target in (
        (ROOT / "configs", Path("configs")),
        (ROOT / "data", Path("data")),
        (ROOT / "artifacts/f" / cfg["candidate"], candidate),
        (OUTPUTS / "olmo-code", Path(cfg["code_layered_formal_cache"])),
    ):
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(target.resolve(), target_is_directory=True)
        except FileExistsError:
            if link.resolve() != target.resolve():
                raise
    folder = OUTPUTS / name
    if (folder / "formal.jsonl").exists() and not (folder / "formal.done.json").exists():
        raise ValueError("archive partial predictions before a clean full run")
    print(name, "pinned official protocol", sha(LOCK), device, flush=True)
    with chdir(ROOT), decoder_layer_rope():
        run(name, "formal", device, frozen["common_settings"]["batch"])
    validate_rows(folder, cfg, name, frozen["expected_ids"], frozen["common_settings"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run"))
    p.add_argument("name", nargs="?")
    p.add_argument("--device", default="cuda:4")
    args = p.parse_args()
    config = read_json(PLAN)
    if args.action == "freeze":
        info = freeze(config)
        print(
            "formal lock",
            sha(LOCK),
            "identical tokenizer sequences",
            info["math31_native_token_ids_match_count"],
            flush=True,
        )
    elif args.name:
        generate_model(config, args.name, args.device)
    else:
        p.error("run requires a registered model name")


if __name__ == "__main__":
    main()
