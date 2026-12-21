"""Re-evaluate frozen OLMo checkpoints with layer-specific RoPE."""

import argparse
import json
from contextlib import chdir
from pathlib import Path

from drydistill.generation import run, source_path
from drydistill.generation_report import read_scores
from scripts.ifeval_fusion_scores import CODING_ROOT
from scripts.ifeval_run import REPORTS, sha, verify, write_json

PLAN = Path("configs/ifeval_layer_rope.json")
LOCK = REPORTS / "ifeval_layer_rope_lock.json"
WORKSPACE = Path("results/ifeval_fusion/layer_rope512")
REL_RESULTS = Path("results/generation")
GEN_CONFIG = Path("configs/generation.json")
GEN_SOURCE = Path("src/drydistill/generation.py")
ROPE_SOURCES = (Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"))


def read_json(path):
    return json.loads(path.read_text())


def verify_protocol(plan):
    verify(GEN_CONFIG, plan["generation_config_sha256"])
    verify(GEN_SOURCE, plan["generation_source_sha256"])
    cfg = read_json(GEN_CONFIG)
    actual = cfg["math"]["max_new"], cfg["human"]["max_new"], cfg["batch_size"], cfg["cache_length"]
    expected = tuple(plan[k] for k in ("gsm8k_budget", "humaneval_budget", "batch_size", "cache_length"))
    if actual != expected:
        raise ValueError(f"unexpected generation budget or batch: {actual}")


def freeze(plan):
    if LOCK.exists():
        raise FileExistsError(LOCK)
    verify_protocol(plan)
    names = plan["checkpoints"]
    sources = {}
    with chdir(CODING_ROOT):
        scores, _ = read_scores(REL_RESULTS, names, "formal")
        if {t: a.shape[1] for t, a in scores.items()} != {
            "gsm8k": plan["gsm8k_items"],
            "humaneval": plan["humaneval_items"],
        }:
            raise ValueError("historical scores incomplete")
        for name in names:
            model = source_path(name)
            info = model / ("source.json" if name.startswith("olmo-") else "fusion.json")
            path = REL_RESULTS / name
            sources[name] = {
                "manifest": sha(info),
                "checkpoint_config": sha(model / "config.json"),
                "historical_output": sha(path / "formal.jsonl"),
                "historical_protocol": sha(path / "formal.config.json"),
            }
    write_json(
        LOCK,
        {
            "plan_sha256": sha(PLAN),
            "position_source_sha256": {str(path): sha(path) for path in ROPE_SOURCES},
            "input_manifest_sha256": sha("data/diagnostics/manifest.json"),
            "model_sources": sources,
        },
    )


def verify_lock(plan, verify_pos=True):
    locked = read_json(LOCK)
    verify(PLAN, locked["plan_sha256"])
    verify_protocol(plan)
    verify("data/diagnostics/manifest.json", locked["input_manifest_sha256"])
    if verify_pos:
        for path, digest in locked["position_source_sha256"].items():
            verify(path, digest)
    for name, source in locked["model_sources"].items():
        folder = CODING_ROOT / REL_RESULTS / name
        verify(folder / "formal.jsonl", source["historical_output"])
        verify(folder / "formal.config.json", source["historical_protocol"])
    return locked


def collect(plan, names, device):
    from drydistill.olmo_decode import decoder_layer_rope

    if not names or set(names) - set(plan["checkpoints"]):
        raise ValueError("collection accepts only the frozen checkpoints")
    locked = verify_lock(plan)
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    for kind, target in (
        ("configs", Path("configs")),
        ("data", Path("data")),
        ("artifacts", CODING_ROOT / "artifacts"),
    ):
        anchor = WORKSPACE / kind
        if not anchor.is_symlink():
            try:
                anchor.symlink_to(target.resolve(), target_is_directory=True)
            except FileExistsError:
                pass
        if anchor.resolve() != target.resolve():
            raise ValueError(f"unexpected evaluation path: {anchor}")
    with chdir(WORKSPACE), decoder_layer_rope():
        for name in names:
            source = locked["model_sources"][name]
            model = source_path(name)
            info = model / ("source.json" if name.startswith("olmo-") else "fusion.json")
            verify(info, source["manifest"])
            verify(model / "config.json", source["checkpoint_config"])
            run(name, "formal", device, plan["batch_size"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "run"))
    p.add_argument("models", nargs="*")
    p.add_argument("--device", default="cuda:5")
    args = p.parse_args()
    plan = read_json(PLAN)
    if args.action == "freeze":
        freeze(plan)
    else:
        collect(plan, args.models, args.device)


if __name__ == "__main__":
    main()
