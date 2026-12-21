"""Score the physical real-attention OLMo student on the full RACE development inputs."""

import argparse
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from export_olmo_full_race_reference import DATA, ROOT, SETTINGS, compare, read, verify
from drydistill.eval_data import read_jsonl, sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, sequences
from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_vocab_paired_parent import load_paired_parent_vocab


REFERENCE = Path("reports/query_compact/olmo3_vocab_paired_parent/real_attention_swap")
MATCH = ROOT / "matched_real_attention"
LOCK = MATCH / "protocol.json"
OUT = MATCH / "comparison.json"


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    race_lock = ROOT / "full_race_protocol.json"
    race_build = ROOT / "full_race_construction.json"
    reference_build = REFERENCE / "construction.json"
    race = read(race_build)
    quality = read(ROOT / "full_race_quality.json")
    verify(race_lock, race["protocol_sha256"])
    verify(race_build, quality["checkpoint_sha256"])
    old = read(reference_build)
    verify(REFERENCE / "protocol.json", old["protocol_sha256"])
    verify(reference_build, read(REFERENCE / "quality.json")["checkpoint_sha256"])
    model = old["model"]
    if model["sha256"]["tokenizer.json"] != race["sha256"]["tokenizer.json"]:
        raise ValueError("The two physical artifacts use different tokenizers")
    if model["parameters"] - race["parameters"] != 17_920:
        raise ValueError("Unexpected parameter gap in the physical comparison")
    paths = [Path(__file__), Path("scripts/export_olmo_full_race_reference.py"),
             race_lock, race_build, ROOT / "full_race_quality.json", reference_build,
             REFERENCE / "protocol.json", REFERENCE / "quality.json",
             *(Path("src/drydistill") / f for f in ("olmo_vocab_paired_parent.py", "olmo_vocab_parent.py",
                                                   "olmo_vocab_tail.py", "olmo_rope.py", "eval_score.py",
                                                   "eval_report.py", "eval_run.py"))]
    tasks = {}
    for task, folder in DATA.items():
        raw = ROOT / f"{task}_stock.jsonl"
        corpus = folder / f"{task}.jsonl"
        paths.extend((raw, corpus))
        tasks[task] = {"folder": str(folder), "race_stock_raw": str(raw), "corpus": str(corpus)}
    MATCH.mkdir(parents=True, exist_ok=True)
    plan = {"pins": {str(p): sha256(p) for p in paths}, "model": model, "race_parameters": race["parameters"],
            "tasks": tasks, "settings": SETTINGS, "comparison_seed": 2026121906,
            "scope": "Run only the unchanged real-attention model, with its registered native vocabulary load and "
                     "stock attention, on the identical RACE stock cohorts, tokenizer IDs and scoring windows. "
                     "Reuse the complete RACE stock rows. Compare paired NLL and disclose parameter difference."}
    save(LOCK, plan)
    return plan


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        raise FileExistsError(OUT)
    model_spec = plan["model"]
    path = Path(model_spec["path"])
    for name, digest in model_spec["sha256"].items():
        verify(path / name, digest)
    device = torch.device("cuda:3")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    model = load_paired_parent_vocab(path, device)
    if model.dtype != torch.bfloat16 or sum(t.numel() for t in model.parameters()) != model_spec["parameters"]:
        raise ValueError("The paired comparison loaded the wrong physical student")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    summary = {"protocol_sha256": sha256(LOCK), "quality": {}}
    settings = plan["settings"]
    with olmo_layer_rope(model):
        for task, spec in plan["tasks"].items():
            race = list(read_jsonl(Path(spec["race_stock_raw"])))
            prepared = list(batches(sequences(Path(spec["folder"]), task, tokenizer, settings["context"]), settings["batch"]))
            target_counts = {}
            for batch in prepared:
                for item in batch.rows:
                    target_counts[item.item] = target_counts.get(item.item, 0) + len(item.targets)
            if [(x["id"], x["tokens"]) for x in race] != sorted(target_counts.items()):
                raise ValueError("Preflight produced target IDs or token counts different from the frozen RACE stock run")
            current = score_task(model, prepared, settings["chunk"], settings["fused"])
            raw = MATCH / f"{task}_real_attention.jsonl"
            save(raw, current, lines=True)
            direct = compare(race, current)
            tokens = direct["target_tokens"]
            direct["real_attention_ppl"] = math.exp(sum(x["nll"] for x in current) / tokens)
            direct["race_ppl"] = direct.pop("candidate_ppl")
            direct["race_minus_real_attention_ppl_percent"] = direct.pop("difference_percent")
            direct["real_attention_raw_sha256"] = sha256(raw)
            direct["race_stock_raw_sha256"] = sha256(Path(spec["race_stock_raw"]))
            summary["quality"][task] = direct
            save(OUT, summary)
            print(task, direct, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    args = cli.parse_args()
    plan = freeze()
    print("protocol", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan)
