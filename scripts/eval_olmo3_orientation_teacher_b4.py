"""Independently score three official teachers on the sealed prospective B4 programs."""

import argparse
from collections import Counter
import gc
import inspect
from pathlib import Path
from time import monotonic

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_paired_loop_generalization as panel
from scripts import olmo3_reciprocal_teacher_panel as teacher
from scripts import olmo3_trajectory_consolidation as shared
from scripts.ifeval_run import sha, verify, write_json


REPORT = panel.REPORT / "official_teachers_b4"
WORK = panel.WORK / "official_teachers_b4"
LOCK = REPORT / "protocol.json"
ROLES = teacher.DONORS


def freeze(gpu):
    original = panel.freeze()
    source = shared.pinned(teacher.LOCK)
    cases = shared.READ(panel.CASES)
    parent, = original["models"].values()
    base_tok = Tokenizer.from_file(str(Path(parent["path"]) / "tokenizer.json"))
    aliases = {}
    models = {role: source["models"][role] for role in ROLES}
    if (original["cap"] != 512 or 4 not in original["shapes"] or original["stops"] != source["stops"] or
            [r["id"] for r in cases] != original["cases"] or len(cases) != 24):
        raise ValueError("Expected the sealed 24 case B4 panel with shared stop rules")
    for role, model in models.items():
        tok = Tokenizer.from_file(str(Path(model["path"]) / "tokenizer.json"))
        for row in cases:
            if tok.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError(f"Frozen prompt is encoded differently by {role}")
        aliases[role] = [i for i in range(base_tok.get_vocab_size()) if base_tok.id_to_token(i) != tok.id_to_token(i)]
    settings = {"batch": 4, "cap": original["cap"], "stops": original["stops"]}
    files = [Path(__file__), panel.LOCK, teacher.LOCK, Path(teacher.__file__),
             Path(inspect.getfile(shared.OLD.generate))]
    plan = {"pins": {str(p): sha(p) for p in files}, "models": models, "settings": settings,
            "cases_sha256": original["cases_sha256"], "cases": original["cases"],
            "case_strata": dict(Counter(row["stratum"] for row in cases)), "assertions": original["assertions"],
            "explicit_groups": [[row["id"] for row in cases[i:i + 4]] for i in range(0, len(cases), 4)],
            "tokenizers_share_all_prompt_ids": True, "token_id_aliases_vs_student": aliases,
            "student_device": original["gpu"], "teacher_device": gpu, "torch": torch.__version__,
            "scope": "The same native cached BF16 SDPA generation, exact B4 groups, prompt token IDs, cap, "
                     "greedy rule and assertion plus native-EOS scorer. Teacher results are held separately "
                     "from all student fitting, selection, admission and primary-results files."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    if LOCK.exists() and shared.READ(LOCK) != plan:
        raise ValueError("The independently registered teacher arms changed")
    if not LOCK.exists():
        write_json(LOCK, plan)
    return plan, cases


def assess(plan, cases, role, device):
    raw, receipt = WORK / f"{role}_b4.json", REPORT / f"{role}_b4.json"
    if receipt.exists():
        checked = shared.READ(receipt)
        verify(LOCK, checked["protocol_sha256"])
        verify(raw, checked["raw_sha256"])
        return checked
    start = monotonic()
    model, tokenizer = teacher.open_role(plan, role, device)
    print("strict teacher loaded", role, round(monotonic() - start, 1), flush=True)
    started = monotonic()
    rows = shared.OLD.generate(model, tokenizer, cases, plan["settings"])
    torch.cuda.synchronize(device)
    wall = monotonic() - started
    pad = model.config.pad_token_id
    del model
    gc.collect()
    torch.cuda.empty_cache()
    cap, stops = plan["settings"]["cap"], plan["settings"]["stops"]
    if any(q["id"] != r["id"] or (r["finish"] == "eos") != (r["terminal"] in stops) or
           (r["finish"] != "eos" and len(r["tokens"]) != cap) for q, r in zip(cases, rows, strict=True)):
        raise ValueError("Generation order, native completion, or cap failed")
    counts = {}
    for band in (*plan["case_strata"], "all"):
        part = [r for q, r in zip(cases, rows, strict=True) if q["stratum"] == band or band == "all"]
        counts[band] = {"n": len(part), "strict": sum(r["strict"] for r in part),
                        "correct_assertions": sum(r["correct"] for r in part),
                        "native_eos": sum(r["finish"] == "eos" for r in part),
                        "strict_ids": [r["id"] for r in part if r["strict"]]}
    old_vocab = set(plan["token_id_aliases_vs_student"][role])
    info = {"role": role, "shape": 4, "protocol_sha256": sha(LOCK), "counts": counts,
            "gpu": device.index, "accelerator": torch.cuda.get_device_name(device),
            "pad_token": pad, "parameters": plan["models"][role]["parameters"], "wall_seconds": wall,
            "alias_token_occurrences": sum(t in old_vocab for r in rows for t in r["tokens"])}
    panel.runner.source.fixed.reserved.write_private(raw, info | {"rows": rows})
    receipt_value = info | {"raw_sha256": sha(raw)}
    write_json(receipt, receipt_value)
    print("sealed teacher", role, {k: v["strict"] for k, v in counts.items()}, round(wall, 1), flush=True)
    return receipt_value


def run(gpu):
    plan, cases = freeze(gpu)
    with shared.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        results = {}
        for role in ROLES:
            results[role] = assess(plan, cases, role, device)
            write_json(REPORT / "counts.json", {"protocol_sha256": sha(LOCK), "completed": results})
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, choices=(5, 1), default=5)
    args = cli.parse_args()
    run(args.gpu)
