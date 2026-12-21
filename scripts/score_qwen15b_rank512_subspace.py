"""Score one fixed rank-512 slice of the fitted rank-1024 Qwen vocabulary."""

import argparse
import gc
import math
import shutil
from pathlib import Path

import torch
from report_query_frontier import relative, save as csv_save
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from score_qwen15b_ffn_kl_fold import verified
from score_qwen15b_ffn_layer2_factorial import REPORT as FACTORIAL, fixed_inputs
from score_qwen15b_multilingual_ffn import REPORT as BALANCED, check_rows, formal, language
from score_qwen15b_vocab_subspace import ASSETS, FILES, hash_weight, model_for, read

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.eval_run import save
from drydistill.eval_score import score_task

REPORT = FACTORIAL.parent / "qwen15b_rank512_subspace"
WORK = Path("/tmp/dry_disutil_20261218/qwen15b_rank512_subspace")
ARM, BASELINE = "rank512", "other_layers"
SPECTRAL_SOURCE = Path("scripts/score_qwen15b_multilingual_subspace.py")
QUALITY = FACTORIAL / "general_quality"
WIDTH = 512


def freeze(args):
    original, built = (read(FACTORIAL / name) for name in ("plan.json", "construction.json"))
    previous = read(BALANCED / "plan.json")
    base_path = Path(original["work"]) / BASELINE
    vocabulary = read(base_path / "mapping.json")
    if vocabulary["subspace_rank"] != 1024 or vocabulary["subspace_rows"] != 27264 or vocabulary["logical_size"] != 151936:
        raise ValueError("Expected the verified ordered rank-1024 factors and all original logical IDs")
    if read(QUALITY / "quality_gate_decisions.json")[BASELINE]["qualification"] != "pass":
        raise ValueError("The physical source must be exactly the already-scored 37-swap entity")
    source_code = SPECTRAL_SOURCE.read_text()
    known_order = ("eigen, axes = torch.linalg.eigh(weighted.T @ weighted)",
                   "axis = axes[:, -RANK:].contiguous()", "coeff = weight[selected] @ lower @ axis",
                   "coeff, basis = (coeff * magnitudes).to(torch.bfloat16), (basis / magnitudes[:, None]).to(torch.bfloat16)")
    if not all(value in source_code for value in known_order):
        raise ValueError("The source factors' ordering is not verified")
    reference = {}
    for stage in ("priority_c4_ru", "other_opus"):
        folder = Path(original["work"]) / "raw" / stage
        reference[stage] = {role: {"path": str(folder / f"{role}.json"), "sha256": sha256(folder / f"{role}.json")}
                            for role in ("teacher", BASELINE)}
    historical = {}
    for stage in ("development", "independent", "formal"):
        score = Path(original["work"]) / "scores" / stage
        for path in score.iterdir():
            folder = path / BASELINE
            if (folder / "collected.json").exists():
                names = ("collected.json", f"{path.name}.jsonl")
                historical[f"{stage}/{path.name}"] = {"path": str(folder), "hashes": {name: sha256(folder / name) for name in names}}
    dropped = (1024 - WIDTH) * (vocabulary["subspace_rows"] + 1536)
    count = original["physical_parameters"] - dropped
    if count != 1_505_051_648:
        raise ValueError("The exact rank-512 physical budget changed")
    files = [FACTORIAL / f for f in ("plan.json", "construction.json", "priority_c4_ru/summary.csv", "other_opus/summary.csv")]
    files += [QUALITY / "quality_gate_decisions.json", SPECTRAL_SOURCE,
              Path(__file__), Path("src/drydistill/qwen_vocab_subspace.py")]
    return {**previous, "work": str(args.work), "device": args.device,
            "parameters": {ARM: count, BASELINE: original["physical_parameters"]},
            "fixed_rank1024_path": str(base_path), "fixed_rank1024_files": built["files"][BASELINE],
            "factorial_inputs": original, "exact_extra_saved_parameters": dropped,
            "role_of_old_holdouts": "already exposed to their rank-1024 checkpoint; confirmation, not a fresh holdout",
            "rank_rule": "Original eigenvalues were sorted ascending and only diagonally rescaled. "
                         "Keep the greatest 512 directions, i.e. stored indices 512..1023 of both factors. "
                         "Keep the row mapping, factors' BF16 values, all other weights and tokenizer unchanged.",
            "formal_continuation": "evaluate the full original gate if the new C4 and all six OPUS confirmation "
                                   "upper limits stay at most +2% and original independent PG-19 clears +2%; "
                                   "report original C4 separately without relaxing its requirement",
            "calibration": {"new_tokens": 0, "model_forwards_to_construct": 0, "gradients": 0},
            "references": {str(p): sha256(p) for p in files},
            "rank1024_reference": reference, "rank1024_historical_english": historical}


@torch.inference_mode()
def build(args, plan):
    base = Path(plan["fixed_rank1024_path"])
    if any(hash_weight(base / name) != value for name, value in plan["fixed_rank1024_files"].items()):
        raise ValueError("A fixed rank1024 model component changed")
    factors = load_file(base / "vocabulary.safetensors", device=args.device)
    basis, coeff = [factors[k] for k in ("basis", "coefficients")]
    if basis.shape != (1024, 1536) or coeff.shape != (27264, 1024) or basis.dtype != coeff.dtype or basis.dtype != torch.bfloat16:
        raise ValueError("Expected the exact frozen shared vocabulary factors")
    gram_c, gram_b = coeff.float().T @ coeff.float(), basis.float() @ basis.float().T
    energy = (gram_c * gram_b).double()
    row_l2 = (gram_c.diagonal() * gram_b.diagonal()).sqrt()
    selected = {"basis": basis[-WIDTH:].contiguous().cpu(), "coefficients": coeff[:, -WIDTH:].contiguous().cpu()}
    diagnostics = {"relative_frobenius_of_dropped_factor_product": float((energy[:-WIDTH, :-WIDTH].sum() / energy.sum()).sqrt()),
                   "represented_factor_energy_retained_ratio": float(energy[-WIDTH:, -WIDTH:].sum() / energy.sum()),
                   "median_rank_one_frobenius_retained": float(row_l2[-WIDTH:].median()),
                   "median_rank_one_frobenius_dropped": float(row_l2[:-WIDTH].median())}
    path = args.work / ARM
    path.mkdir(exist_ok=True)
    for name in (*ASSETS, "config.json"):
        shutil.copyfile(base / name, path / name)
    model_path = path / "model.safetensors"
    if not model_path.exists():
        model_path.symlink_to((base / "model.safetensors").resolve())
    if model_path.resolve() != (base / "model.safetensors").resolve():
        raise ValueError("Changed the original BF16 weights when reducing the factor rank")
    output = path / "vocabulary.safetensors"
    pending = output.with_suffix(".partial")
    save_file(selected, pending, metadata={"format": "pt"})
    pending.replace(output)
    with safe_open(path / "model.safetensors", framework="pt") as body, safe_open(output, framework="pt") as vocab:
        count = sum(math.prod(f.get_slice(k).get_shape()) for f in (body, vocab) for k in f.keys())
        if any(not vocab.get_tensor(key).view(torch.int16).equal(value.view(torch.int16)) for key, value in selected.items()):
            raise ValueError("Truncation must preserve selected BF16 weights exactly")
    if count != plan["parameters"][ARM]:
        raise ValueError("Stored BF16 tensors did not meet the exact budget")
    mapping = {**read(base / "mapping.json"), "parameters": count, "subspace_rank": WIDTH,
               "plan_sha256": sha256(args.report / "plan.json"), "rank_direction_interval": [512, 1024]}
    save(path / "mapping.json", mapping)
    physical = model_for(args, ARM)
    largest = mapping["physical_size"]
    text_ids = [i for i, row in enumerate(mapping["tail_to_prototype"][:151665]) if row >= largest][:8]
    first = torch.tensor(text_ids, device=args.device)[None]
    out = physical(input_ids=first, use_cache=True, logits_to_keep=1)
    if (out.logits.shape != (1, 1, 151936) or not out.logits.isfinite().all()
            or sum(p.numel() for p in physical.parameters()) != count
            or physical.lm_head.basis is not physical.get_input_embeddings().basis
            or physical.lm_head.coefficients is not physical.get_input_embeddings().coefficients):
        raise ValueError("Native BF16 input/output and shared physical factors did not load")
    record = {"plan_sha256": sha256(args.report / "plan.json"), "parameters": count,
              "native_weight_count_verified": True, "unchanged_non_factor_model_sha256": hash_weight(model_path),
              "files": {ARM: {name: hash_weight(path / name) for name in (*FILES, "vocabulary.safetensors")}},
              "factor_statistics": diagnostics}
    save(args.report / "construction.json", record)
    print("Physical 2.504521% Qwen factors", count, diagnostics, flush=True)
    return record


def heldouts(args, plan):
    packed = fixed_inputs(plan["factorial_inputs"])
    loaded = model_for(args, ARM)
    output = args.report / "recent_confirmation"
    output.mkdir(exist_ok=True)
    summary, records = [], []
    for stage, named in plan["rank1024_reference"].items():
        old = {}
        for arm, mark in named.items():
            path = Path(mark["path"])
            if sha256(path) != mark["sha256"]:
                raise ValueError("Previously scored paired raw cache changed")
            old[arm] = read(path)
        for cohort in old["teacher"]:
            rows = score_task(loaded, packed[cohort], plan["factorial_inputs"]["settings"]["logits_chunk"], True)
            for name, reference in old.items():
                check_rows(rows, reference[cohort])
                ppl, delta, lo, hi = relative(rows, reference[cohort])
                summary.append({"cohort": cohort, "reference": name, "items": len(rows), "ppl": ppl,
                                "relative_percent": delta, "lower": lo, "upper": hi})
            records.extend({"cohort": cohort, "id": row["id"], "tokens": row["tokens"], "candidate_nll": row["nll"],
                            **{f"{name}_nll": previous[cohort][i]["nll"] for name, previous in old.items()}}
                           for i, row in enumerate(rows))
            print("Rank512 paired", cohort, len(rows), summary[-2]["relative_percent"], summary[-2]["upper"], flush=True)
            csv_save(output / "summary.csv", summary)
            csv_save(output / "per_document.csv", records)
    del loaded
    gc.collect()
    torch.cuda.empty_cache()
    passed = all(row["upper"] <= 2 for row in summary if row["reference"] == "teacher")
    save(output / "decision.json", {"all_teacher_upper_percent_le_2": passed, "summary_sha256": sha256(output / "summary.csv")})
    return passed


def historical(args, plan):
    language(args, plan, "development", [ARM])
    language(args, plan, "independent", [ARM])
    for stage in ("development", "independent"):
        rows = []
        for spec in plan[stage].values():
            task = spec["task"]
            new = read_run(args.work / "scores" / stage / task / ARM)[1][task]
            reference = read_run(verified(plan["rank1024_historical_english"][f"{stage}/{task}"]))[1][task]
            check_rows(new, reference)
            _, delta, lo, hi = relative(new, reference)
            rows.append({"task": task, "relative_percent": delta, "lower": lo, "upper": hi, "items": len(new)})
        csv_save(args.report / stage / "paired_rank1024.csv", rows)
    import csv
    with (args.report / "independent/summary.csv").open() as file:
        tests = list(csv.DictReader(file))
    return all(float(row["upper"]) <= 2 for row in tests if row["reference"] == "teacher" and "pg19" in row["task"])


def run(args):
    args.work.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    plan = freeze(args)
    path = args.report / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Changed the one frozen weight-only rank choice")
    if not path.exists():
        save(path, plan)
    if args.action == "freeze":
        return
    stored = args.report / "construction.json"
    physical = read(stored) if stored.exists() else build(args, plan)
    if physical["plan_sha256"] != sha256(path) or any(hash_weight(args.work / ARM / f) != h
                                                   for f,h in physical["files"][ARM].items()):
        raise ValueError("The exact rank-512 BF16 physical weights changed")
    before = heldouts(args, plan)
    pg = historical(args, plan)
    if before and pg:
        formal(args, {**plan, "old_language": plan["rank1024_historical_english"]}, physical, [ARM])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--device", choices=("cuda:7",), default="cuda:7")
    run(parser.parse_args())
