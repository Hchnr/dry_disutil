"""Report original F and separate held-out IFEval evidence for the locked fusion."""

import argparse
import json
from contextlib import chdir
from pathlib import Path

import numpy as np

from drydistill.eval_report import metrics, read_run
from drydistill.generation_report import bootstrap, read_scores
from scripts.ifeval_compare import read
from scripts.ifeval_confirm import table, verify_choice
from scripts.ifeval_fusion_scores import CODING_ROOT
from scripts.ifeval_run import REPORTS, write_table

GENERAL_REFERENCE = Path("results/eval/f")
GENERAL_CURRENT = Path("results/ifeval_fusion/general/f")
TEACHERS = ("olmo-math", "olmo-code", "olmo-if")
HISTORICAL = ("mean", "allocate")
BASE = "olmo-base"
DONORS = ("olmo-code", "olmo-if")


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def coverage(name, candidate, donors):
    success = candidate.astype(bool)
    union = donors.astype(bool).any(axis=0)
    return {
        f"{name}_donor_union_correct": int(union.sum()),
        f"{name}_outside_donor_union_correct": int((success & ~union).sum()),
        f"{name}_donor_union_missed": int((~success & union).sum()),
    }


def general_reports(names, gen_artifacts):
    reference = read_run(GENERAL_REFERENCE / BASE)
    results = {}
    for name in names:
        current = name == "olmo-if" or name.startswith("code-if-")
        run = read_run((GENERAL_CURRENT if current else GENERAL_REFERENCE) / name)
        digest_key = "source.json" if name.startswith("olmo-") else "fusion.json"
        if run[0]["alias"] != name or run[0]["source_hashes"][digest_key] != gen_artifacts[name]:
            raise ValueError(f"generation and general evaluation used different checkpoints for {name}")
        results[name] = metrics(run, reference)
    return results


def original_specialty(names, selected, gen, gen_extras, general):
    if {t: ar.shape[1] for t, ar in gen.items()} != {"gsm8k": 1319, "humaneval": 164}:
        raise ValueError("original F requires both complete test tasks")
    values, draws = bootstrap(gen, 10000, 20261217)
    experts = [names.index(name) for name in TEACHERS]
    inputs = [names.index(name) for name in DONORS]
    reference = draws["specialty"][experts].max(axis=0)
    rows = []
    for i, name in enumerate(names):
        score = values["specialty"][i]
        diff = score - values["specialty"][experts].max()
        low, high = interval(draws["specialty"][i] - reference)
        row = {
            "model": name,
            "parameters": gen_extras[name]["parameters"],
            "gsm8k_correct": int(gen["gsm8k"][i].sum()),
            "humaneval_correct": int(gen["humaneval"][i].sum()),
            "gsm8k_pct": values["gsm8k"][i],
            "humaneval_pct": values["humaneval"][i],
            "math_code_equal_weight": score,
            "vs_best_teacher_pp": diff,
            "vs_best_teacher_95_low_pp": low,
            "vs_best_teacher_95_high_pp": high,
            "gsm8k_at_limit": gen_extras[name]["gsm8k_length_limit"],
            "humaneval_at_limit": gen_extras[name]["humaneval_length_limit"],
            "gsm8k_marked_correct": gen_extras[name]["marked_correct"],
            "gsm8k_fallback_correct": gen_extras[name]["fallback_correct"],
            "generated_tokens": gen_extras[name]["tokens"],
            "general_macro": general[name]["macro"],
            "general_delta_vs_base_pp": general[name]["macro_pp"],
            "general_95_low_pp": general[name]["macro_pp_low"],
            "general_95_high_pp": general[name]["macro_pp_high"],
            "general_guard": general[name]["general_guard"],
            "wiki_ppl": general[name]["ppl"],
            "original_f_joint": "reference",
        }
        for task, scores in gen.items():
            row.update(coverage(task, scores[i], scores[inputs]))
        if gen_extras[name]["parameters"] != general[name]["num_parameters"]:
            raise ValueError("generation and general evaluation used unequal model sizes")
        if name == selected:
            if row["parameters"] != 7_298_011_136:
                raise ValueError("the selected fusion changed parameter count")
            if high <= 0 or row["general_guard"] == "fail":
                row["original_f_joint"] = "fail"
            elif low > 0 and row["general_guard"] == "pass":
                row["original_f_joint"] = "pass"
            else:
                row["original_f_joint"] = "inconclusive"
        rows.append(row)
    paired = []
    idx = names.index(selected)
    for task in (*gen, "specialty"):
        for ref in (BASE, *DONORS):
            j = names.index(ref)
            low, high = interval(draws[task][idx] - draws[task][j])
            paired.append(
                {
                    "task": task,
                    "model": selected,
                    "reference": ref,
                    "diff_pp": values[task][idx] - values[task][j],
                    "paired_95_low_pp": low,
                    "paired_95_high_pp": high,
                }
            )
    return rows, paired


def instruction_and_three_task(selected, names, gen, gen_artifacts):
    keys = json.loads((REPORTS / "ifeval_diag_split.json").read_text())["holdout"]
    if len(keys) != 413:
        raise ValueError("incorrect project IFEval holdout size")
    matched = read(REPORTS / "ifeval_holdout_per_item.csv", keys)
    trio = [*DONORS, selected]
    summaries = {r["model"]: r for r in table(REPORTS / "ifeval_holdout.csv")}
    for name in trio:
        if summaries[name]["checkpoint_manifest_sha256"] != gen_artifacts[name]:
            raise ValueError(f"generation and held-out IFEval used different checkpoints for {name}")
    ids = [names.index(n) for n in trio]
    rng = np.random.default_rng(20261218)
    boot_keys = rng.integers(len(keys), size=(10000, len(keys)))
    instr = np.array([[matched[n][k]["strict"] for k in keys] for n in trio], dtype=np.float64)
    instr_draw = 100 * instr[:, boot_keys].mean(axis=2)
    pos = np.mean([gen[k][ids].mean(axis=1) * 100 for k in gen] + [100 * instr.mean(axis=1)], axis=0)
    sample = [instr_draw]
    for k in gen:
        ar = gen[k][ids]
        boot_ids = rng.integers(ar.shape[1], size=(10000, ar.shape[1]))
        sample.append(100 * ar[:, boot_ids].mean(axis=2))
    macro_draws = np.mean(sample, axis=0)
    result = []
    for i, name in enumerate(trio):
        strict = 100 * instr[i].mean()
        best_instr = 100 * instr[:2].mean(axis=1).max()
        low, high = interval(instr_draw[i] - instr_draw[:2].max(axis=0))
        low_mix, high_mix = interval(macro_draws[i] - macro_draws[:2].max(axis=0))
        result.append(
            {
                "model": name,
                "ifeval_prompts": len(keys),
                "ifeval_strict_correct": int(instr[i].sum()),
                "ifeval_strict_pct": strict,
                "ifeval_loose_correct": sum(matched[name][k]["loose"] for k in keys),
                "ifeval_at_limit": sum(matched[name][k]["at_limit"] for k in keys),
                "ifeval_vs_best_donor_pp": strict - best_instr,
                "ifeval_vs_best_95_low_pp": low,
                "ifeval_vs_best_95_high_pp": high,
                **coverage("ifeval", instr[i], instr[:2]),
                "three_task_equal_weight": pos[i],
                "three_task_vs_best_donor_pp": pos[i] - pos[:2].max(),
                "three_task_vs_best_95_low_pp": low_mix,
                "three_task_vs_best_95_high_pp": high_mix,
            }
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--original-only", action="store_true", help="report original F before held-out IFEval finishes"
    )
    args = p.parse_args()
    locked = verify_choice()
    selected = locked["selected"]
    names = [BASE, *TEACHERS, *HISTORICAL, selected]
    with chdir(CODING_ROOT):
        generation_root = Path("results/generation")
        gen, extras = read_scores(generation_root, names, "formal")
        gen_artifacts = {
            name: json.loads((generation_root / name / "formal.config.json").read_text())["model_hash"]
            for name in names
        }
    if gen_artifacts[selected] != locked["selected_manifest_sha256"]:
        raise ValueError("the selected model changed after the diagnostic lock")
    if any(gen_artifacts[name] != digest for name, digest in locked["donor_manifests"].items()):
        raise ValueError("an input teacher changed after the diagnostic lock")
    general = general_reports(names, gen_artifacts)
    write_table(REPORTS / "ifeval_fusion_formal_general.csv", list(general.values()))
    original, paired = original_specialty(names, selected, gen, extras, general)
    write_table(REPORTS / "ifeval_fusion_formal_original_f.csv", original)
    write_table(REPORTS / "ifeval_fusion_formal_paired.csv", paired)
    if not args.original_only:
        three = instruction_and_three_task(selected, names, gen, gen_artifacts)
        write_table(REPORTS / "ifeval_fusion_formal_instruction.csv", three)
    print(selected, next(row for row in original if row["model"] == selected), flush=True)


if __name__ == "__main__":
    main()
