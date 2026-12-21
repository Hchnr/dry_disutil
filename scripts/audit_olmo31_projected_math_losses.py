"""Describe matched earlier strict losses without emitting any prompts or task identities."""

from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from scripts import eval_olmo31_native_math_holdout as native
from scripts import eval_olmo31_projected_axes_matched as earlier
from scripts import fit_olmo31_projected_math_axes as fit
from scripts import report_olmo31_projected_axes_earlier_math as report
from scripts.ifeval_run import sha, verify, write_json

ROLE, PARENT = earlier.ROLE, "role_readout_fit_compact"
READ = fit.READ


def first_fork(reference, target):
    marker = "termination"
    for i, (x, y) in enumerate(zip(reference, target)):
        if x != y:
            return i, x, y
    width = min(len(reference), len(target))
    return (
        width,
        reference[width] if width < len(reference) else marker,
        target[width] if width < len(target) else marker,
    )


def digest_group(bank, role, view, plan):
    return earlier.load_group("fourth", role, view, plan, bank.REPORT, bank.WORK, bank.LOCK, bank)


def run():
    directory = fit.REPORT / fit.ROLE
    physical_path = directory / "physical_audit.json"
    physics = READ(physical_path)
    verify(fit.LOCK, physics["protocol_sha256"])
    actual = {r["row"] for r in physics["exact_changed_rows"] if r["changed"]}
    tok = Tokenizer.from_file(str(Path(physics["checkpoint"]) / "tokenizer.json"))
    summaries, packets = {}, {}
    sparse = Counter()
    for name, bank in report.REGISTRIES.items():
        plan = bank.freeze()
        positions, in_or_out, endings = [], Counter(), Counter()
        same, stable, losses, gains = 0, 0, 0, 0
        for group in native.GROUPS:
            control, p = digest_group(bank, PARENT, group, plan)
            child, c = digest_group(bank, ROLE, group, plan)
            packets.update(p | c)
            if control.keys() != child.keys() or len(control) != 36:
                raise ValueError("Expected exactly two registered 36-row wordings")
            for key, ref in control.items():
                out = child[key]
                same += (ref["tokens"], ref["finish"]) == (out["tokens"], out["finish"])
                stable += ref["strict"] == out["strict"]
                gains += out["strict"] and not ref["strict"]
                if not ref["strict"] or out["strict"]:
                    continue
                losses += 1
                i, old, new = first_fork(ref["tokens"], out["tokens"])
                positions.append(i)
                if old in actual:
                    sparse[old, "previous_choice"] += 1
                if new in actual:
                    sparse[new, "projected_choice"] += 1
                in_or_out[f"old_changed={int(old in actual)},new_changed={int(new in actual)}"] += 1
                endings[
                    f"finish={out['finish']},correct={int(out['correct'])},length={len(out['tokens'])}"
                ] += 1
        summaries[name] = {
            "whole_sequence_and_stop_stable": same,
            "strict_label_stable": stable,
            "gains": gains,
            "losses": losses,
            "zero_based_first_fork_positions_sorted": sorted(positions),
            "first_fork_touches_written_rows": dict(in_or_out),
            "projected_ends_of_original_strict_losses": dict(endings),
        }
    if sum(x["losses"] for x in summaries.values()) != 6 or any(x["gains"] for x in summaries.values()):
        raise ValueError("No longer the confirmed six matched net losses")
    rows = [
        {"row": i, "surface": tok.decode([i], skip_special_tokens=False), "role": role, "count": n}
        for (i, role), n in sorted(sparse.items())
    ]
    final = {
        "fit_protocol_sha256": sha(fit.LOCK),
        "physical_sha256": sha(physical_path),
        "actual_nonidentical_row_count": len(actual),
        "receipts_sha256": packets,
        "summaries": summaries,
        "written_rows_in_first_forks": rows,
        "scope": "After matched evaluation, compare the first differing generated token and final score on "
        "all strict losses against the original two-line compact. No case identity or task text is exported.",
    }
    write_json(fit.REPORT / "matched_earlier_divergences.json", final)
    print(summaries, rows, flush=True)


if __name__ == "__main__":
    run()
