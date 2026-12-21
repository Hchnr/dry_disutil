"""Verify the previously frozen final-quantity receipts without loading a model."""

import argparse
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import audit_olmo31_arithmetic_final_quantity_policy as audit
from scripts import eval_olmo31_arithmetic_final_quantity_canonical as canonical
from scripts.ifeval_run import sha, write_json


def boxed_results():
    protocol = audit.freeze()
    cases = audit.READ(audit.BOOK)
    receipts = {
        role: audit.REPORT / f"{role}_boxed_crossover.json" for role in audit.ROLES
    }
    own = {
        role: audit.prior.load("natural", role, audit.prior.freeze()) for role in audit.ROLES
    }
    crossed = {role: audit.load(role, "boxed_crossover", protocol) for role in audit.ROLES}
    tokenizer = Tokenizer.from_file(str(Path(protocol["models"][audit.MATH]["path"]) / "tokenizer.json"))
    rows = []
    for pair in cases["boxes"]:
        primary, peer = (pair[key] for key in ("primary", "peer"))
        prefix = pair["prefix"]
        suffixes = []
        arms = {}
        for role in audit.ROLES:
            arm = {}
            for label, case in (("original", primary), ("opposite", peer)):
                case_id = case["id"]
                baseline = own[role][case_id]
                result = crossed[role][case_id]
                if result["applied"] != prefix or result["tokens"][:len(prefix)] != prefix:
                    raise ValueError(f"Original boxed history did not reproduce for {role} {case_id}")
                suffixes.append(result["tokens"][len(prefix):])
                suffix = tokenizer.decode(suffixes[-1], skip_special_tokens=False)
                numbers = [match["value"].replace(",", "") for match in audit.BOX.finditer(suffix)]
                arm[label] = {
                    "native": audit.result(baseline),
                    "same_history": audit.result(result),
                    "native_token_exact": baseline["tokens"] == result["tokens"],
                    "suffix_boxed_values": numbers,
                }
            arms[role] = arm

        same_suffixes = all(first == suffixes[0] for first in suffixes)
        ended = all(
            result["same_history"]["finish"] == "eos" for role in arms.values() for result in role.values()
        )
        same_boxed_values = all(
            result["suffix_boxed_values"] == [peer["answer"]] for role in arms.values() for result in role.values()
        )
        rows.append({
            "id": primary["id"], "peer": peer["id"], "structure": primary["structure"],
            "prefix_tokens": len(prefix), "all_four_suffixes_identical": same_suffixes,
            "suffix_tokens": len(suffixes[0]), "all_natural_eos": ended,
            "all_submit_opposite_box": same_boxed_values, "models": arms,
        })

    summary = {
        "pairs": len(rows),
        "suffix_identical_pairs": sum(row["all_four_suffixes_identical"] for row in rows),
        "all_natural_eos_pairs": sum(row["all_natural_eos"] for row in rows),
        "all_submit_opposite_box_pairs": sum(row["all_submit_opposite_box"] for row in rows),
        "same_history_strict": {
            role: {
                label: sum(row["models"][role][label]["same_history"]["strict"] for row in rows)
                for label in ("original", "opposite")
            }
            for role in audit.ROLES
        },
    }
    write_json(audit.REPORT / "boxed_results.json", {
        "protocol_sha256": sha(audit.LOCK), "casebook_sha256": sha(audit.BOOK),
        "verification_script_sha256": sha(Path(__file__)),
        "receipts_sha256": {str(path): sha(path) for path in receipts.values()},
        "summary": summary, "rows": rows,
    })
    print(summary, flush=True)


def prompt_comparison():
    before_protocol = audit.freeze()
    after_protocol = canonical.freeze()
    before_book = audit.READ(audit.BOOK)
    after_book = audit.READ(canonical.BOOK)
    if before_book["ordinary"]["confirm"] != after_book["ordinary"]["confirm"]:
        raise ValueError("The sealed confirmation was changed during prompt diagnosis")
    before_dev = {case["id"]: case for case in before_book["ordinary"]["dev"]}
    after_dev = {case["id"]: case for case in after_book["ordinary"]["dev"]}
    roles = {}
    pinned_receipts = {}
    for case_id, original in before_dev.items():
        revised = after_dev[case_id]
        fields = {k for k in original if k not in {"prompt", "input_ids"}}
        if any(original[k] != revised[k] for k in fields) or original["input_ids"] == revised["input_ids"]:
            raise ValueError(f"Pair is not a prompt-only comparison for {case_id}")

    for role in audit.ROLES:
        old = audit.load(role, "ordinary", before_protocol)
        with patch.multiple(audit, REPORT=canonical.REPORT, WORK=canonical.WORK, LOCK=canonical.LOCK):
            new = audit.load(role, "ordinary", after_protocol)
        if old.keys() != new.keys() or old.keys() != before_dev.keys():
            raise ValueError(f"Incomplete or differently paired dev receipts for {role}")
        if before_protocol["models"][role] != after_protocol["models"][role]:
            raise ValueError(f"Model identity changed between prompts for {role}")
        t = Tokenizer.from_file(str(Path(after_protocol["models"][role]["path"]) / "tokenizer.json"))
        rows = {}
        alternate_details = {form: {} for form in ("ordinary", "canonical")}
        for case_id, q in before_dev.items():
            rows[case_id] = {}
            for form, results in (("ordinary", old), ("canonical", new)):
                raw = results[case_id]
                text = t.decode(raw["tokens"], skip_special_tokens=False)
                rows[case_id][form] = {
                    "strict": raw["strict"],
                    "raw": raw["raw_correct"],
                    "eos": raw["finish"] == "eos",
                    "empty_answer_eos": raw["finish"] == "eos" and text.strip() == "Answer:",
                    "explicit_alternate": raw["explicit_answer"] == q["alternative"],
                }
                if rows[case_id][form]["explicit_alternate"]:
                    mentions = {match.replace(",", "") for match in audit.NUM.findall(text)}
                    alternate_details[form][case_id] = {
                        "requested_value_mentioned": q["answer"] in mentions,
                        "opposite_value_mentioned": q["alternative"] in mentions,
                        "finish": raw["finish"], "native_peer_strict": results[q["peer"]]["strict"],
                        "scalar_answer_markers": len(list(audit.MARK.finditer(text))),
                    }
        counts = {
            form: {key: sum(row[form][key] for row in rows.values()) for key in (
                "strict", "raw", "eos", "empty_answer_eos", "explicit_alternate",
            )} for form in ("ordinary", "canonical")
        }
        roles[role] = {
            "n": len(rows), "counts": counts,
            "strict_gains": sum(row["canonical"]["strict"] and not row["ordinary"]["strict"] for row in rows.values()),
            "strict_losses": sum(row["ordinary"]["strict"] and not row["canonical"]["strict"] for row in rows.values()),
            "rows": rows, "explicit_alternate_details": alternate_details,
        }
        for report in (audit.REPORT, canonical.REPORT):
            path = report / f"{role}_ordinary.json"
            pinned_receipts[str(path)] = sha(path)

    write_json(canonical.REPORT / "prompt_comparison.json", {
        "ordinary_protocol_sha256": sha(audit.LOCK), "canonical_protocol_sha256": sha(canonical.LOCK),
        "verification_script_sha256": sha(Path(__file__)), "receipt_sha256": pinned_receipts,
        "unchanged_confirmation": len(before_book["ordinary"]["confirm"]), "roles": roles,
    })
    print({role: {k: v for k, v in values.items() if k not in {"rows", "explicit_alternate_details"}}
           for role, values in roles.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("boxed", "prompt", "all"), nargs="?", default="all")
    selected = cli.parse_args().action
    if selected in {"boxed", "all"}:
        boxed_results()
    if selected in {"prompt", "all"}:
        prompt_comparison()
