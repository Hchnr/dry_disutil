"""Verify paired operator switches separately from full native arithmetic accuracy."""

from pathlib import Path

from scripts import audit_olmo31_arithmetic_operator_local_replication as local
from scripts.ifeval_run import sha, verify, write_json


def report():
    p = local.freeze()
    branch = local.branch
    refs, summaries, details = {}, {}, {}
    tok = {role: branch.tokenize(p, role) for role in branch.ROLES}
    for split, casebook in local.READ(branch.CASES).items():
        cases = {q["id"]: q for q in casebook}
        path = local.REPORT / f"result_{split}.json"
        result = local.READ(path)
        verify(local.LOCK, result["protocol"])
        expected_rows = local.registered(p, split)
        if [q["original"] for q in expected_rows] != [q["original"] for q in result["rows"]]:
            raise ValueError(f"The declared shared histories changed in {split}")
        replayed = {}
        for role in branch.ROLES:
            seen = local.READ(local.REPORT / f"{role}_replayed_{split}.json")
            verify(local.LOCK, seen["protocol"])
            verify(seen["raw"], seen["sha256"])
            if seen["model"] != p["models"][role]:
                raise ValueError(f"Model identity changed in {split}/{role}")
            replayed[role] = local.READ(seen["raw"])["operator"]
        refs[str(path)] = sha(path)

        rows = []
        for cell, history in zip(result["rows"], expected_rows, strict=True):
            row = {k: cell[k] for k in ("original", "peer", "family", "kind")}
            arms = {}
            for role, sides in cell["operator"]["arms"].items():
                arms[role] = {}
                for side, output in sides.items():
                    case = cases[cell[side]]
                    expected = "+" if case["sign"] == 1 else "-"
                    observed = output["next_operator_retrieved"]
                    gaps = output["operator_margins"]
                    delta = gaps["plus"] - gaps["minus"] if gaps.keys() == {"plus", "minus"} else None
                    equation = output["first_free_equation"]
                    trace = replayed[role][cell[side]]
                    prefix = history["operator"]["prefix"]
                    text = tok[role].decode(trace["tokens"], skip_special_tokens=False)
                    prefix_chars = len(tok[role].decode(prefix, skip_special_tokens=False))
                    after = [eq for eq in branch.semantic(text, case)["equations"] if eq["op_start"] >= prefix_chars]
                    if next(iter(after), None) != equation:
                        raise ValueError(f"The first free operator proof drifted in {split}/{role}/{cell[side]}")
                    repair = None
                    if equation and equation["true_equality"] and equation["sign"] != case["sign"]:
                        repair = next((eq for eq in after[1:] if eq["true_equality"] and eq["sign"] == case["sign"]), None)
                    arms[role][side] = {
                        "expected_operator": expected, "native_operator": observed,
                        "expected_native_operator": expected == observed, "plus_minus_logit_gap": delta,
                        "exact_first_target_equation": output["correct_first_free_equation"],
                        "first_equation": equation["text"] if equation else None,
                        "strict_whole_answer": output["strict"],
                        "strict_single_terminal_label": output["strict_unambiguous"],
                        "native_eos": output["eos"], "native_self_exact": output["same_as_own_native"],
                        "later_exact_target_recalculation": None if repair is None else {
                            "equation": repair["text"],
                            "free_tokens_to_equation": branch.cut_for(tok[role], trace["tokens"], repair["end"]) - len(prefix),
                            "mark": output["explicit_answer"], "native_eos": output["eos"],
                            "final_exact_and_eos": output["strict_unambiguous"],
                        },
                    }
                plus = next(v for v in arms[role].values() if v["expected_operator"] == "+")
                minus = next(v for v in arms[role].values() if v["expected_operator"] == "-")
                terms = plus["plus_minus_logit_gap"], minus["plus_minus_logit_gap"]
                arms[role]["delta_plus_requested_minus_requested"] = (
                    terms[0] - terms[1] if all(term is not None for term in terms) else None
                )
            rows.append(row | {"roles": arms})
        details[split] = rows
        summaries[split] = {}
        for role in branch.ROLES:
            role_rows = [q["roles"][role] for q in rows]
            summary = {"pairs": len(rows)}
            for metric in ("expected_native_operator", "exact_first_target_equation", "strict_whole_answer",
                           "strict_single_terminal_label", "native_eos", "native_self_exact"):
                summary[metric] = {side: sum(q[side][metric] for q in role_rows) for side in ("original", "peer")}
                summary[metric]["both"] = sum(q["original"][metric] and q["peer"][metric] for q in role_rows)
            summary["quantitative_scope_logit_gaps"] = [
                q["delta_plus_requested_minus_requested"] for q in role_rows
            ]
            summary["later_recalculations_strict"] = sum(bool(row[side]["later_exact_target_recalculation"]
                and row[side]["later_exact_target_recalculation"]["final_exact_and_eos"])
                for row in role_rows for side in ("original", "peer"))
            summaries[split][role] = summary
    out = {"protocol": sha(local.LOCK), "scorer_sha256": sha(Path(__file__)),
           "results_sha256": refs, "summary": summaries, "details": details}
    write_json(local.REPORT / "paired_operator_summary.json", out)
    print(summaries, flush=True)


if __name__ == "__main__":
    report()
