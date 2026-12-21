"""Explain exact continuation and execution changes on the fixed 88-case holdout."""

import re
from collections import Counter
from pathlib import Path
from statistics import median

from scripts import math_delta_path_protocol as protocol
from scripts.audit_math_code_channel_formal import common_prefix, findings
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_code_readiness import read_json

OUT = REPORTS / "math_delta_path_holdout_behavior.json"


def code_entry(item, output):
    signature = re.search(r"\bassert\s+(\w+)\s*\(", item["tests"][0])
    if signature is None:
        return None
    source = re.split(r"\n(?:assert |# Example|if __name__|print\(|\x60\x60\x60)", output["text"], maxsplit=1)[0]
    return bool(re.search(r"(?m)^\s*def\s+" + re.escape(signature.group(1)) + r"\s*\(", source))


def summarize(name, rows, baseline, prompts, tokenizer):
    improving, worsening = [], []
    math, programs, forks = Counter(), Counter(), []
    for key, current in rows.items():
        original, problem = baseline[key], prompts[key]
        if current["task"] == "gsm_diag":
            pre = findings(original | {"tokens": original["total_new"]}, problem["answer"], tokenizer)
            post = findings(current | {"tokens": current["total_new"]}, problem["answer"], tokenizer)
            math["cases"] += 1
            math["raw_correct"] += current["correct"]
            math["nontruncated_correct"] += bool(current["correct"] and current["finish"] != "length")
            math["ever_supported_correct"] += post["supported_correct_evidence"]
            math["explicit_correct_final_line"] += post["explicit_correct_final"]
            math["length_cap"] += current["finish"] == "length"
            old = bool(original["correct"] and original["finish"] != "length")
            new = bool(current["correct"] and current["finish"] != "length")
            if old != new:
                prefix = common_prefix(original["generated"], current["generated"])
                effect = {"id": key, "first_different_emitted_token": prefix, "anchor": pre, "candidate": post}
                (improving if new else worsening).append(effect)
                forks.append(prefix)
        else:
            entry, old_entry = code_entry(problem, current), code_entry(problem, original)
            programs["cases"] += 1
            programs["expected_definition_recognizable"] += entry is not None
            programs["expected_definition_present"] += bool(entry)
            programs["passed_assertions"] += current["correct"]
            programs["pass_gains_vs_code"] += bool(current["correct"] and not original["correct"])
            programs["pass_losses_vs_code"] += bool(original["correct"] and not current["correct"])
            programs["function_entry_gains_vs_code"] += bool(entry and not old_entry)
            programs["function_entry_losses_vs_code"] += bool(old_entry and not entry)
    return {"role": name, "math": dict(math), "programs": dict(programs),
            "median_exact_first_split_for_changed_completion": median(forks) if forks else None,
            "math_completion_gains": improving, "math_completion_losses": worsening}


def main():
    frozen, _, tok = protocol.plan()
    prompts = {c["row"]["id"]: c["row"] for c in frozen["cohort"]["holdout"]}
    sources = {role: (protocol.data_path("holdout", role), protocol.checked_run("holdout", role)["rows"])
               for role in protocol.ROLES}
    external = Path("results/ifeval_fusion/math_full_sequence_dpo/external64_24")
    other = read_json(REPORTS / "math_full_sequence_dpo_external_scores.json")
    verify(protocol.LOCK, other["prior_external_sha256"])
    for role, alias in (("dpo", "math31-code-dpo"), ("sft", "math31-code-dpo-sft")):
        path = external / f"{alias}.json"
        receipt = other["receipts"][alias]
        verify(path, receipt["sha256"])
        observation = read_json(path)
        verify(protocol.LOCK, observation["preexisting_external_lock_sha256"])
        if observation["checkpoint_sha256"] != receipt["checkpoint_sha256"]:
            raise ValueError("A recorded preference candidate changed")
        sources[role] = path, observation["rows"]
    by_role = {name: {r["id"]: r for r in records} for name, (_, records) in sources.items()}
    if any(set(rows) != set(prompts) for rows in by_role.values()):
        raise ValueError("The held-out predictions do not use identical questions")
    baseline = by_role["code"]
    output = {"protocol_sha256": sha(protocol.LOCK), "sources": {n: sha(p) for n, (p, _) in sources.items()},
              "posthoc": True, "analysis": [summarize(name, rows, baseline, prompts, tok) for name, rows in by_role.items()]}
    write_json(OUT, output)
    for item in output["analysis"]:
        print(item["role"], item["math"], item["programs"],
              "completion gains/losses", len(item["math_completion_gains"]), len(item["math_completion_losses"]))


if __name__ == "__main__":
    main()
