"""Verify the descriptor-to-execution change on new ordinary ASCII string assertions."""

from pathlib import Path

from drydistill.code_test import check
from scripts import olmo31_semantic_family_forks as family


PATTERNS = ("sand", "water", "fish", "sun")
CASES = (
    "", "BEACHEs", "sand", "sunfish", "fIsHsUnSaNdWaTeR", "fishfishes", "sand sand",
    "fish-sand.water,sun!", "WATerwaterwate", "sunsunsunsunsun", "SUNDAYS and sandbanks",
    "notafishbutafisher", "sand\nwater\tfiSH", " sun fi sh sun ", "\n\t", "xwaterx",
    "aaSANDaaWATERaaFISHaaSUNaa", "acewaterfallbeforefishing", "sun  sunfish sun ",
    "waterSANDWATERsandSUNfish", "111FishSAND%%Sun%%water", "sandwaterfishsun" * 24,
    "sun salt fish water sand ", "Sandwater fishsun Sandwater fishsun",
)


def scan_ascii(text):
    chars = text.lower()
    index = hits = 0
    while index < len(chars):
        match = next((part for part in PATTERNS if chars.startswith(part, index)), None)
        if match is None:
            index += 1
            continue
        hits += 1
        index += len(match)
    return hits


def main():
    assert all(t.isascii() for t in CASES)
    overlap = [
        (left, right, n) for left in PATTERNS for right in PATTERNS
        for n in range(1, min(len(left), len(right))) if left[-n:] == right[:n]
    ]
    containment = [(a, b) for a in PATTERNS for b in PATTERNS if a != b and a in b]
    io, trial = family.io, family.trial
    plan = family.freeze()
    summary = family.REPORT / "code_results.json"
    evidence = trial.read(summary)
    io.verify(family.LOCK, evidence["protocol_sha256"])
    data = family.WORK / "code_source.json"
    interventions = family.WORK / "code_causal.json"
    io.verify(data, evidence["source_sha256"])
    io.verify(interventions, evidence["raw_sha256"])
    key = "apps-train-03213"
    q = next(row for row in plan["source_rows"]["code"] if row["id"] == key)
    initiator = trial.read(data)["receiver"][key]
    paired = trial.read(interventions)["arms"]["0"]
    roles = {"reference": q["reference"], "native": q["prompt"] + initiator["text"],
             **{r: q["prompt"] + m[key]["text"] for r, m in paired.items()}}
    cases = [{"argument": value, "expected": scan_ascii(value), "verdict": {
        role: check(program, [f"assert sum_of_a_beach({value!r}) == {scan_ascii(value)}"])
        for role, program in roles.items()}} for value in CASES]
    if any(r["verdict"]["reference"] != "pass" for r in cases):
        raise ValueError("Posthoc independent scanner does not agree with the author reference on all ASCII controls")
    files = (Path(__file__), family.LOCK, summary, data, interventions, Path("src/drydistill/code_test.py"))
    io.write_json(family.REPORT / "ascii_semantic_audit.json", {
        "pins": {str(p): io.sha(p) for p in files}, "id": key,
        "scope": "Posthoc same-task strengthening only. No model generation or fitted update. Independent ASCII scanner scores fixed assertion inputs, not a new programming benchmark.",
        "distinct_pattern_containment": containment, "proper_suffix_prefix_overlap": overlap,
        "counts": {r: sum(q["verdict"][r] == "pass" for q in cases) for r in roles}, "cases": cases,
    })


if __name__ == "__main__":
    main()
