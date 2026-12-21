"""Pre-admit one weight-only checkpoint without reading the reserved data."""

from pathlib import Path

from scripts import olmo3_align_think_blend_vocab as aligned
from scripts import olmo3_think_row_transport as experiment
from scripts import eval_olmo3_think_panel_students as baseline

io, trial = experiment.io, experiment.trial


def select():
    options = {}
    sources = [Path(__file__), experiment.LOCK, aligned.LOCK]
    for role in experiment.ROLES:
        score = aligned.REPORT / f"{role}_scores.json"
        receipt = aligned.REPORT / f"{role}.json"
        result = trial.read(score)
        candidate = trial.read(receipt)
        io.verify(aligned.LOCK, result["protocol_sha256"])
        io.verify(aligned.LOCK, candidate["protocol_sha256"])
        if candidate["parameters"] != 7_298_011_136:
            raise ValueError("A role changed the physical parameter budget")
        scores = result["scores"]
        if any(s["n"] != 16 for s in scores.values()):
            raise ValueError("Incomplete exposed panel")
        for domain, s in scores.items():
            raw = aligned.WORK / f"{role}_{domain}.json"
            io.verify(raw, s["raw_sha256"])
            sources.append(raw)
        options[role] = {"math": scores["math"]["strict"], "closed_code": scores["code"]["strict"],
                         "receipt": str(receipt), "model": candidate["model"]}
        sources.extend((score, receipt))
    anchor_file = baseline.REPORT / "anchor.json"
    old_anchor = trial.read(anchor_file)["domains"]
    endpoints = {"anchor": (old_anchor["math"]["strict"], old_anchor["code"]["strict"])}
    sources.append(anchor_file)
    for teacher in ("math31", "code31", "think"):
        paths = [experiment.panel.WORK / f"{teacher}_shared_math.json",
                 experiment.panel.WORK / f"{teacher}_closed_code.json"]
        sources.extend(paths)
        endpoints[teacher] = tuple(sum(r["strict"] for r in trial.read(p)["rows"]) for p in paths)
    top = max(sum(value) for value in endpoints.values())
    max_math = max(r[0] for r in endpoints.values())
    max_code = max(r[1] for r in endpoints.values())
    eligible = [role for role in experiment.ROLES if options[role]["math"] + options[role]["closed_code"] > top]
    choice = max(eligible, key=lambda role: (sum(options[role][k] for k in ("math", "closed_code")),
                 min(options[role]["math"] * max_code, options[role]["closed_code"] * max_math),
                 -experiment.ROLES.index(role)), default=None)
    out = {"pins": {str(f): io.sha(f) for f in sources}, "exposed_complete_endpoints": endpoints,
           "exposed_options": options, "selected": choice,
           "criterion": "Among precisely the five frozen zero-data maps, select one using only the exposed 16+16 "
           "strict-EOS results. Require its combined score to exceed the best fixed anchor/complete teacher "
           "endpoint; maximize the equal-domain score and then the lower of the two expert-retention fractions. "
           "Break exact ties by original registered role order. The reserved panel must be unseen, use one "
           "immutable receipt, and compare against the maximum counterpart at each paired bootstrap draw with "
           "domain contributions weighted equally. A separate generic-skill check is needed for a broad claim."}
    path = experiment.REPORT / "reserved_admission.json"
    if path.exists() and trial.read(path) != out:
        raise ValueError("An independent pre-admission has already been registered")
    io.write_json(path, out)
    print(choice, {k: (v["math"], v["closed_code"]) for k, v in options.items()}, endpoints, flush=True)


if __name__ == "__main__":
    select()
