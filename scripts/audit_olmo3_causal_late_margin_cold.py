"""Check whether cold answer changes are content, closure, or both."""

from pathlib import Path

import numpy as np

from scripts import eval_olmo3_causal_late_margin as cold
from scripts.ifeval_run import sha, verify, write_json


def audit():
    p = cold.get_panel()
    rng = np.random.default_rng(p["seed"])
    result, receipts = {}, {}
    for domain, cases in cold.probe.fit_read(cold.CASES).items():
        ids = [q["id"] for q in cases]
        n = len(ids)
        sample = rng.integers(0, n, (p["draws"], n))
        arms = {}
        for role in cold.ROLES:
            file = cold.REPORT / f"{role}_{domain}_completion.json"
            receipt = cold.probe.fit_read(file)
            verify(cold.LOCK, receipt["protocol_sha256"])
            verify(receipt["raw_path"], receipt["raw_sha256"])
            receipts[str(file)] = sha(file)
            arms[role] = {q["id"]: q for q in cold.probe.fit_read(receipt["raw_path"])["rows"]}
        fitted = arms["fitted"]
        diagnostics = {}
        for role in ("mixed", "reverse"):
            control = arms[role]
            delta = np.array([int(fitted[key]["correct"]) - int(control[key]["correct"]) for key in ids])
            changes = []
            for key in ids:
                a, b = fitted[key], control[key]
                if a["strict"] != b["strict"]:
                    changes.append({"id": key, "fitted": {k: a[k] for k in ("correct", "finish", "strict")},
                                    "control": {k: b[k] for k in ("correct", "finish", "strict")}})
            diagnostics[role] = {
                "raw_gains": int((delta > 0).sum()), "raw_losses": int((delta < 0).sum()),
                "raw_gain_pp": 100 * delta.mean(),
                "raw_95pct_pp": (100 * np.quantile(delta[sample].mean(axis=1), [.025, .975])).tolist(),
                "identical_token_paths": sum(fitted[k]["tokens"] == control[k]["tokens"] for k in ids),
                "strict_switches": changes,
            }
        result[domain] = diagnostics
    output = {"protocol_sha256": sha(cold.LOCK), "pins": {str(Path(__file__)): sha(Path(__file__))} | receipts,
              "scope": "Exploratory paired intervals for the pre-existing raw-correct diagnostic. The original "
                       "strict-with-EOS outcome remains primary. No generated result changes a model or cap.",
              "domains": result}
    write_json(cold.REPORT / "closure_audit.json", output)


if __name__ == "__main__":
    audit()
