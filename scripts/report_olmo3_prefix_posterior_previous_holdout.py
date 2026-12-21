"""Pair the transferred readouts on the earlier fresh panel with all exact endpoints."""

import argparse
from pathlib import Path

from scripts import eval_olmo3_guarded_coupled_ov_fresh as panel
from scripts import eval_olmo3_orthogonal_qk_fresh_teachers as teachers
from scripts import eval_olmo3_prefix_posterior_transfer as evalr
from scripts import fit_olmo3_prefix_posterior_readout as fit
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts.ifeval_run import sha, verify, write_json

LOCK = exp.REPORT / "previous_fresh_analysis_protocol.json"
OUT = exp.REPORT / "previous_fresh_paired_results.json"
ALIASES = {"admitted_candidate": "plain", "anchor": "explicit_anchor",
           "posterior": "prefix_posterior", "static": "prefix_static"}


def freeze():
    dataset = panel.panel()
    if LOCK.exists():
        p = exp.prior.read(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    sources = [Path(__file__), evalr.LOCK, fit.OUT, panel.LOCK, panel.REVIEW, teachers.LOCK, Path(evalr.__file__)]
    p = {"pins": {str(path): sha(path) for path in sources}, "aliases": ALIASES,
         "bootstrap_draws": dataset["draws"], "bootstrap_seed": dataset["seed"], "sizes": dataset["sizes"],
         "scope": "Earlier independent fresh panel, archived without using it in fitting. Compare the "
                  "two fixed BF16 readout artifacts with the exact same physical interpolation and "
                  "the three complete original teachers plus the actual math endpoint."}
    write_json(LOCK, p)
    return p


def read(plan, role, domain):
    if role in teachers.ROLES:
        receipt = exp.prior.read(teachers.plane.REPORT / f"fresh_teacher_{role}_{domain}_completion.json")
        verify(teachers.LOCK, receipt["protocol_sha256"])
        raw = Path(receipt["sealed_path"])
        verify(raw, receipt["sealed_output_sha256"])
    else:
        label = plan["aliases"][role]
        receipt = exp.prior.read(panel.REPORT / f"{label}_{domain}_completion.json")
        verify(panel.LOCK, receipt["panel_protocol_sha256"])
        raw = Path(receipt["raw_path"])
        verify(raw, receipt["raw_sha256"])
    return {r["id"]: r for r in exp.prior.read(raw)["rows"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "summarize"))
    args = parser.parse_args()
    plan = freeze()
    if args.action == "summarize":
        roles = (*evalr.HISTORICAL, *exp.FITTED)
        result = evalr.statistics(plan, roles, lambda role, domain: read(plan, role, domain), plan["sizes"])
        write_json(OUT, {"protocol_sha256": sha(LOCK)} | result)
        print(result, flush=True)
