"""Pair unchanged and written-back model outputs across three frozen panels."""

import argparse
from pathlib import Path

import numpy as np

from scripts import eval_olmo3_masked_probability_qk as cold
from scripts import eval_olmo3_prefix_posterior_think_endpoint as endpoint
from scripts import eval_olmo3_prefix_posterior_transfer as old
from scripts import fit_olmo3_prefix_posterior_readout as fit
from scripts import olmo3_prefix_posterior_transfer as exp
from scripts import report_olmo3_prefix_posterior_previous_holdout as previous
from scripts.ifeval_run import sha, verify, write_json

LOCK = exp.REPORT / "combined_analysis_protocol.json"
OUT = exp.REPORT / "combined_paired_results.json"
PANELS = ("archived", "previous_fresh", "prospective")
COMMON = ("admitted_candidate", *exp.FITTED)
PROSPECTIVE = dict(zip((*COMMON, "anchor", "think"),
                       ("mixed", "prefix_posterior", "prefix_static", "prefix_anchor", endpoint.ROLE),
                       strict=True))


def freeze():
    recent = cold.get_panel()
    past = previous.freeze()
    archived = old.freeze()
    endpoint.freeze()
    if LOCK.exists():
        z = exp.prior.read(LOCK)
        for name, digest in z["pins"].items():
            verify(Path(name), digest)
        return z
    paths = (Path(__file__), Path(cold.__file__), cold.LOCK, cold.REVIEW, old.LOCK, previous.LOCK,
             endpoint.LOCK, exp.REPORT / "anchor_model_receipt.json", fit.OUT,
             *(exp.REPORT / f"{r}_model_receipt.json" for r in exp.FITTED))
    z = {"pins": {str(f): sha(f) for f in paths},
         "sizes": {"archived": archived["source_panel"]["sizes"], "previous_fresh": past["sizes"],
                   "prospective": recent["sizes"]}, "prospective_roles": PROSPECTIVE,
         "bootstrap_seed": 557023, "bootstrap_draws": 20000,
         "scope": "Report all three panels separately. For descriptive pooling, resample within each "
                  "panel and domain in paired lockstep, pool counts within domain, then weight the "
                  "two domains equally. Archived panels were reopened only to evaluate frozen writebacks. "
                  "The new panel has two independently frozen readout candidates and an unchanged baseline. "
                  "No cold outcomes enter artifact construction or selection."}
    write_json(LOCK, z)
    return z


def prior_rows(role, domain):
    return old.read_case_digests(old.freeze(), role, domain)


def previous_rows(role, domain):
    return previous.read(previous.freeze(), role, domain)


def prospective_rows(role, domain):
    receipt = exp.prior.read(cold.REPORT / f"{PROSPECTIVE[role]}_{domain}_completion.json")
    verify(cold.LOCK, receipt["protocol_sha256"])
    if role == "think":
        verify(endpoint.LOCK, receipt["endpoint_protocol_sha256"])
    path = Path(receipt["raw_path"])
    verify(path, receipt["raw_sha256"])
    return {r["id"]: r for r in exp.prior.read(path)["rows"]}


def pooled(p, loaders):
    seed = np.random.default_rng(p["bootstrap_seed"])
    output = {}
    for left, right in (("posterior", "static"), ("posterior", "admitted_candidate"),
                        ("static", "admitted_candidate")):
        bins, draws = {}, 0
        for d in old.DOMAINS:
            pooled_delta = []
            sampled = 0
            for group in PANELS:
                a, b = (loaders[group](r, d) for r in (left, right))
                if a.keys() != b.keys():
                    raise ValueError("A panel cannot be paired across different questions")
                n = p["sizes"][group][d]
                if len(a) != n:
                    raise ValueError("Wrong paired panel inventory")
                d0 = np.array([int(a[k]["strict"]) - int(b[k]["strict"]) for k in sorted(a)])
                pooled_delta.extend(d0)
                i = seed.integers(0, n, (p["bootstrap_draws"], n))
                sampled += d0[i].sum(1)
            draws += sampled / (2 * len(pooled_delta))
            bins[d] = {"n": len(pooled_delta), "wins": sum(int(x > 0) for x in pooled_delta),
                       "losses": sum(int(x < 0) for x in pooled_delta), "pp": 100 * float(np.mean(pooled_delta))}
        output[f"{left}_vs_{right}"] = {"macro_pp": sum(v["pp"] for v in bins.values()) / 2,
                                       "ci95_pp": (100 * np.quantile(draws, (.025, .975))).tolist(),
                                       "domains": bins}
    return output


def summarize(p):
    loaders = dict(zip(PANELS, (prior_rows, previous_rows, prospective_rows), strict=True))
    material = {group: old.statistics(p, tuple(PROSPECTIVE) if group == "prospective" else (*old.HISTORICAL, *exp.FITTED),
                                     loader, p["sizes"][group])
                for group, loader in loaders.items()}
    z = {"protocol_sha256": sha(LOCK), "individual_panels": material, "stratified_descriptive_pool": pooled(p, loaders)}
    write_json(OUT, z)
    print({group: info["macro_pct"] for group, info in material.items()}, z["stratified_descriptive_pool"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "summarize"))
    args = parser.parse_args()
    plan = freeze()
    if args.action == "summarize":
        summarize(plan)
