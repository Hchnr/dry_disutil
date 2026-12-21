"""Pair cold Q/K, V/O, and composed generation on the common fresh panel."""

import argparse
from pathlib import Path

import numpy as np

from scripts import eval_olmo3_guarded_coupled_ov_fresh as fresh
from scripts import olmo3_compose_orthogonal_qk_and_guarded_ov as joint
from scripts import olmo3_head_orthogonal_qk_fusion as head
from scripts import olmo3_rope_rms_preserving_fusion as plane
from scripts.ifeval_run import sha, verify, write_json

LOCK = plane.REPORT / "fresh_analysis_protocol.json"
ALIASES = {"joint": "head_plus_guarded_ov", "qk": "head_aligned", "qk_reverse": "head_reversed",
           "qk_plane": "plane_aligned", "vo": "guarded", "plain": "plain"}
DOMAINS = ("math", "code")
CONTRASTS = {"qk_vs_plain": {"qk": 1, "plain": -1}, "qk_vs_reverse": {"qk": 1, "qk_reverse": -1},
             "plane_vs_plain": {"qk_plane": 1, "plain": -1}, "plane_vs_head": {"qk_plane": 1, "qk": -1},
             "vo_vs_plain": {"vo": 1, "plain": -1},
             "joint_vs_plain": {"joint": 1, "plain": -1}, "joint_vs_qk": {"joint": 1, "qk": -1},
             "joint_vs_vo": {"joint": 1, "vo": -1},
             "joint_interaction": {"joint": 1, "qk": -1, "vo": -1, "plain": 1}}


def freeze():
    panel = fresh.panel()
    if LOCK.exists():
        p = fresh.read(LOCK)
        for name, digest in p["pins"].items():
            verify(Path(name), digest)
        return p
    paths = (Path(__file__), Path(fresh.__file__), fresh.LOCK, fresh.REVIEW, head.LOCK,
             head.REPORT / "head_aligned_model_receipt.json", head.REPORT / "head_reversed_model_receipt.json",
             plane.REPORT / "aligned_model_receipt.json", joint.LOCK, fresh.REPORT / "guarded.json")
    p = {"pins": {str(f): sha(f) for f in paths}, "aliases": ALIASES,
         "bootstrap_seed": panel["seed"], "bootstrap_draws": panel["draws"], "domain_sizes": panel["sizes"],
         "primary": ["qk_vs_plain", "joint_vs_plain"], "contrasts": CONTRASTS,
         "scope": "Same frozen prompts and native greedy strict scorer. Paired resampling within domains, "
                  "weighted equally. The joint artifact's components had been fixed independently; the "
                  "shared V/O code margin was reported during setup, before this analysis was registered. "
                  "No Q/K or joint fresh outcomes were read before this registration. The smaller plane "
                  "arm is a sensitivity test prompted by the exposed same-input attention diagnostic."}
    write_json(LOCK, p)
    return p


def sealed(p, role, domain):
    label = p["aliases"][role]
    receipt_path = fresh.REPORT / f"{label}_{domain}_completion.json"
    receipt = fresh.read(receipt_path)
    verify(fresh.LOCK, receipt["panel_protocol_sha256"])
    verify(Path(receipt["raw_path"]), receipt["raw_sha256"])
    out = fresh.read(Path(receipt["raw_path"]))
    if out["role"] != label or out["domain"] != domain:
        raise ValueError("Wrong paired witness scope")
    return {row["id"]: row for row in out["rows"]}, sha(receipt_path)


def interval(values):
    return [float(x) for x in np.quantile(values * 100, (.025, .975))]


def summarize(p):
    rng = np.random.default_rng(p["bootstrap_seed"])
    scores, points, simulated, all_receipts, domain_contrasts = {}, {}, {}, {}, {}
    for domain in DOMAINS:
        by_role, refs = {}, {}
        for role in p["aliases"]:
            by_role[role], refs[role] = sealed(p, role, domain)
        all_receipts[domain] = refs
        ids = list(by_role["plain"])
        if len(ids) != p["domain_sizes"][domain] or any(set(x) != set(ids) for x in by_role.values()):
            raise ValueError("Frozen fresh prompts are not identical across comparison roles")
        n = len(ids)
        idx = rng.integers(n, size=(p["bootstrap_draws"], n))
        scores[domain], points[domain], simulated[domain], domain_contrasts[domain] = {}, {}, {}, {}
        for role, rows in by_role.items():
            strict = np.array([rows[i]["strict"] for i in ids], dtype=float)
            points[domain][role] = strict
            simulated[domain][role] = strict[idx].mean(1)
            scores[domain][role] = {"n": n, "strict": int(strict.sum()), "raw": sum(rows[i]["correct"] for i in ids),
                                    "eos": sum(rows[i]["finish"] == "eos" for i in ids),
                                    "same_trajectory_as_plain": sum(
                                        rows[i]["tokens"] == by_role["plain"][i]["tokens"]
                                        and rows[i]["finish"] == by_role["plain"][i]["finish"] for i in ids)}
        for kind, coef in p["contrasts"].items():
            d = sum(v * points[domain][r] for r, v in coef.items())
            domain_contrasts[domain][kind] = {"pp": float(d.mean() * 100),
                                             "ci95_pp": interval(d[idx].mean(1)),
                                             "net_positive": int((d > 0).sum()),
                                             "net_negative": int((d < 0).sum())}

    contrasts = {}
    for kind, coef in p["contrasts"].items():
        resampled = sum(v * simulated[d][r] for d in DOMAINS for r, v in coef.items()) / 2
        contrasts[kind] = {"macro_pp": float(sum(domain_contrasts[d][kind]["pp"] for d in DOMAINS) / 2),
                           "ci95_pp": interval(resampled)}
    results = {"protocol_sha256": sha(LOCK), "completion_receipts": all_receipts, "scores": scores,
               "domain_contrasts": domain_contrasts, "macro_contrasts": contrasts}
    write_json(plane.REPORT / "fresh_paired_results.json", results)
    print({"scores": scores, "macro_contrasts": contrasts}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "summarize"))
    args = parser.parse_args()
    protocol = freeze()
    if args.action == "summarize":
        summarize(protocol)
