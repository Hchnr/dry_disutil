"""Cold-load and compare equal-size coupled OV fusions on locked native panels."""

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo3_attention_null_holdout as historical
from scripts import eval_olmo3_think_reserved_panel as reserved
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_coupled_ov_fusion import REPORT, ROLES, WORK, read

EVAL_LOCK = REPORT / "evaluation_protocol.json"
PANELS = {"attention": (historical.LOCK, historical.CASES), "reserved": (reserved.LOCK, reserved.PRIVATE)}
METRICS = ("strict", "correct", "eos")
SEED = 202612206531
DRAWS = 20_000
BASE = historical.base


def archived_source(panel, role, domain):
    if panel == "attention":
        source_role = {"plain": "interp75", "anchor": "anchor"}[role]
        return historical.REPORT / f"{source_role}_{domain}_completion.json", "raw_sha256"
    source_role = "admitted_candidate" if role == "plain" else role
    return reserved.REPORT / f"{source_role}_{domain}_completion.json", "sealed_output_sha256"


def archived_raw(panel, role, domain):
    receipt, digest_key = archived_source(panel, role, domain)
    witness = read(receipt)
    raw = Path(witness["raw_path" if panel == "attention" else "sealed_path"])
    verify(raw, witness[digest_key])
    return raw


def register():
    paths = [Path(__file__), Path(BASE.__file__), Path(historical.__file__), Path(reserved.__file__),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/code_test.py"),
             Path("src/drydistill/_isolated_python.py"), Path(BASE.scoring.__file__),
             REPORT / "construction_protocol.json", REPORT / "operator_statistics.json"]
    construction = read(REPORT / "construction_protocol.json")
    plain = construction["sources"]["plain"]
    reserved_registration = reserved.REPORT / "candidate_registration.json"
    paths.append(reserved_registration)
    archived_plain = {"attention": read(historical.LOCK)["models"]["interp75"],
                      "reserved": read(reserved_registration)["model"]}
    variants = {}
    for role in ROLES:
        receipt = REPORT / f"{role}.json"
        variants[role] = read(receipt)["model"]
        paths.append(receipt)
        paths.extend(Path(variants[role]["path"]) / name for name in ("config.json", "tokenizer.json"))
    panels = {}
    for key, (original, cases) in PANELS.items():
        prior = read(original)
        verify(cases, prior.get("case_sha256", prior.get("sealed_cases_sha256")))
        if archived_plain[key]["shards"] != plain["shards"]:
            raise ValueError(f"Archived plain and actual source weight hashes differ at {key}")
        paths.extend((original, cases))
        refs = ("plain", "anchor") if key == "attention" else ("plain", "anchor", "think", "math31", "code31")
        references = {}
        for role in refs:
            references[role] = {}
            for domain in ("code", "math"):
                receipt, _ = archived_source(key, role, domain)
                raw = archived_raw(key, role, domain)
                paths.extend((receipt, raw))
                references[role][domain] = str(raw)
        panels[key] = {"origin": str(original), "cases": str(cases), "reference_outputs": references}
    protocol = {"pins": {str(f): sha(f) for f in sorted(set(paths))}, "variants": variants, "panels": panels,
                "primary": "Coupled product versus elementwise interpolation on the historical attention panel, "
                           "strict objective equal-weight in math and executable code, with paired 95% interval.",
                "controls": "Gauge-only versus plain identifies the shared-rotation effect. The historically "
                            "reserved panel checks transfer. Its plain, anchor, Think, Math and Code outputs "
                            "use the previously frozen exact physical artifacts and decode geometry.",
                "scope": "Both historical panels were sequestered when first constructed. Their earlier aggregate "
                         "scores are available in the repository. Both fusion variants are frozen before decoding; "
                         "the construction accepts no task examples or scores.", "resamples": DRAWS, "seed": SEED}
    if EVAL_LOCK.is_file():
        if read(EVAL_LOCK) != protocol:
            raise ValueError("Registered evaluation differs from its original specification")
    else:
        write_json(EVAL_LOCK, protocol)
    return protocol


def run(protocol, panel, role, device):
    spec = protocol["panels"][panel]
    key = protocol["variants"][role]
    root = Path(key["path"])
    for file, digest in key["shards"].items():
        verify(root / file, digest)
    params = read(Path(spec["origin"]))
    rows = read(Path(spec["cases"]))
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    for domain in ("code", "math"):
        if any(tokenizer.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in rows[domain]):
            raise ValueError(f"Tokenizer disagrees with frozen prompt IDs in {panel}/{domain}")
    model = BASE.common.load_model(root, device)
    if sum(t.numel() for t in model.parameters()) != params["params"]:
        raise ValueError(f"Physical size changed for {role}")
    for domain in ("code", "math"):
        out = WORK / f"{role}_{panel}_{domain}.json"
        receipt = REPORT / f"{role}_{panel}_{domain}_completion.json"
        if receipt.is_file():
            pin = read(receipt)
            verify(EVAL_LOCK, pin["protocol_sha256"])
            verify(out, pin["raw_sha256"])
            continue
        print("native greedy start", role, panel, domain, len(rows[domain]), flush=True)
        result = BASE.generate(model, tokenizer, params | {"rows": rows}, role, domain, "shared")
        if len(result) != len(rows[domain]) or {v["id"] for v in result} != {q["id"] for q in rows[domain]}:
            raise ValueError(f"Incomplete generation for {role}/{panel}/{domain}")
        reserved.write_private(out, {"protocol_sha256": sha(EVAL_LOCK), "rows": result})
        write_json(receipt, {"protocol_sha256": sha(EVAL_LOCK), "raw_path": str(out), "raw_sha256": sha(out),
                             "role": role, "panel": panel, "domain": domain, "n": len(result)})
        print("native greedy complete", role, panel, domain, sum(q["strict"] for q in result), flush=True)


def stat(protocol, panel):
    spec = protocol["panels"][panel]
    locked = read(Path(spec["cases"]))
    stats, results, paths, points, draws = {}, {}, {}, {}, {}
    rng = np.random.default_rng(protocol["seed"])
    for domain in ("math", "code"):
        paths[domain] = {r: {"raw_path": f[domain], "raw_sha256": sha(Path(f[domain]))}
                         for r, f in spec["reference_outputs"].items()}
        for role in ROLES:
            record = read(REPORT / f"{role}_{panel}_{domain}_completion.json")
            verify(EVAL_LOCK, record["protocol_sha256"])
            paths[domain][role] = record
        outcomes = {}
        case_ids = [q["id"] for q in locked[domain]]
        n = len(case_ids)
        index = rng.integers(0, n, (protocol["resamples"], n))
        stats[domain] = {"n": n, "scores": {}, "paired_95pct_pp": {}}
        for role, item in paths[domain].items():
            raw = Path(item["raw_path"])
            verify(raw, item["raw_sha256"])
            decoded = read(raw)["rows"]
            rows = {v["id"]: v for v in decoded}
            if len(decoded) != n or set(rows) != set(case_ids):
                raise ValueError(f"Output IDs differ from panel: {raw}")
            stats[domain]["scores"][role] = {field: sum(rows[k][field] if field != "eos" else rows[k]["finish"] == "eos"
                                                        for k in case_ids) for field in METRICS}
            outcomes[role] = np.array([rows[k]["strict"] for k in case_ids], dtype=int)
            points[role] = points.get(role, 0) + outcomes[role].mean() / 2
            draws[role] = draws.get(role, 0) + outcomes[role][index].mean(axis=1) / 2
        for role in ROLES:
            for reference in ("plain", "gauge") if role != "gauge" else ("plain",):
                delta = outcomes[role] - outcomes[reference]
                stats[domain]["paired_95pct_pp"][f"{role}_vs_{reference}"] = {
                    "point": 100 * delta.mean(), "interval": (100 * np.quantile(delta[index].mean(axis=1), [.025, .975])).tolist(),
                    "wins": int((delta == 1).sum()), "losses": int((delta == -1).sum())}
    refs = list(spec["reference_outputs"])
    for role in ROLES:
        controls = ("plain", "gauge") if role != "gauge" else ("plain",)
        comparisons = {ref: (points[ref], draws[ref]) for ref in controls}
        complete = [r for r in refs if r != "plain"]
        comparisons["strongest_complete_reference"] = (max(points[r] for r in complete),
                                                       np.maximum.reduce([draws[r] for r in complete]))
        results[role] = {reference: {"point": 100 * (points[role] - p),
                                     "interval": (100 * np.quantile(draws[role] - b, [.025, .975])).tolist()}
                         for reference, (p, b) in comparisons.items()}
    write_json(REPORT / f"{panel}_results.json", {"protocol_sha256": sha(EVAL_LOCK), "raw_receipts": paths,
                                                  "domains": stats, "macro_95pct_pp": results})
    print(panel, stats, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "stats", *ROLES))
    parser.add_argument("--panel", choices=tuple(PANELS), default="attention")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    protocol = register()
    if args.action == "stats":
        stat(protocol, args.panel)
    elif args.action in ROLES:
        run(protocol, args.panel, args.action, args.device)
