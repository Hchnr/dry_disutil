"""Paired diagnostics by prompt style and for the dose-preserving code guard."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from scripts import eval_olmo31_ffn_tie_replication as bench
from scripts import olmo31_ffn_tie_code_guard as guard
from scripts.ifeval_run import sha, verify, write_json


def checked_rows(folder, protocol, role, group, model):
    receipt = folder / f"{role}_{group}.json"
    proof = bench.READ(receipt)
    verify(protocol, proof["protocol_sha256"])
    verify(Path(proof["raw"]), proof["raw_sha256"])
    if proof["model"] != model:
        raise ValueError("The generated outcome does not name the frozen physical checkpoint")
    saved = bench.READ(proof["raw"])["rows"]
    rows = {r["id"]: r for r in saved}
    if len(rows) != len(saved):
        raise ValueError("Duplicate underlying questions")
    return rows, sha(receipt)


def contrast(diffs, draws):
    diffs = np.asarray(diffs)
    intervals = 100 * np.quantile(diffs[draws].mean(1), [.025, .975])
    return {"point_pp": float(100 * diffs.mean()), "ci95_pp": intervals.tolist(),
            "wins": int((diffs > 0).sum()), "losses": int((diffs < 0).sum())}


def main():
    plan = bench.freeze()
    supplied = bench.READ(bench.CASES)
    roles = list(bench.ROLES)
    if all((guard.REPORT / f"{guard.ROLE}_{d}.json").exists() for d in supplied):
        roles.append(guard.ROLE)
    specs = plan["sources"].copy()
    if guard.ROLE in roles:
        protected = bench.READ(guard.BUILD)
        verify(guard.LOCK, protected["protocol_sha256"])
        specs[guard.ROLE] = protected["model"]
    token_maps = {role: {i: token for token, i in Tokenizer.from_file(
        str(Path(spec["path"]) / "tokenizer.json")).get_vocab().items()} for role, spec in specs.items()}
    token_reference = token_maps["half"]
    aliases = {role: {i for i in token_reference.keys() | by_id.keys() if token_reference.get(i) != by_id.get(i)}
               for role, by_id in token_maps.items()}
    all_rows, proofs = {}, {}
    token_receipt = {r: {"emitted": 0, "tokenizer_aliases": len(aliases[r]), "nonmatching_emitted_ids": 0}
                     for r in roles}
    for group, cases in supplied.items():
        order = [c["id"] for c in cases]
        all_rows[group] = {}
        for role in roles:
            folder, protocol = (guard.REPORT, guard.LOCK) if role == guard.ROLE else (bench.REPORT, bench.LOCK)
            rows, digest = checked_rows(folder, protocol, role, group, specs[role])
            if rows.keys() != set(order):
                raise ValueError("Mismatched benchmark IDs")
            proofs[str(folder / f"{role}_{group}.json")] = digest
            all_rows[group][role] = [rows[key] for key in order]
            observed = [i for row in rows.values() for i in row["tokens"]]
            token_receipt[role]["emitted"] += len(observed)
            token_receipt[role]["nonmatching_emitted_ids"] += sum(i in aliases[role] for i in observed)
    rng = np.random.default_rng(plan["seed"])
    primary, styles, formats = {}, {}, {}
    pooled, bootstrapped = {r: 0. for r in roles}, {r: 0. for r in roles}
    for domain, groups in (("math", ("math_canonical", "math_reordered")), ("code", ("code_completion", "code_closed"))):
        n = len(supplied[groups[0]])
        draws = rng.integers(0, n, (plan["draws"], n))
        style_results = {}
        matrices = []
        fmt = formats[domain] = {}
        for group in groups:
            metric = "strict" if domain == "math" else "correct"
            scores = {r: np.array([row[metric] for row in all_rows[group][r]], dtype=int) for r in roles}
            matrices.append(scores)
            base = scores["half"]
            style_results[group] = {r: contrast(v - base, draws) for r, v in scores.items()}
            fmt[group] = {r: {metric: int(v.sum()), "terms": len(v),
                              "native_eos": sum(row["finish"] == "eos" for row in all_rows[group][r]),
                              "length": sum(row["finish"] == "length" for row in all_rows[group][r])}
                          for r, v in scores.items()}
            if domain == "math":
                for r in roles:
                    fmt[group][r]["raw_numeric"] = sum(row["raw_correct"] for row in all_rows[group][r])
        first, second = matrices
        mean = {r: (first[r] + second[r]) * .5 for r in roles}
        styles[domain] = {
            "vs_half_by_format": style_results,
            "format_interaction_vs_half": {
                r: contrast((first[r] - second[r]) - (first["half"] - second["half"]), draws) for r in roles
            },
            "first_only": {r: int(((first[r] == 1) & (second[r] == 0)).sum()) for r in roles},
            "second_only": {r: int(((first[r] == 0) & (second[r] == 1)).sum()) for r in roles},
            "both": {r: int((first[r] & second[r]).sum()) for r in roles},
        }
        primary[domain] = {r: float(100 * value.mean()) for r, value in mean.items()}
        for r, value in mean.items():
            pooled[r] += 50 * value.mean()
            bootstrapped[r] += 50 * value[draws].mean(1)
    pooled["best_teacher"] = max(pooled[r] for r in ("code", "math31"))
    bootstrapped["best_teacher"] = np.maximum(bootstrapped["code"], bootstrapped["math31"])
    paired = {}
    for r in ("coordinated", guard.ROLE):
        if r not in pooled:
            continue
        paired[r] = {ref: {"point_pp": float(pooled[r] - pooled[ref]),
                           "ci95_pp": np.quantile(bootstrapped[r] - bootstrapped[ref], [.025, .975]).tolist()}
                     for ref in ("half", "matched_shuffle", "best_teacher", "coordinated") if r != ref}
    result = {"protocol_sha256": sha(bench.LOCK), "receipt_pins": proofs, "formats": formats,
              "points_percent": primary | {"macro": pooled}, "prompt_paired": styles, "macro_paired": paired,
              "generated_tokenizer_audit": token_receipt}
    if guard.ROLE in roles:
        result["guard_protocol_sha256"] = sha(guard.LOCK)
    write_json(bench.REPORT / "prompt_diagnostics.json", result)


if __name__ == "__main__":
    main()
