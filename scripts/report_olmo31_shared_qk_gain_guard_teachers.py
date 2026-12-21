"""Pair guarded-factor executions against the audited original dense teacher packets."""

import argparse
from pathlib import Path

import numpy as np

from scripts import eval_olmo31_shared_qk_gain_guard as study
from scripts.ifeval_run import sha, verify


def compare(roles):
    base, code = study.code.freeze(), study.code
    plan = study.freeze(study.CODE)
    report, _, lock = study.layout(study.CODE)
    ids = [ident for packet in plan["packets"].values() for ident in packet]
    rows, evidence = {}, {str(code.LOCK): sha(code.LOCK)}
    for role in ("code31", "math31"):
        ref = base["dense_archive"][role]
        path = Path(ref["receipt"])
        if not ref["admitted"] or ref["selected_prompt_token_id_mismatches"] or ref["selected_actual_output_decode_mismatches"]:
            raise ValueError(f"Wrong archived dense role or tokenizer contract: {role}")
        verify(path, base["pins"][str(path)])
        bank = {r["id"]: r for r in code.READ(path)["rows"]}
        rows[role] = [bank[i] for i in ids]
        evidence[str(path)] = sha(path)
    candidate_paths = {}
    for role in roles:
        rows[role], candidate_paths[role] = study.loaded_code(role, plan)
    samples = np.random.default_rng(plan["bootstrap_seed"]).integers(
        len(ids), size=(plan["bootstrap_samples"], len(ids)),
    )
    table = {r: {k: np.asarray([code.verdict(x, k) for x in book], dtype=np.int8)
                 for k in plan["paired_criteria"]} for r, book in rows.items()}
    effects = {r: {ref: {k: study.contrast(table[r][k], values, samples)
                         for k, values in table[ref].items()} for ref in ("code31", "math31")} for r in roles}
    output = {"protocol_sha256": sha(lock), "teacher_receipts": evidence, "candidate_receipts": candidate_paths,
              "n": len(ids), "counts": {r: {k: int(v.sum()) for k, v in book.items()} for r, book in table.items()},
              "paired": effects}
    suffix = "all" if set(roles) == set(study.fit.ROLES) else roles[0]
    path = report / f"teacher_anchor_{suffix}.json"
    study.WRITE(path, output)
    print(path, sha(path), output["counts"], effects, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--roles", nargs="+", choices=study.fit.ROLES, default=list(study.fit.ROLES))
    args = cli.parse_args()
    compare(args.roles)
