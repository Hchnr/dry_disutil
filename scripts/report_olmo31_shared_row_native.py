"""Compare the two fixed readout artifacts on the sealed native arithmetic panel."""


import numpy as np

from scripts import eval_olmo31_native_math_holdout as held
from scripts import verify_olmo31_shared_row_native as native
from scripts.ifeval_run import sha, verify, write_json

ROLES = ("role_readout_fit", "role_readout_control")
RESULT = native.REPORT / "holdout_comparison.json"


def collect(plan):
    groups = held.read(held.ROWS)
    cases = [q["id"] for q in groups[held.GROUPS[0]]]
    if len(cases) != 36 or any(cases != [q["id"] for q in groups[k]] for k in held.GROUPS):
        raise ValueError("The paired independent controls do not cover the same task IDs")
    book, pins = {}, {}
    for role in (held.BASE, *ROLES):
        record, digest = held.model_for(plan, role)
        if role in ROLES:
            physical = held.read(native.REPORT / f"physical_{role.removeprefix('role_readout_')}.json")
            verify(native.LOCK, physical["protocol_sha256"])
            if record["shards"] != physical["shards"] or record["path"] != physical["path"]:
                raise ValueError("Independent result used a different physical artifact")
        table = {}
        for group in held.GROUPS:
            group_rows = {}
            for offset in range(0, len(cases), plan["batch"]):
                required = cases[offset:offset + plan["batch"]]
                packet = held.read_result(role, group, offset, digest, required)
                group_rows.update((q["id"], q) for q in packet)
                receipt, _ = held.packet_paths(role, group, offset)
                pins[str(receipt)] = sha(receipt)
            table[group] = group_rows
        book[role] = table
    return cases, book, pins


def compare(plan):
    ids, book, pins = collect(plan)
    draws = np.random.default_rng(plan["seed"]).integers(len(ids), size=(plan["draws"], len(ids)))
    values = {r: np.asarray([[book[r][k][i]["strict"] for i in ids] for k in held.GROUPS], dtype=int)
              for r in book}
    whole = {}
    for role, data in book.items():
        whole[role] = {group: {"strict": int(values[role][j].sum()),
                               "answer": sum(q["correct"] for q in data[group].values()),
                               "eos": sum(q["finish"] == "eos" for q in data[group].values())}
                       for j, group in enumerate(held.GROUPS)}
    paired = {}
    for left, right in ((ROLES[0], held.BASE), (ROLES[1], held.BASE), ROLES):
        change = values[left] - values[right]
        outcome = 100 * change.mean(0)
        low, high = np.quantile(outcome[draws].mean(1), [.025, .975]).tolist()
        paired[f"{left}_vs_{right}"] = {
            "delta_pp": float(outcome.mean()), "ci95_pp": [low, high],
            "noninferior_at_minus_5": low >= plan["noninferiority_lower_pp"],
            "strict_positive_lower_bound": low > 0,
            "wordings": {group: {
                "gains": [key for i, key in enumerate(ids) if change[j, i] > 0],
                "losses": [key for i, key in enumerate(ids) if change[j, i] < 0],
                "exact_trajectory": sum((book[left][group][i]["tokens"], book[left][group][i]["finish"])
                                         == (book[right][group][i]["tokens"],
                                             book[right][group][i]["finish"]) for i in ids),
            } for j, group in enumerate(held.GROUPS)},
        }
    write_json(RESULT, {"independent_protocol_sha256": sha(held.LOCK),
                        "native_protocol_sha256": sha(native.LOCK), "n_tasks": len(ids),
                        "counts": whole, "paired": paired, "packets": pins})
    print(whole, paired, flush=True)


if __name__ == "__main__":
    compare(held.freeze())
