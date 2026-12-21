"""Lower-bound the output-row dose using only witnessed pairwise margins."""

from pathlib import Path

import numpy as np
from safetensors import safe_open
from scipy.optimize import minimize

from scripts import compile_olmo31_sorting_signature_paths as paths
from scripts.ifeval_run import sha, verify, write_json


study, suite = paths.study, paths.suite
REPORT = suite.REPORT / "output_dose_lower_bound.json"


def lower_bound(x, first, second, threshold, labels):
    ids, encoded = np.unique(np.concatenate((first, second)), return_inverse=True)
    winner, loser = np.split(encoded, 2)
    length = np.sqrt(2) * np.linalg.norm(x, axis=1)
    x = x / length[:, None]
    constraint = threshold / length
    active = np.flatnonzero(constraint > 0).tolist()
    seen = set(active)
    trace = []
    for _ in range(18):
        selected = np.asarray(active)
        win, lose = winner[selected], loser[selected]
        signs = ((win[:, None] == win).astype(int) + (lose[:, None] == lose)
                 - (win[:, None] == lose) - (lose[:, None] == win))
        gram = (x[selected] @ x[selected].T) * signs
        right = constraint[selected]
        result = minimize(lambda a: (float(.5 * a @ gram @ a - right @ a), gram @ a - right),
                          np.zeros(len(active)), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(active),
                          options={"maxiter": 2000, "gtol": 1e-11, "ftol": 1e-14})
        lam = np.maximum(result.x, 0)
        a = np.zeros((len(ids), x.shape[1]))
        np.add.at(a, win, x[selected] * lam[:, None])
        np.add.at(a, lose, -x[selected] * lam[:, None])
        bound = float(right @ lam / np.linalg.norm(a))
        measured = np.einsum("ij,ij->i", x, a[winner], optimize=True)
        measured -= np.einsum("ij,ij->i", x, a[loser], optimize=True)
        discrepancy = constraint - measured
        new = [int(j) for j in np.argsort(-discrepancy) if discrepancy[j] > 1e-9 and int(j) not in seen][:24]
        trace.append({"active": len(active), "bound_frobenius": bound,
                      "max_scaled_violation": float(discrepancy.max()), "new": len(new)})
        if not new:
            break
        active.extend(new)
        seen.update(new)
    certificate = [{"position": int(i), "label": str(labels[i]), "winner": int(first[i]), "loser": int(second[i]),
                    "rhs": float(threshold[i]), "nonnegative_multiplier": float(w / length[i])}
                   for i, w in zip(selected, lam, strict=True) if w > 1e-14]
    return trace, certificate


def main():
    if REPORT.exists():
        return study.leases.pinned(REPORT)
    plan = study.freeze()
    lock = study.leases.pinned(paths.LOCK)
    (x, marks, target, changed), files = paths.observed_rows(lock)
    sort = suite.freeze()["token"]
    rival = np.where(target == sort, marks[:, 1], sort).astype(np.int64)
    sort_gap = marks[:, 3] - marks[:, 2]
    threshold = np.where(target == sort, sort_gap, -sort_gap)
    labels = np.where(changed, "signature_change", "retained_native")
    spec = plan["models"]["fixed_masked"]
    model = Path(spec["path"]) / "model.safetensors"
    verify(model, spec["weights_sha256"])
    with safe_open(model, framework="pt", device="cpu") as head:
        scale = float(head.get_slice(paths.ROW)[sort:sort + 1].double().norm())
    result = {}
    for name, selected in (("selected_actions_only", changed), ("with_cached_guards", np.ones(len(x), dtype=bool))):
        trace, certificate = lower_bound(x[selected], target[selected], rival[selected], threshold[selected],
                                         labels[selected])
        relative = max(term["bound_frobenius"] for term in trace) / scale
        for r in certificate:
            r["position"] = int(np.flatnonzero(selected)[r["position"]])
        result[name] = {"compared_positions": int(selected.sum()), "relative_l2_lower_bound": relative,
                        "trace": trace, "last_certificate": certificate}
        print(name, relative, len(certificate), flush=True)
    references = (Path(__file__), paths.LOCK, suite.LOCK, study.LOCK, *files)
    proof = {"pins": {str(p): sha(p) for p in references}, "original_sort_row_norm": scale,
             "source_cap": lock["max_relative_l2"], "result": result,
             "scope": "Any fixed-history linear output map over the original BF16 hidden vectors. "
                      "Original logits are native cached BF16 scores; extra changes are real-valued. "
                      "Pairwise ordering only allows ties, no positive margin, all participating rows "
                      "can move. No original prefix action or extra vocabulary ranking is enforced. "
                      "Pre-BF16 perturbation certificate; actual BF16 rounding and changed hidden states "
                      "are outside the model. For any nonnegative multipliers lambda, "
                      "norm(delta) >= sum(lambda * rhs) / norm(A^T lambda)."}
    write_json(REPORT, proof)
    return proof


if __name__ == "__main__":
    main()
