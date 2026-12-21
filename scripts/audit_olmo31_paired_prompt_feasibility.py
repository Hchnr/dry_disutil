"""Find a positive linear infeasibility certificate for the nine paired directions."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

from scripts import fit_olmo31_paired_format_readout as fit
from scripts.ifeval_run import sha, verify, write_json

REPORT = fit.REPORT / "span_feasibility"
LOCK = REPORT / "protocol.json"


def freeze():
    p = fit.freeze()
    q = {"pins": {str(v): sha(v) for v in (Path(__file__), fit.LOCK, fit.ROWS)},
         "scope": "After fixed construction, recapture the same development inputs. Test continuous "
                  "feasibility within the paired span using the original signed linear margins. "
                  "A positive nonnegative dual certificate diagnoses the span; BF16 rounding may "
                  "add directions outside it. No results from confirmation are used."}
    if LOCK.exists() and fit.READ(LOCK) != q:
        raise ValueError("The span diagnostic changed after registration")
    if not LOCK.exists():
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json(LOCK, q)
    return p


def inequalities(positives, negatives, target, margin):
    x = []
    for q in positives:
        x.append({"row": q["hidden"].double(), "bound": margin-q["margin"],
                  "id": q["id"], "step": q["step"], "kind": "fenced"})
    for q in negatives:
        sign = 1. if q["winner"] == target else -1.
        current = sign*q["margin"]
        x.append({"row": sign*q["hidden"].double(), "bound": min(margin, current)-current,
                  "id": q["id"], "step": q["step"], "kind": "protected"})
    return x


def infeasibility(conditions, basis):
    x = torch.stack([r["row"] for r in conditions])
    a = (x @ basis.T).cpu().numpy()
    b = np.array([r["bound"] for r in conditions], dtype=np.float64)
    constraint = np.vstack((a.T, np.ones((1, len(a)))))
    wanted = np.r_[np.zeros(a.shape[1]), 1.]
    result = linprog(-b, A_eq=constraint, b_eq=wanted, bounds=(0., None), method="highs")
    if not result.success:
        return {"certificate": False, "status": int(result.status), "message": str(result.message)}
    positive = float(b @ result.x)
    error = float(np.max(np.abs(a.T @ result.x)))
    witness = [{"id": r["id"], "step": r["step"], "kind": r["kind"], "weight": float(u),
                "bound": r["bound"]} for r, u in zip(conditions, result.x, strict=True) if u > 1e-9]
    return {"certificate": positive > .0001 and error < 1e-7, "weighted_lower_bound": positive,
            "maximum_annihilation_error": error, "nonzero": len(witness), "support": witness}


@torch.inference_mode()
def run(plan, role, device):
    path = REPORT / f"{role}.json"
    if path.exists():
        verify(LOCK, fit.READ(path)["protocol_sha256"])
        return
    spec = plan["models"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    net = fit.previous.dose.base.held.official.BASE.common.load_model(root, device)
    rows = fit.READ(fit.ROWS)
    styles = plan["positive_formats"]
    positives = [q["cases"][style] for q in rows for style in styles]
    negatives = [q["signature"] for q in rows]+[q["cases"]["plain"] for q in rows]+plan["math"]
    stop = set(plan["stops"])
    token = plan["target"]
    source = fit.previous.metrics(net, positives, token, 1, stop)
    protected = fit.previous.metrics(net, negatives, token, 4, stop)
    broad = fit.previous.guard_text(net, plan["broad_guards"])
    basis, _ = fit.basis_for(rows, source, protected, broad, styles)
    bounds = inequalities(source, protected, token, plan["margin"])
    result = {"paired": infeasibility(bounds, basis),
              "positives_only": infeasibility(bounds[:len(source)], basis),
              "rank": len(basis), "conditions": len(bounds)}
    write_json(path, {"protocol_sha256": sha(LOCK), "role": role, "result": result})
    print(role, {k: v for k,v in result["paired"].items() if k != "support"}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=fit.ANCHORS)
    ap.add_argument("--gpu", type=int, default=5)
    args = ap.parse_args()
    p = freeze()
    with (fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(p, args.role, device)
