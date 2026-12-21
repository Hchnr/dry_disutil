"""Confirm the frozen all15 request under the existing quiet-H100 contract."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import bench_olmo_b2_odd_k_shared_request as shared

from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = shared.ROOT.parent / "low_interference_confirmation"
LOCK = ROOT / "protocol.json"
METRICS = ("first_batch_wall_ms", "full_wall_ms")
OLD = shared.long.old


class LoadBlocked(RuntimeError):
    """The fixed readiness gate is not met."""


def freeze(binary):
    baseline = shared.freeze(binary)
    if LOCK.exists():
        plan = json.loads(LOCK.read_text())
        for path, digest in plan["sources"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Frozen confirmation source changed: {path}")
        return plan

    sampling = shared.sampling
    origin = sampling.padded.freeze()
    cases_to_exclude = {f"shared_all15_{name}": x for name, x in baseline["cases"].items()}
    cases_to_exclude |= {f"prior_all15_{name}": x for name, x in shared.all_layers.freeze(binary)["cases"].items()}
    cases_to_exclude |= {f"padded_fresh_{name}": x for name, x in sampling.freeze()["cases"].items()}
    origin["documents"] = origin["documents"] | cases_to_exclude
    with patch.object(sampling, "NAMESPACE", "olmo-exact-all15-independent-low-interference-v1"):
        cases, archives = sampling.select(origin)
    paths = (Path(__file__), shared.LOCK, OLD.LOCK, Path(OLD.__file__))
    plan = baseline | {"sources": baseline["sources"] | archives | {str(p): sha256(p) for p in paths},
                       "cases": cases, "devices": [6, 5], "formal_metrics": list(METRICS),
                       "scope": "Independent full B2x1280 confirmation using the inherited readiness gate; "
                                "no timing when readiness fails. Same-graph exact proof and frozen balanced A/A blocks. "
                                "The ordinary and four-block teacher upper bounds must both be at most +5% for "
                                "first delivery and full request in each cohort. Require A/A within ±5%. "
                                "During timing, save all telemetry and require no observed foreign SM sample "
                                "above inherited readiness P90 threshold. No posthoc block exclusions."}
    if plan["readiness"] != OLD.READINESS:
        raise ValueError("The inherited low-interference contract changed")
    ROOT.mkdir(parents=True, exist_ok=True)
    save(LOCK, plan)
    return plan


def observed_foreign_sm(out):
    rows = [json.loads(row) for row in (out / "nvml_process_samples.jsonl").read_text().splitlines()]
    if not rows or any("nvml_error" in row for row in rows):
        raise RuntimeError("Missing valid per-process telemetry")
    active = [p for row in rows for p in row["usage"] if p["pid"] != os.getpid()]
    resident = {p for row in rows for label in ("compute", "graphics") for p in row["resident"][label]}
    return {"resident_other_pids": sorted(resident - {os.getpid()}),
            "foreign_samples": len(active), "maximum_foreign_sm": max((p["sm_percent"] for p in active), default=0)}


def run(plan, binary, device, trial):
    output = ROOT / f"gpu{device}_{trial}"
    output.mkdir(exist_ok=False)
    readiness, timing = OLD.readiness, shared.timing

    def require_readiness(path, rule):
        state = readiness(path, rule)
        if not state["eligible"] or any(x["name"] != "NVIDIA H100 80GB HBM3" for x in state["samples"]):
            raise LoadBlocked("Held-lease readiness exceeded the unchanged load gate")
        return state

    def verify_timing(graphs, cpu, proof, protocol, out):
        # Capture can take minutes; reacquire the same readiness evidence directly before each timing cohort.
        require_readiness(out / "before_timing_readiness.json", protocol["readiness"])
        result = timing(graphs, cpu, proof, protocol, out)
        observed = observed_foreign_sm(out)
        checks = {k: result[k]["aa_within_margin"] and result[k]["descriptive_teacher_upper_within_5pct"]
                  for k in protocol["formal_metrics"]}
        return result | {"foreign_activity": observed, "metric_pass": checks,
                         "passes": all(checks.values()) and observed["maximum_foreign_sm"]
                         <= protocol["readiness"]["maximum_p90_gpu_percent"]}

    status = {"protocol_sha256": sha256(LOCK), "device": device, "low_interference_gate_pass": False}
    with patch.multiple(shared, ROOT=output, LOCK=LOCK, GPU=device, timing=verify_timing), \
            patch.object(OLD, "readiness", require_readiness):
        try:
            shared.run(plan, binary)
        except (LoadBlocked, BlockingIOError) as exc:
            status["blocked"] = str(exc)
        else:
            details = json.loads((output / "result.json").read_text())["shared_comparisons"]
            status["low_interference_gate_pass"] = all(details[key]["bitwise_gate"]
                and details[key].get("timed", {}).get("passes", False) for key in plan["cases"])
    save(output / "status.json", status)
    print(status, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--device", type=int, choices=(6, 5), default=6)
    cli.add_argument("--trial", type=int, default=1)
    cli.add_argument("--binary", type=Path,
                     default=Path("/tmp/dry_disutil_20261218/olmo_odd_k_segments/segment_replay.so"))
    args = cli.parse_args()
    plan = freeze(args.binary)
    print("confirmation lock", sha256(LOCK), flush=True)
    if args.action == "run":
        run(plan, args.binary, args.device, args.trial)
