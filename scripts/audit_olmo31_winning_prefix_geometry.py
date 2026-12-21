"""Separate readout-weight and hidden-state effects at common native action forks."""

import argparse
import fcntl
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import audit_olmo31_winning_prefix_splice as replay
from scripts.ifeval_run import sha, verify, write_json

REPORT = replay.REPORT / "geometry"
WORK = replay.WORK / "geometry"


def split_margin(hidden_a, hidden_b, direction_a, direction_b):
    """Allocate the two bilinear cross terms symmetrically."""
    a, b = (torch.as_tensor(x, dtype=torch.float64) for x in (hidden_a, hidden_b))
    u, v = (torch.as_tensor(x, dtype=torch.float64) for x in (direction_a, direction_b))
    weight = (v - u).dot((a + b) * 0.5)
    hidden = ((u + v) * 0.5).dot(b - a)
    return float(weight), float(hidden), float(v.dot(b) - u.dot(a))


@torch.inference_mode()
def capture(plan, role, device):
    report = REPORT / f"{role}.json"
    target = WORK / f"{role}.pt"
    if report.exists():
        record = replay.old.READ(report)
        verify(replay.LOCK, record["splice_protocol_sha256"])
        verify(target, record["sha256"])
        return
    spec = plan["sources"][role]
    folder = Path(spec["path"])
    for filename, digest in spec["shards"].items():
        verify(folder / filename, digest)
    net = replay.old.BASE.common.load_model(folder, device)
    stored = []
    state = [None]

    def hidden(_, args):
        state[0] = args[0]

    original = replay.old.READ(replay.old.CASES)
    with net.lm_head.register_forward_pre_hook(hidden), decoder_layer_rope():
        for group, rows in replay.old.READ(replay.ROWS).items():
            source = [row for row in rows if role in (replay.RECIPIENT, row["donor"])]
            if not source:
                continue
            bucket = plan["batch"]
            maximum = (max(len(q["input_ids"]) for q in original[group]) + 63) // 64 * 64
            total = (maximum + plan["limits"][group] + 127) // 128 * 128
            runner = FixedShapeDecoder(net, batch=bucket, context=total, physical_batch=bucket, max_prompt=maximum)
            decode_hidden = state[0]
            work = defaultdict(list)
            for row in source:
                work[(len(row["case"]["input_ids"]) + 63) // 64].append(row)
            for same_width in work.values():
                for first in range(0, len(same_width), bucket):
                    cases = same_width[first:first + bucket]
                    input_ids = [q["case"]["input_ids"] for q in cases]
                    scores = runner.prefill(input_ids, list(range(len(cases))))
                    vectors = state[0]
                    lengths = [len(ids) for ids in input_ids]
                    for t in range(max(q["pivot"] for q in cases) + 1):
                        for i, row in enumerate(cases):
                            if t != row["pivot"]:
                                continue
                            donor, base = row["donor_suffix"][0], row["native_first"]
                            direction = net.lm_head.weight[donor].float() - net.lm_head.weight[base].float()
                            actual = int(scores[i].argmax())
                            expected = base if role == replay.RECIPIENT else donor
                            recorded = bool(actual == expected)
                            stored.append({
                                "case": row["case"]["id"], "group": group, "donor": row["donor"],
                                "stage": row["stage"], "pivot": t, "expected_action": expected,
                                "recaptured_action": actual, "top1_reproduced": recorded,
                                "margin": float(scores[i, donor].float() - scores[i, base].float()),
                                "h": vectors[i].float().cpu(), "a": direction.cpu(),
                            })
                        active = [t < r["pivot"] for r in cases]
                        if not any(active):
                            break
                        padding = [0] * (bucket - len(cases))
                        moves = [r["common"][t] if keep else 0 for r, keep in zip(cases, active, strict=True)]
                        current = [n + t if keep else 0 for n, keep in zip(lengths, active, strict=True)]
                        runner.step(moves + padding, current + padding)
                        scores = runner.decode_logits
                        vectors = decode_hidden
            del runner
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    REPORT.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".pending")
    torch.save(stored, temp)
    temp.replace(target)
    write_json(report, {"splice_protocol_sha256": sha(replay.LOCK), "sha256": sha(target),
                        "recorded": len(stored), "native_replays": sum(r["top1_reproduced"] for r in stored)})
    print(role, len(stored), sum(r["top1_reproduced"] for r in stored), flush=True)


def report():
    sources = {}
    for role in replay.ROLES:
        rec = replay.old.READ(REPORT / f"{role}.json")
        f = WORK / f"{role}.pt"
        verify(replay.LOCK, rec["splice_protocol_sha256"])
        verify(f, rec["sha256"])
        rows = torch.load(f, map_location="cpu", weights_only=True)
        sources[role] = {(q["group"], q["case"]): q for q in rows}
    aux = replay.REPORT / "result.json"
    attributable = {}
    if aux.exists():
        p = replay.old.READ(aux)
        verify(replay.LOCK, p["protocol_sha256"])
        attributable = {(r["group"], r["id"]): r for r in p["per_question"]}
    values = []
    for key, a in sources[replay.RECIPIENT].items():
        b = sources[a["donor"]][key]
        if not a["top1_reproduced"] or not b["top1_reproduced"]:
            continue
        weights, state, exact = split_margin(a["h"], b["h"], a["a"], b["a"])
        native = b["margin"] - a["margin"]
        if abs(weights + state - exact) > 1e-9:
            raise ValueError("Exact bilinear margin reconstruction failed")
        values.append({k: a[k] for k in ("group", "case", "pivot", "donor", "stage")} | {
            "recipient_margin_BF16": a["margin"], "donor_margin_BF16": b["margin"],
            "delta_readout_weight": weights, "delta_hidden": state,
            "delta_native_BF16": native, "rounding_difference": native - exact,
            "any_graft_rescued": any(r["recipient_succeeds"] for r in attributable.get(key, {}).get("dose", {}).values()),
            "hidden_cosine": float(torch.nn.functional.cosine_similarity(a["h"], b["h"], dim=0)),
            "readout_direction_cosine": float(torch.nn.functional.cosine_similarity(a["a"], b["a"], dim=0)),
        })
    summary = {}
    for name, cohort in (("all", values), ("rescued", [r for r in values if r["any_graft_rescued"]])):
        if not cohort:
            continue
        total = {k: sum(r[k] for r in cohort) for k in (
            "delta_readout_weight", "delta_hidden", "delta_native_BF16", "rounding_difference")}
        summary[name] = {"count": len(cohort), "sum_margins": total,
                         "weight_larger_abs": sum(abs(x["delta_readout_weight"]) > abs(x["delta_hidden"]) for x in cohort),
                         "median_hidden_cosine": float(np.median([r["hidden_cosine"] for r in cohort])),
                         "median_readout_direction_cosine": float(np.median([r["readout_direction_cosine"] for r in cohort]))}
    output = {"splice_protocol_sha256": sha(replay.LOCK), "source_script_sha256": sha(Path(__file__)),
              "splice_results_sha256": sha(aux) if aux.exists() else None, "per_question": values, "summary": summary}
    write_json(REPORT / "summary.json", output)
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roles", nargs="+", choices=("report", *replay.ROLES))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    config = replay.freeze()
    for role in args.roles:
        if role == "report":
            report()
        else:
            with (replay.old.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                capture(config, role, device)
