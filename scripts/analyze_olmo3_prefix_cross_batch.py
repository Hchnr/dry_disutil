"""Pair native batch-size outcomes and same-prefix BF16 fork margins."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from scripts import eval_olmo3_prefix_cross_batch as experiment
from scripts.ifeval_run import sha, write_json

PAIRS = ((1, 8), (4, 8), (1, 4))


def fork(left, right):
    first, second = left["tokens"], right["tokens"]
    for offset, (a, b) in enumerate(zip(first, second)):
        if a != b:
            return offset
    if len(first) != len(second) or left["finish"] != right["finish"]:
        return min(len(first), len(second))
    return None


def vectors(a, b):
    """All values come from real physical logits at an identical token prefix."""
    x, y = a.float(), b.float()
    difference = x - y
    one, two = int(a.argmax()), int(b.argmax())
    top_a, top_b = x.topk(2).values, y.topk(2).values
    v = {
        "logit_rms": difference.square().mean().sqrt().item(),
        "centered_logit_rms": (difference - difference.mean()).square().mean().sqrt().item(),
        "logit_max_abs": difference.abs().max().item(),
        "bit_differ_fraction": (a.view(torch.int16) != b.view(torch.int16)).float().mean().item(),
        "left_top_two_margin": (top_a[0] - top_a[1]).item(),
        "right_top_two_margin": (top_b[0] - top_b[1]).item(),
        "left_winner": one,
        "right_winner": two,
        "left_winner_drop": difference[one].item(),
        "right_winner_drop": -difference[two].item(),
        "left_winner_over_other": float(x[one] - x[two]),
        "right_winner_over_other": float(y[two] - y[one]),
    }
    return v


def quantiles(values):
    if not values:
        return None
    return dict(zip(("p10", "median", "p90", "max"), np.quantile(values, [.1, .5, .9, 1]).tolist(), strict=True))


def summary_numeric(rows):
    fields = ("logit_rms", "centered_logit_rms", "logit_max_abs", "bit_differ_fraction",
              "left_top_two_margin", "right_top_two_margin", "left_winner_over_other", "right_winner_over_other")
    return {key: quantiles([q[key] for q in rows]) for key in fields}


def compare_pair(roles, logits, left, right, archive_parity, stop_tokens):
    diffs, fixed_noise, measured = [], [], []
    count_flips = [0, 0]
    a, b = roles[left], roles[right]
    archives_can_pair = archive_parity or right != 8
    for key, aa in a.items():
        bb = b[key]
        loc = fork(aa, bb)
        if aa["strict"] != bb["strict"]:
            count_flips[int(bb["strict"])] += 1
        if loc is not None:
            item = {"id": key, "offset": loc, "left_finish": aa["finish"], "right_finish": bb["finish"],
                    "left_strict": aa["strict"], "right_strict": bb["strict"]}
            keyat = f"{key}@{loc}"
            if archives_can_pair and keyat in logits[left] and keyat in logits[right]:
                observation = vectors(logits[left][keyat], logits[right][keyat])
                if observation["left_winner"] == observation["right_winner"]:
                    raise ValueError("Divergent emitted actions do not reproduce in the observed logits")
                item["logits"] = observation
                measured.append(observation)
            diffs.append(item)
        if not archives_can_pair:
            continue
        for offset in experiment.OFFSETS:
            if loc is not None and offset >= loc:
                continue
            keyat = f"{key}@{offset}"
            if keyat in logits[left] and keyat in logits[right]:
                item = vectors(logits[left][keyat], logits[right][keyat])
                observed = {item["left_winner"], item["right_winner"]}
                # The B8 archive stores stop class, not the exact EOS symbol.
                if len(observed) > 1 and not observed.issubset(stop_tokens):
                    raise ValueError("A supposedly common natural action differed")
                fixed_noise.append(item)
    return {"n": len(a), "exact_visible_sequences_and_finish": len(a) - len(diffs), "forked": len(diffs),
            "fork_offsets_zero_based": quantiles([q["offset"] for q in diffs]),
            "strict_new_wins_vs_right": count_flips[0], "strict_new_losses_vs_right": count_flips[1],
            "strict_unchanged": len(a) - sum(count_flips), "measured_forks": len(measured),
            "fork_noise": summary_numeric(measured), "common_prefix_fixed_points": len(fixed_noise),
            "fixed_noise": summary_numeric(fixed_noise), "forks": diffs}


def scores(rows):
    return {"n": len(rows), "strict": sum(q["strict"] for q in rows.values()),
            "raw_correct": sum(q["correct"] for q in rows.values()),
            "eos": sum(q["finish"] == "eos" for q in rows.values()),
            "generated_tokens": sum(len(q["tokens"]) for q in rows.values())}


def combine(deltas, indices):
    absolute = sum(x.mean() for x in deltas.values()) * 50
    paired = sum(values[indices[k]].mean(axis=1) for k, values in deltas.items()) * 50
    return {"point_pp": absolute, "interval_pp": np.quantile(paired, [.025, .975]).tolist()}


def report():
    p = experiment.freeze()
    raw, trajectories, stability, scores_by_domain, archive_match = {}, {}, {}, {}, {}
    for domain in ("math", "code"):
        trajectories[domain], stability[domain], scores_by_domain[domain], archive_match[domain] = {}, {}, {}, {}
        for role in experiment.ROLES:
            runs, by_batch = {}, {}
            for batch in (1, 4, 8):
                _, vector, receipt_file = experiment.locations(role, domain, batch)
                receipt = experiment.panel.fit.read(receipt_file)
                arm = experiment.read_arm(role, domain, batch)
                raw[f"{role}/{domain}/{batch}"] = receipt | {"receipt_sha256": sha(receipt_file)}
                runs[batch] = {q["id"]: q for q in arm["rows"]}
                archive_match[domain][role] = arm["b8_archive_exact_rows"] if batch == 8 else None
                by_batch[batch] = load_file(vector, device="cpu")
            b8 = experiment.archived(p, role, domain)
            replay_ok = archive_match[domain][role] == len(b8)
            runs[8] = b8
            if any(set(r) != set(b8) for r in runs.values()):
                raise ValueError("A shape has dropped or mismatched cases")
            scores_by_domain[domain][role] = {str(batch): scores(values) for batch, values in runs.items()}
            trajectories[domain][role] = runs
            stability[domain][role] = {f"b{a}_vs_b{b}": compare_pair(runs, by_batch, a, b, replay_ok, set(p["stops"]))
                                      for a, b in PAIRS}
    cases = experiment.panel.fit.read(experiment.panel.CASES)
    ids = {d: [q["id"] for q in v] for d, v in cases.items()}
    rng = np.random.default_rng(p["seed"])
    indices = {d: rng.integers(0, len(order), (p["draws"], len(order))) for d, order in ids.items()}
    gain, all_pass, any_pass, casewise = {}, {}, {}, {}
    for domain, order in ids.items():
        a, b = (trajectories[domain][r] for r in experiment.ROLES)
        seqs = {r: np.array([[trajectories[domain][r][batch][k]["strict"] for k in order]
                             for batch in experiment.SHAPES], dtype=int) for r in experiment.ROLES}
        gain[domain] = {batch: np.array([int(b[batch][k]["strict"]) - int(a[batch][k]["strict"]) for k in order])
                        for batch in experiment.SHAPES}
        all_pass[domain] = {role: marks.all(axis=0).astype(int) for role, marks in seqs.items()}
        any_pass[domain] = {role: marks.any(axis=0).astype(int) for role, marks in seqs.items()}
        changes = np.array([gain[domain][batch] for batch in experiment.SHAPES])
        casewise[domain] = {"wins_in_all_shapes": int((changes == 1).all(axis=0).sum()),
                            "losses_in_all_shapes": int((changes == -1).all(axis=0).sum()),
                            "b8_wins": int((gain[domain][8] > 0).sum()),
                            "b8_wins_retained_at_b1": int(((gain[domain][8] > 0) & (gain[domain][1] > 0)).sum()),
                            "b8_wins_retained_at_b4": int(((gain[domain][8] > 0) & (gain[domain][4] > 0)).sum())}
    overall = {str(batch): combine({d: values[batch] for d, values in gain.items()}, indices)
               for batch in experiment.SHAPES}
    interactions = {f"b{batch}_vs_b8": combine({d: values[batch] - values[8] for d, values in gain.items()}, indices)
                    for batch in (1, 4)}
    aggregate = {"scores_by_domain": scores_by_domain, "posterior_minus_mixed_by_batch": overall,
                 "posterior_gain_change": interactions,
                 "casewise_gain_stability": casewise,
                 "all_shapes_pass": {d: {r: int(y.sum()) for r, y in x.items()} for d, x in all_pass.items()},
                 "any_shape_pass": {d: {r: int(y.sum()) for r, y in x.items()} for d, x in any_pass.items()},
                 "posterior_minus_mixed_all_shapes": combine({d: x["prefix_posterior"] - x["mixed"]
                                                               for d, x in all_pass.items()}, indices)}
    output = {"protocol_sha256": sha(experiment.LOCK), "pins": {str(Path(__file__)): sha(Path(__file__))},
              "archive_b8_replay_exact_rows": archive_match, "outcomes": aggregate, "stability": stability,
              "raw_receipts": raw}
    write_json(experiment.REPORT / "results.json", output)
    print(aggregate, archive_match, flush=True)


if __name__ == "__main__":
    report()
