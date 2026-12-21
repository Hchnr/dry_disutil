"""Measure native decision coverage of the existing one-row graft on the revealed panel."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts import eval_olmo3_archive_branch_graft as panel
from scripts.ifeval_run import sha, verify, write_json


graft, prior = panel.graft, panel.prior
REPORT = graft.REPORT / "decision_coverage"
LOCK, RESULT = REPORT / "protocol.json", REPORT / "outcome.json"
DELTA = graft.REPORT / "incumbent_delta.json"
TRAJECTORIES = panel.REPORT / "paired_trajectory_audit.json"


def freeze(gpu):
    if LOCK.exists():
        frozen = prior.pinned(LOCK)
        if frozen["gpu"] != gpu:
            raise ValueError("The native-geometry comparison is pinned to its original device")
        return frozen
    panel_data = panel.freeze()
    comparison = prior.pinned(TRAJECTORIES)
    rows = prior.pinned(DELTA)["rows"]
    if len(rows) != 1 or any(comparison["comparison"][f"B{b}"]["identical_tokens_and_stop"] != len(panel_data["cases"])
                             for b in panel_data["shapes"]):
        raise ValueError("The revealed single-row test must have identical native trajectories for both physical arms")
    paths = (Path(__file__), DELTA, TRAJECTORIES, panel.LOCK, panel.CASES, panel.JOINT,
             graft.FIT, graft.FREE, graft.MODEL, graft.parent.MODEL)
    frozen = {"pins": {str(path): sha(path) for path in paths}, "target": rows[0]["token_id"], "gpu": gpu,
              "shapes": panel_data["shapes"], "cases": panel_data["cases"],
              "scope": "Retrospective only. Replay the revealed 24 prompts through the original native model and "
                       "within each native call swap the one physically changed BF16 row, then restore before decoding. "
                       "Check complete logits and argmax without changing model behavior or using any of these states for fitting."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, frozen)
    return frozen


class PairObserver:
    def __init__(self, head, token, before, after, lengths):
        self.head, self.token, self.before, self.after = head, token, before, after
        self.lengths, self.offset, self.rows = lengths, 0, []
        self.changed_words_excluding_target = 0
        self.delta = after.double() - before.double()

    def __call__(self, head, inputs, original):
        if self.offset == 0 and not torch.equal(head.forward(*inputs), original):
            raise ValueError("Direct native head A/A differed within the generated batch")
        lanes = [i for i, n in enumerate(self.lengths) if self.offset < n]
        if not lanes:
            raise ValueError("Generation called the head after all registered EOS targets were delivered")
        with torch.inference_mode():
            head.weight[self.token].copy_(self.after)
            try:
                changed = head.forward(*inputs)
            finally:
                head.weight[self.token].copy_(self.before)
        x = original[lanes, -1].float()
        y = changed[lanes, -1].float()
        differing = x != y
        differing[:, self.token] = False
        self.changed_words_excluding_target += int(differing.sum())
        before_top, after_top = x.argmax(1), y.argmax(1)
        original_logit, new_logit = x[:, self.token].clone(), y[:, self.token]
        x[:, self.token] = -torch.inf
        rival, rival_id = x.max(1)
        dot = inputs[0][lanes, -1].double() @ self.delta
        # Preserve the incumbent return value. Store the work for the audit on host only.
        values = torch.stack((before_top, after_top, rival_id, original_logit, new_logit, rival, dot), 1).tolist()
        for lane, value in zip(lanes, values, strict=True):
            self.rows.append((lane, self.offset, value))
        self.offset += 1


@torch.inference_mode()
def run(frozen):
    if RESULT.exists():
        return prior.pinned(RESULT)
    settings = panel.freeze()
    cases = prior.READ(panel.CASES)
    before_spec, after_spec = map(prior.READ, (graft.parent.MODEL, graft.MODEL))
    words = frozen["target"]
    data = {}
    score_pins = {}
    with prior.gpu_lease(frozen["gpu"]) as device:
        net, tokenizer = prior.model({"models": {graft.parent.ROLE: before_spec}}, graft.parent.ROLE, device)
        before, after = (prior.head_rows(spec, [words])[0].to(device) for spec in (before_spec, after_spec))
        if not torch.equal(net.lm_head.weight[words], before):
            raise ValueError("Loaded baseline differs from the audited physical head row")
        for shape in frozen["shapes"]:
            stem = f"{graft.parent.ROLE}_b{shape}.json"
            receipt = panel.REPORT / stem
            raw = panel.WORK / stem
            verify(raw, prior.READ(receipt)["raw_sha256"])
            score_pins[str(receipt)] = sha(receipt)
            previous = prior.READ(raw)["rows"]
            observations, unrelated_flips = [], 0
            for index in range(0, len(cases), shape):
                batch = cases[index:index + shape]
                targets = [graft.tokens_of(row) for row in previous[index:index + shape]]
                observer = PairObserver(net.lm_head, words, before, after, [len(r) for r in targets])
                hook = net.lm_head.register_forward_hook(observer)
                try:
                    current = prior.OLD.generate(net, tokenizer, batch, settings | {"batch": shape})
                finally:
                    hook.remove()
                if [graft.tokens_of(row) for row in current] != targets or sum(map(len, targets)) != len(observer.rows):
                    raise ValueError("The diagnostic could not reproduce every archived native prefix")
                unrelated_flips += observer.changed_words_excluding_target
                for lane, pos, value in observer.rows:
                    a, b, competitor, old_logit, new_logit, rival, diff = value
                    case = batch[lane]
                    observations.append({"id": case["id"], "family": case["family"], "offset": pos,
                                         "old_top": int(a), "new_top": int(b), "competitor": int(competitor),
                                         "old_target_logit": old_logit, "new_target_logit": new_logit,
                                         "competitor_logit": rival, "dot_delta": diff})
            if unrelated_flips:
                raise ValueError("Other BF16 logits changed under a one-row physical swap")
            dot = np.asarray([row["dot_delta"] for row in observations])
            margins = np.asarray([row["old_target_logit"] - row["competitor_logit"] for row in observations])
            gains = np.asarray([row["new_target_logit"] - row["old_target_logit"] for row in observations])
            by_family = Counter(row["family"] for row in observations)
            summary = {"positions": len(observations), "per_family_positions": dict(by_family),
                       "argmax_changes": sum(row["old_top"] != row["new_top"] for row in observations),
                       "target_already_first": sum(row["old_top"] == words for row in observations),
                       "rounded_target_logit_changes": int((gains != 0).sum()),
                       "target_behind_by_at_most_quarter": int(((margins < 0) & (margins >= -.25)).sum()),
                       "target_behind_by_at_most_half": int(((margins < 0) & (margins >= -.5)).sum()),
                       "positive_dot": int((dot > 0).sum()), "negative_dot": int((dot < 0).sum()),
                       "dot_delta_p05_median_p95": np.quantile(dot, (.05, .5, .95)).tolist(),
                       "largest_rounded_gain": float(np.max(gains)),
                       "closest_losing_positions": [row for row in sorted(observations,
                           key=lambda r: abs(r["old_target_logit"] - r["competitor_logit"]))
                           if row["old_top"] != words][:12]}
            details = REPORT / f"observations_b{shape}.json"
            write_json(details, {"rows": observations})
            summary["observations_sha256"] = sha(details)
            data[f"B{shape}"] = summary
            print(f"B{shape}", {k: v for k, v in summary.items() if k not in ("closest_losing_positions",)}, flush=True)
    report = {"pins": {str(LOCK): sha(LOCK), **score_pins}, "target": words, "results": data}
    write_json(RESULT, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    run(freeze(parser.parse_args().gpu))
