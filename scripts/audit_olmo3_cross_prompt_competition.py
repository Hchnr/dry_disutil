"""Measure native readout competition at identical cached support prefixes."""

import argparse
import fcntl
from contextlib import nullcontext
from unittest.mock import patch

import torch
from transformers import LogitsProcessor

from scripts import olmo3_cross_prompt_action_transfer as panel
from scripts.ifeval_run import sha, verify, write_json


class PrefixReplay(LogitsProcessor):
    def __init__(self, case, witness, focused_rows):
        self.prompt = case["input_ids"]
        self.prefix = witness["branch_words"]
        self.steps = {s["generated_index"]: s for s in witness["competitive_steps"]}
        self.focused_rows = focused_rows
        self.observed = []

    def __call__(self, ids, scores):
        step = ids.shape[1] - len(self.prompt)
        if ids.tolist() != [self.prompt + self.prefix[:step]]:
            raise ValueError("The native replay left its exact certified prefix")
        if step in self.steps:
            target, rival = (self.steps[step][k] for k in ("target", "rival"))
            logits = scores[0].float()
            others = logits.clone()
            others[target] = -torch.inf
            self.observed.append({"step": step, "target": target, "original_rival": rival,
                                  "margin_vs_original_rival": float(logits[target]-logits[rival]),
                                  "margin_vs_current_best": float(logits[target]-others.max()),
                                  "observed_top": int(logits.argmax()),
                                  "shared_row_logits": {i: float(logits[i]) for i in self.focused_rows}})
        chosen = torch.full_like(scores, -torch.inf)
        chosen[0, self.prefix[step]] = scores[0, self.prefix[step]]
        return chosen


@torch.inference_mode()
def run(plan, registration, device, native_only=False):
    fit = panel.READ(panel.REPORT / "fitting_protocol.json")
    raw = fit["release_source"]
    recorded = fit["pins"].get(raw)
    if recorded is None:
        from scripts import fit_olmo3_cross_prompt_rival_balance as balance

        verify(balance.LOCK, fit["pins"][str(balance.LOCK)])
        recorded = panel.READ(balance.LOCK)["pins"][raw]
    verify(raw, recorded)
    witnesses = {k: r["winning"] for k,r in panel.READ(raw)["outcomes"].items() if r["winning"]}
    steps = [s for w in witnesses.values() for s in w["competitive_steps"]]
    focus = sorted({s["target"] for s in steps} & {s["rival"] for s in steps})
    cases = [q for q in plan["sets"]["support"] if q["id"] in witnesses]
    measurements = {}
    for role in registration["roles"][1:]:
        model, tokenizer = panel.open_model(plan, role, device)
        observed = {}
        for case in cases:
            if native_only:
                result = panel.old.oracle.generate(model, tokenizer, case, plan)[0]
                release = witnesses[case["id"]]["generated"]
                observed[case["id"]] = {"strict": result["strict"], "finish": result["finish"],
                                        "same_as_certified_tokens": result["tokens"] == release["tokens"]}
                continue
            replay = PrefixReplay(case, witnesses[case["id"]], focus)
            panel.old.oracle.generate(model, tokenizer, case, plan | {"cap": max(replay.steps)+1}, branch=replay)
            if len(replay.observed) != len(replay.steps):
                raise ValueError("The native prefix did not reach every registered decision")
            observed[case["id"]] = replay.observed
        measurements[role] = observed
        del model
    out = {"registration_sha256": sha(panel.OUTCOME_LOCK), "gpu": device.index, "measurements": measurements}
    if native_only:
        write_json(panel.REPORT/f"unforced_native_support_gpu{device.index}.json",
                   out | {"scope": "Unforced B1 native support."})
        print(measurements, flush=True)
    else:
        write_json(panel.REPORT/"shared_row_competition.json", out | {"shared_target_and_rival_rows": focus,
                   "scope": "Identical forced B1 support prefixes. Unforced evaluation is separate."})
        print("competing output rows", focus, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--native-only", action="store_true")
    branch = cli.add_mutually_exclusive_group()
    branch.add_argument("--rival-balanced", action="store_true")
    branch.add_argument("--radius-audit", action="store_true")
    args = cli.parse_args()
    plan = panel.freeze()
    if args.radius_audit:
        from scripts import fit_olmo3_cross_prompt_radius_audit as radius

        results = patch.multiple(panel, REPORT=radius.REPORT, WORK=radius.WORK,
                                 OUTCOME_LOCK=radius.REPORT/"holdout_registration.json")
    elif args.rival_balanced:
        from scripts import fit_olmo3_cross_prompt_rival_balance as balanced

        results = patch.multiple(panel, REPORT=balanced.REPORT, WORK=balanced.WORK,
                                 OUTCOME_LOCK=balanced.REPORT/"holdout_registration.json")
    else:
        results = nullcontext()
    with results, (panel.old.prior.CORE.panel.WORK.parent/f"cuda{args.gpu}.lease").open("r+") as lease:
        registration = panel.register()
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.gpu)
        torch.set_float32_matmul_precision("highest")
        run(plan, registration, torch.device(f"cuda:{args.gpu}"), args.native_only)
