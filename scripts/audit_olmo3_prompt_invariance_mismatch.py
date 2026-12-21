"""Isolate a revealed prompt variant whose first differing actions are both unedited."""

import argparse
from pathlib import Path

import torch

from scripts import eval_olmo3_graft_prompt_invariance as panel
from scripts import olmo3_native_margin_fit as native
from scripts.ifeval_run import sha, verify, write_json


graft, prior = panel.graft, panel.prior
REPORT = panel.REPORT / "b1_mismatch"
LOCK, OUT = REPORT / "protocol.json", REPORT / "outcome.json"


def freeze(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        if plan["gpu"] != gpu:
            raise ValueError("Keep the registered native device for both physical arms")
        return plan
    protocol = panel.freeze()
    modes = prior.pinned(panel.REPORT / "prefix_audit.json")["differences"]
    mismatch, = modes["B1"]
    case, = (row for row in prior.READ(panel.CASES) if row["id"] == mismatch["id"])
    target, = prior.pinned(graft.REPORT / "incumbent_delta.json")["rows"]
    edit = target["token_id"]
    if edit in (mismatch["old_action"], mismatch["new_action"]):
        raise ValueError("The intended anomaly must compare two unchanged actions")
    files = [Path(__file__), panel.LOCK, panel.CASES, panel.REPORT / "prefix_audit.json", graft.MODEL, graft.parent.MODEL]
    prefixes = []
    for role in panel.ROLES:
        file = f"{role}_b1.json"
        receipt, raw = panel.REPORT / file, panel.WORK / file
        verify(raw, prior.READ(receipt)["raw_sha256"])
        observed, = (row for row in prior.READ(raw)["rows"] if row["id"] == case["id"])
        prefixes.append(observed["tokens"][:mismatch["offset"]])
        files.extend((receipt, raw))
    if prefixes[0] != prefixes[1] or len(prefixes[0]) != mismatch["offset"]:
        raise ValueError("The revealed outputs did not contain the proposed common prefix")
    frozen = {"pins": {str(path): sha(path) for path in files}, "case": case, "scope": "Retrospective fixed-prefix "
              "B1 diagnostic on the sole revealed mismatch. Read both physical heads after exact matched prefix, and "
              "perform two A/A body passes and same-state physical head swaps. No scoring or weight fitting.",
              "mismatch": mismatch, "token": edit, "prefix": prefixes[0], "gpu": gpu, "stops": protocol["stops"]}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, frozen)
    return frozen


@torch.inference_mode()
def run(plan):
    if OUT.exists():
        return prior.pinned(OUT)
    models = {graft.parent.ROLE: prior.READ(graft.parent.MODEL), graft.ROLE: prior.READ(graft.MODEL)}
    token = plan["token"]
    near = [plan["mismatch"]["old_action"], plan["mismatch"]["new_action"], token]
    row = {"id": plan["case"]["id"], "kind": "preserve", "input_ids": plan["case"]["input_ids"],
           "target": plan["prefix"] + near[:1] + plan["stops"][:1]}
    data, tensors = {}, {}
    with prior.gpu_lease(plan["gpu"]) as device:
        ids = torch.tensor([token], device=device)
        for role, opposite in ((graft.parent.ROLE, graft.ROLE), (graft.ROLE, graft.parent.ROLE)):
            net, _ = prior.model({"models": models}, role, device)
            tape = []
            for _ in range(2):
                steps, _, _, _ = native.capture(net, {"calibration": [{"cohort": "revealed", "rows": [row]}],
                                                      "stops": plan["stops"]}, ids, allow_conflicts=True)
                focal = steps[plan["mismatch"]["offset"]]
                hidden = focal.hidden.detach().clone()
                full = focal.loaded_logits[0, -1].detach().clone()
                if not torch.equal(net.lm_head(hidden)[0, -1], full):
                    raise ValueError("Head-only same-weight forward was not native-exact")
                active = net.lm_head.weight[token].clone()
                try:
                    net.lm_head.weight[token].copy_(prior.head_rows(models[opposite], [token])[0].to(device))
                    swapped = net.lm_head(hidden)[0, -1].detach().clone()
                finally:
                    net.lm_head.weight[token].copy_(active)
                different = (full != swapped).nonzero().flatten().tolist()
                tape.append((hidden.cpu(), full.cpu(), {"winner": int(full.argmax()), "swapped_winner": int(swapped.argmax()),
                             "original_scores": {str(k): float(full[k]) for k in near},
                             "swapped_scores": {str(k): float(swapped[k]) for k in near}, "swapped_difference_ids": different}))
                del steps
            a, b = tape
            data[role] = {"native": [a[2], b[2]], "aa_hidden_equal": torch.equal(a[0], b[0]),
                          "aa_full_logits_equal": torch.equal(a[1], b[1])}
            tensors[role] = [a[0], a[1]]
            del net, tape
            torch.cuda.empty_cache()
    before, after = [tensors[role] for role in panel.ROLES]
    delta = after[0].float() - before[0].float()
    report = {"pins": {str(LOCK): sha(LOCK)}, "models": data, "hidden_equal_between_models": torch.equal(after[0], before[0]),
              "hidden_rms_difference": float(delta.square().mean().sqrt()),
              "hidden_different_bf16_values": int((after[0] != before[0]).sum()),
              "full_logits_different_bf16_values": int((after[1] != before[1]).sum())}
    write_json(OUT, report)
    print(report, flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=1)
    run(freeze(cli.parse_args().gpu))
