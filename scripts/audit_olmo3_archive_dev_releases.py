"""Reproduce and export eligible strict releases from the original development archive."""

from pathlib import Path

import torch

from scripts import audit_olmo3_archive_dev_bridges as dev
from scripts.ifeval_run import sha, write_json


OUT = dev.REPORT / "verified_releases.json"


@torch.inference_mode()
def run():
    bridge = dev.bridge
    plan = bridge.prior.pinned(dev.LOCK)
    discovery = bridge.prior.pinned(dev.OUT)
    verified = []
    with bridge.prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = bridge.prior.model(plan, bridge.graft.ROLE, device)
        for entry in discovery["bridge_trials"]:
            result = entry["result"]
            good = next((trial for trial in result["tries"]
                         if trial["released"]["strict"] and trial["released"]["forced_steps"]), None)
            if good is None:
                continue
            case = plan["eligible_with_strict_earlier_donor"][entry["id"]]
            shape = entry["shape"]
            natural = bridge.generate(net, tok, plan, case, shape, all_lanes=True)
            if natural["strict"]:
                raise ValueError("The archived negative did not repeat")
            prefix, donor = bridge.compatible_segments(natural["tokens"], case["donor"]["tokens"], tok)
            previous = good["released"]
            released = bridge.generate(net, tok, plan, case, shape, bridge=(prefix, donor, good["dose"], None))
            if not released["strict"] or released["terminal"] not in plan["stops"]:
                raise ValueError("The archived positive did not repeat")
            if previous["tokens"] != released["tokens"] or previous["forced_steps"] != released["forced_steps"]:
                raise ValueError("The released token or native margin did not repeat")
            events = released["forced_steps"]
            schedule = {event["offset"]: event["chosen"] for event in events}
            foil = bridge.generate(net, tok, plan, case, shape, bridge=(prefix, donor, len(events), schedule))
            observed_baselines = discovery["natural_current_graft"]
            lanes = []
            for row in natural["batch_rows"]:
                prior = next(item for item in observed_baselines if item["id"] == row["id"])
                lanes.append(row | {"discovery_tokens": bridge.tokens(prior)})
            path = released | {"model": bridge.graft.ROLE,
                               "forced_steps": list(schedule),
                               "forced_competitions": events,
                               "current_graft_natural": natural,
                               "batch_rows": lanes,
                               "foil": foil | {"matched_dose": len(foil["forced_steps"]) == len(events)},
                               "donor_source": case["source"]}
            verified.append(path)
            print(entry["id"], shape, len(natural["tokens"]), "->", len(released["tokens"]), events,
                  "foil", len(foil["forced_steps"]), foil["blocker"], foil["strict"], flush=True)
            pins = [Path(__file__), dev.LOCK, dev.OUT, bridge.LOCK, bridge.graft.MODEL, bridge.graft.RELOAD]
            write_json(OUT, {"pins": {str(file): sha(file) for file in pins}, "paths": verified})


if __name__ == "__main__":
    run()
