"""Screen the original development programs for bounded native prefix bridges."""

from pathlib import Path

import torch

from scripts import audit_olmo3_archive_prefix_bridge as bridge
from scripts.ifeval_run import sha, write_json


REPORT = bridge.REPORT / "earlier_dev_code"
LOCK, OUT = (REPORT / name for name in ("protocol.json", "outcome.json"))


def freeze():
    if LOCK.exists():
        return bridge.prior.pinned(LOCK)
    parent = bridge.prior.pinned(bridge.LOCK)
    root = bridge.execution.REPORT.parent / "physical_compression_execution_prefix"
    work = bridge.execution.WORK.parent / root.name
    original_protocol = root / "execution_protocol.json"
    old = bridge.prior.pinned(original_protocol)
    dev = old["cases"]["dev_code"]
    pins = [Path(__file__), Path(bridge.__file__), bridge.LOCK, original_protocol]
    candidates = {}
    guards = {row["id"] for row in bridge.prior.pinned(bridge.graft.REQUIREMENTS)["positions"]}
    for role in ("gain_weighted_20480", "causal_readout", "opposite_readout"):
        name = f"{role}_dev_code"
        old_raw = work / f"{name}.json"
        donors = bridge.witnessed_rows(old_raw, root / f"{name}_completion.json", pins)
        for case in dev:
            key = case["id"]
            if key in guards or key in candidates or not donors[key]["strict"] or donors[key]["finish"] != "eos":
                continue
            batch, lane = bridge.group(dev, key)
            candidates[key] = {"id": key, "batch": batch, "lane": lane, "donor": donors[key], "source": str(old_raw)}
    result = parent | {"pins": {str(path): sha(path) for path in pins}, "dev_code": dev,
                       "eligible_with_strict_earlier_donor": candidates, "maximum_failed_candidates": 2,
                       "scope": "Supplement only the original development-code split of the earlier execution-prefix experiment. No fixed_code_36 or later suite. Compare a pinned strict native donor to current graft with fixed true B4 contiguous half-batches of the old B8 order, matching B1 when a candidate needs intervention; identical 2/4/6-action and foil rules as the first tranche. Test at most two actual current B4 failures in original order."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, result)
    return result


@torch.inference_mode()
def run(plan):
    roles = [bridge.graft.ROLE]
    tested, qualified = [], []
    with bridge.prior.gpu_lease(plan["gpu"]) as device:
        torch.set_float32_matmul_precision("highest")
        net, tok = bridge.prior.model(plan, roles[0], device)
        baseline = bridge.prior.OLD.generate(net, tok, plan["dev_code"], plan | {"batch": 4})
        choices = plan["eligible_with_strict_earlier_donor"]
        failed = [row for row in baseline if row["id"] in choices and not row["strict"]]
        print("Earlier DEV code natural successes", sum(row["strict"] for row in baseline), "of", len(baseline),
              "failures with pinned donors", [row["id"] for row in failed], flush=True)
        for record in failed[:plan["maximum_failed_candidates"]]:
            candidate = choices[record["id"]]
            for shape in (4, 1):
                result = bridge.run_shape(net, tok, plan, candidate, shape)
                tested.append({"id": record["id"], "shape": shape, "result": result})
                print(record["id"], shape, "natural", result["baseline"]["strict"],
                      [(trial["dose"], len(trial["released"]["forced_steps"]), trial["released"]["strict"],
                        trial["released"]["blocker"]) for trial in result["tries"]], flush=True)
                for trial in result["tries"]:
                    release = trial["released"]
                    steps = release["forced_steps"]
                    if not release["strict"] or len(steps) < 2:
                        continue
                    found = release | {"model": roles[0], "forced_steps": [event["offset"] for event in steps],
                                       "forced_competitions": steps, "current_graft_natural": result["baseline"],
                                       "foil": result.get("foil")}
                    for field in ("batch_rows", "batch_rows_reference"):
                        if field in result:
                            found[field] = result[field]
                    qualified.append(found)
    write_json(OUT, {"pins": {str(LOCK): sha(LOCK)}, "paths": qualified, "natural_current_graft": baseline,
                     "n_earlier_correct_sources": len(choices), "current_failures_with_correct_donor": [r["id"] for r in failed],
                     "bridge_trials": tested})
    print(OUT, flush=True)


if __name__ == "__main__":
    run(freeze())
