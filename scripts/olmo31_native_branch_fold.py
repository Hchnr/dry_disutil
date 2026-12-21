"""Verify causal teacher moves on the dense receiver before folding them into SwiGLU."""

import argparse
import fcntl
from pathlib import Path

import torch

from scripts import olmo31_action_advantage_gate as evidence
from scripts import olmo31_action_margin_writeback as earlier

io, trial, native = evidence.io, evidence.trial, evidence.native
REPORT = evidence.REPORT.parent / "native_branch_fold"
WORK = evidence.WORK.parent / "olmo31_native_branch_fold"
LOCK = REPORT / "source_protocol.json"


def freeze():
    if LOCK.exists():
        data = trial.read(LOCK)
        for path, digest in data["pins"].items():
            io.verify(path, digest)
        return data
    original, related = earlier.freeze(), evidence.freeze()
    if (original["anchor"], original["parameters"], original["stops"]) != (
            related["anchor"], related["parameters"], related["stops"]):
        raise ValueError("The dense anchor is incompatible with the archived proposal set")
    data = {k: related[k] for k in ("anchor", "models", "parameters", "stops", "discovery", "proposal_teachers", "guard")}
    pins = (Path(__file__), Path(evidence.__file__), earlier.LOCK, evidence.LOCK,
            Path("src/drydistill/olmo_decode.py"))
    data |= {"pins": {str(p): io.sha(p) for p in pins},
             "criterion": "Recompute every archived teacher proposal on the original unpruned receiver. "
                          "Take the first actual source divergence if original native rank is at most four and deficit "
                          "at most four logits. The receiver must fail unmodified, reproduce exact token replay with the "
                          "observation wrapper, then succeed with native EOS when only that single action is substituted. "
                          "A supplied prefix that independently passes is disallowed."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, data)
    return data


@torch.inference_mode()
def discover(plan, device):
    model, tok = native.load_model(plan["anchor"], device)
    rows, variants = {}, {}
    for domain, queue in plan["discovery"].items():
        baseline, _, _ = evidence.trace(model, tok, plan, domain, queue)
        wanted = evidence.propose(plan, domain, baseline)
        reporter, frames, _ = evidence.trace(model, tok, plan, domain, queue, wanted)
        if any(not evidence.same(row, baseline[k]) for k, row in reporter.items()):
            raise ValueError("The no-op observation altered a dense source trajectory")
        accepted = {}
        for k, item in wanted.items():
            logits = frames[k][0].float()
            if int(logits.argmax()) != item["winner"]:
                raise ValueError(f"The logged original native winner changed for {k}")
            best = logits.topk(evidence.TOP).indices.tolist()
            deficit = float(logits[item["winner"]] - logits[item["alternative"]])
            fits = item["alternative"] in best and deficit <= evidence.MAX_GAP
            rows[k] = item | {"native_top4": best, "deficit": deficit, "eligible": fits, "verified": False}
            if fits:
                accepted[k] = item
        observed, _, _ = evidence.trace(model, tok, plan, domain, queue, accepted, force=True)
        for case in queue:
            key, outcome = case["id"], observed[case["id"]]
            if key not in accepted:
                if not evidence.same(outcome, baseline[key]):
                    raise ValueError("The alternative disturbed another request in the same batch")
                continue
            item = rows[key]
            given = item["prefix"] + [item["alternative"]]
            if outcome["tokens"][:len(given)] != given:
                raise ValueError(f"Could not find the exact intervention at {key}")
            prefix_pass, _ = native.external.correct(domain, case, tok.decode(given, skip_special_tokens=False))
            item["verified"] = not prefix_pass and len(outcome["tokens"]) > len(given) and outcome["pass"] and outcome["finish"] == "eos"
            item["outcome"] = {k: outcome[k] for k in ("pass", "finish", "reason")}
        variants[domain] = {"original": baseline, "substituted": observed}
        print("dense causes", domain, len(queue), len(accepted),
              sum(x["verified"] and x["domain"] == domain for x in rows.values()), flush=True)
    raw = WORK / "dense_raw.json"
    io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "rows": variants})
    io.write_json(REPORT / "dense_causes.json", {"protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw), "events": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    incoming = freeze()
    print("frozen dense native source verification", io.sha(LOCK), flush=True)
    if not args.freeze_only:
        with (WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            discover(incoming, device)
