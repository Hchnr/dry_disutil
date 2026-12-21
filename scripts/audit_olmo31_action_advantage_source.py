"""Measure the exported intervention on its seven already verified causal source prompts."""

import argparse
from pathlib import Path

from scripts import eval_olmo31_action_advantage_gate as task

LOCK = task.exp.REPORT / "source_replay_protocol.json"


def freeze():
    if LOCK.exists():
        x = task.trial.read(LOCK)
        for path, digest in x["pins"].items():
            task.io.verify(Path(path), digest)
        return x
    pins = (
        Path(__file__), Path(task.__file__), task.LOCK, task.exp.LOCK,
        task.exp.REPORT / "physical.json", task.exp.REPORT / "discovery.json",
    )
    x = {
        "pins": {str(p): task.io.sha(p) for p in pins},
        "criterion": (
            "Same archived source prompts at native original context on the exported advantage-only mode. "
            "Count whether the one freely chosen intervention has the exact already certified action/position, "
            "and whether it actually gives natural EOS and an exact answer or directly verified execution. "
            "None of these is a held-author gain or a new checkpoint selection."
        ),
    }
    task.io.write_json(LOCK, x)
    return x


def run(device):
    freeze()
    plan = task.exp.freeze()
    proof = task.trial.read(task.exp.REPORT / "discovery.json")
    model, tok = task.load_model(task.trial.read(task.exp.REPORT / "physical.json"), device)
    data, summaries = {}, {}
    for d, queue in plan["discovery"].items():
        values = task.generate(model, tok, plan, d, queue, "advantage")
        data[d] = values
        for key, x in values.items():
            event = proof["events"].get(key, {})
            if not event.get("verified", False):
                continue
            action = x["interventions"]
            expected = [{"index": event["index"], "old": event["winner"], "new": event["alternative"]}]
            summaries[key] = {
                "domain": d, "finished_naturally": x["finish"] == "eos", "actual_pass": x["pass"],
                "length": len(x["tokens"]), "matched_certified_action": action == expected, "interventions": action,
            }
        print(d, {k: r for k, r in summaries.items() if r["domain"] == d}, flush=True)
    raw = task.exp.WORK / "source_replay_raw.json"
    task.io.write_json(raw, {"protocol_sha256": task.io.sha(LOCK), "rows": data})
    task.io.write_json(task.exp.REPORT / "source_replay.json", {
        "protocol_sha256": task.io.sha(LOCK), "raw_sha256": task.io.sha(raw), "sources": summaries,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:4")
    cli = parser.parse_args()
    freeze()
    print("sealed source-activation check", task.io.sha(LOCK), flush=True)
    if cli.action == "run":
        run(cli.device)
