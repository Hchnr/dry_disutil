"""Replay a Code token and a logit-matched alternative on both-failed code tasks."""

import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import fit_olmo31_fusion_branch_transport as transport
from scripts.audit_olmo31_compact_code_forks import first_difference
from scripts.ifeval_run import sha, verify, write_json

REPORT = trial.REPORT / "composed_forks"
LOCK = REPORT / "protocol.json"
ARMS = ("fusion", "code", "matched_alternative")
SPLITS = ("seed", "fit")


def protocol():
    trial.checked()
    if not LOCK.exists():
        sources = [Path(__file__), trial.LOCK, transport.FIT_LOCK,
                   *(trial.split_lock(split) for split in SPLITS),
                   *(trial.log_path(split, role) for split in SPLITS for role in trial.ROLES[:2])]
        REPORT.mkdir(parents=True, exist_ok=True)
        write_json(LOCK, {
            "files": {str(path): sha(path) for path in sources},
            "eligible": "Both native completions failed; first emitted difference before index 96.",
            "arms": "Force the original fusion token, Code token, or the closest fusion logit to the Code "
                    "token among the top 16, excluding the two actual tokens and stops.",
            "success": "Same fusion finishes the unused budget and passes; forced prefix alone fails.",
            "scope": "Training-cohort mechanism probe without candidate selection or weight updates.",
        })
    for source, digest in trial.previous.read(LOCK)["files"].items():
        verify(Path(source), digest)


@torch.inference_mode()
def replay(split, device):
    protocol()
    path = REPORT / f"{split}.json"
    if path.exists():
        raise FileExistsError(path)
    plan = trial.checked()
    tokenizer = Tokenizer.from_file(plan["tokenizer"])
    a, b = (trial.results(plan, split, role) for role in trial.ROLES[:2])
    forks = []
    for case, prompt, _ in trial.items(plan, split, tokenizer):
        own, other = a[case["id"]], b[case["id"]]
        if own["verdict"] == "pass" or other["verdict"] == "pass":
            continue
        first = first_difference(own["tokens"], other["tokens"])
        if first is not None and first < 96:
            forks.append({"case": case, "prompt": prompt, "fusion": own["tokens"][:first + 1],
                          "code": other["tokens"][:first + 1]})
    model = trial.model_for(plan, "fusion", device)
    rankings, rows = {}, []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=plan["batch"], context=plan["context"])
        for start in range(0, len(forks), plan["batch"]):
            batch = forks[start:start + plan["batch"]]
            common = [record["prompt"] + record["code"][:-1] for record in batch]
            logits = decoder.prefill(common, list(range(len(batch)))).float()
            for fork, observed in zip(batch, logits, strict=True):
                teacher = fork["code"][-1]
                excluded = set(plan["stops"]) | {fork["fusion"][-1], teacher}
                choices = [token for token in observed.topk(16).indices.tolist() if token not in excluded]
                other = min(choices, key=lambda token: (abs(float(observed[token] - observed[teacher])), token))
                fork["matched_alternative"] = fork["code"][:-1] + [other]
                rankings[fork["case"]["id"]] = {
                    arm: {"token": fork[arm][-1], "logit": float(observed[fork[arm][-1]]),
                          "rank": 1 + int((observed > observed[fork[arm][-1]]).sum())}
                    for arm in ARMS
                }
        replays = {arm: transport.continuation(decoder, plan, tokenizer, forks, arm) for arm in ARMS}
        for fork in forks:
            key = fork["case"]["id"]
            evidence = {}
            for arm in ARMS:
                trace = replays[arm][key]
                evidence[arm] = {
                    "verdict": trace["verdict"], "prefix_verdict": trace["prefix_verdict"],
                    "rescued": trace["verdict"] == "pass" and trace["prefix_verdict"] != "pass",
                    "replays_original_fusion_tokens": trace["tokens"] == a[key]["tokens"],
                    **rankings[key][arm],
                }
            rows.append({"id": key, "first_token": len(fork["code"]), "arms": evidence})
    write_json(path, {"protocol_sha256": sha(LOCK), "split": split, "rows": rows})
    print(split, len(rows), {arm: sum(row["arms"][arm]["rescued"] for row in rows) for arm in ARMS}, flush=True)


def score():
    protocol()
    rows = []
    for split in SPLITS:
        run = trial.previous.read(REPORT / f"{split}.json")
        verify(LOCK, run["protocol_sha256"])
        if run["split"] != split:
            raise ValueError("Replay split identity changed")
        rows += run["rows"]
    if len(rows) != len({row["id"] for row in rows}):
        raise ValueError("Repeated replay observations")
    matched = np.array([[row["arms"][arm]["rescued"] for row in rows] for arm in ARMS], dtype=float)
    _, draws = bootstrap({"code": matched}, 10_000, 20261219)
    comparisons = {
        arm: {"gained": int((matched[1] > matched[i]).sum()), "lost": int((matched[1] < matched[i]).sum()),
              "difference_pp": float(100 * (matched[1] - matched[i]).mean()),
              "ci95_pp": np.quantile(draws["code"][1] - draws["code"][i], [0.025, 0.975]).tolist()}
        for i, arm in enumerate(ARMS) if arm != "code"
    }
    artifact = {
        "protocol_sha256": sha(LOCK), "split_sha256": {split: sha(REPORT / f"{split}.json") for split in SPLITS},
        "n": len(rows), "rescues": dict(zip(ARMS, matched.sum(axis=1).astype(int).tolist(), strict=True)),
        "code_vs": comparisons,
    }
    write_json(REPORT / "scores.json", artifact)
    print(artifact, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="stage", required=True)
    actions.add_parser("freeze")
    run = actions.add_parser("replay")
    run.add_argument("split", choices=SPLITS)
    run.add_argument("device")
    actions.add_parser("score")
    args = parser.parse_args()
    if args.stage == "freeze":
        protocol()
    elif args.stage == "replay":
        replay(args.split, args.device)
    else:
        score()
