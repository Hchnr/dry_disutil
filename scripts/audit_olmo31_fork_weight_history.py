"""Cross teacher down weights during the cached prefix and at the decision itself."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_native_fork_down_bands as experiment
from scripts.ifeval_run import sha, verify, write_json

REPORT = experiment.REPORT / "history_factorial"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "result.json"
DEPTHS = ("01-08", "25-32")
read = experiment.read


def freeze():
    p, main = experiment.freeze()
    if LOCK.exists():
        lock = read(LOCK)
        for path, digest in lock["sources"].items():
            verify(Path(path), digest)
        return p, lock
    urls = (Path(__file__), experiment.LOCK, experiment.forks.LOCK)
    lock = {
        "sources": {str(path): sha(path) for path in urls},
        "depths": DEPTHS,
        "design": "Freeze the ten actual training fork token sequences. Force the identical prompt and "
                  "each preceding emitted token under both prefix histories. For the exact next-token "
                  "state, run both choices of current down weights using the same live cached history, "
                  "then restore and verify full-batch BF16 logits. The first/last 8 layers are fixed "
                  "before observing any depth result. Separately compare reconstructed anchor logits "
                  "with logits from the original generation schedule. Report both the exact-native "
                  "subset and all common-schedule forced-prefix measurements, including altered anchors.",
        "positions": {s: [row for row in rows if "target" in row] for s, rows in main["positions"].items()},
        "reference_captures_sha256": {
            split: sha(experiment.forks.REPORT / f"{split}.json") for split in experiment.forks.SPLITS
        },
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    return p, lock


def cases(p, lock):
    tok = Tokenizer.from_file(p["tokenizer"])
    cohorts = {}
    for split in experiment.forks.SPLITS:
        provenance = experiment.forks.REPORT / f"{split}.json"
        verify(provenance, lock["reference_captures_sha256"][split])
        raw = read(provenance)
        verify(experiment.forks.LOCK, raw["protocol_sha256"])
        capture = Path(raw["activation_file"])
        verify(capture, raw["activation_sha256"])
        if split == "extension":
            items = experiment.forks.extension.entries(experiment.forks.extension.freeze(), tok)
        else:
            items = experiment.forks.trial.items(p, split, tok)
        prompts = {case["id"]: ids for case, ids, _ in items}
        original = {r["id"]: r["tokens"] for r in experiment.forks.baseline(split)[0]}
        with safe_open(capture, framework="pt", device="cpu") as archive:
            for info in lock["positions"][split]:
                uid, pos = info["id"], info["position"]
                expected = archive.get_tensor(f"{uid}.{pos}.logits")
                if (pos <= 0 or original[uid][pos] != info["old"] or
                        int(expected.argmax()) != info["old"] or uid in cohorts):
                    raise ValueError("Wrong original physical branch state")
                cohorts[uid] = (info | {"split": split}, prompts[uid], original[uid][:pos], expected)
    return list(cohorts.values())


def result_for(row, arms, expected):
    anchor = arms["anchor"]
    diagnostic = {arm: experiment.readout(logits, row, row["old"], anchor) for arm, logits in arms.items()}
    effects = {name: value["target_minus_original"] for name, value in diagnostic.items()}
    return row | {
        "reconstructed_matches_native_bitwise": torch.equal(anchor, expected),
        "reconstructed_original_argmax_agrees": int(anchor.argmax()) == int(expected.argmax()),
        "reconstructed_relative_l2": float((anchor.float() - expected.float()).norm() / expected.float().norm()),
        "original_target_minus_original": float(expected[row["target"]]) - float(expected[row["old"]]),
        "arms": diagnostic, "history_main_effect": effects["history"] - effects["anchor"],
        "current_main_effect": effects["current"] - effects["anchor"],
        "interaction": effects["both"] - effects["history"] - effects["current"] + effects["anchor"],
    }


def replay(model, p, selections, set_weights):
    batch = p["batch"]
    collected = {uid: {} for uid, *_ in selections}
    n = len(selections)
    stems = [data[1] for _, data in selections]
    suffixes = [data[2] for _, data in selections]
    with decoder_layer_rope():
        decoder, trace = experiment.native.graph_decoder(model, p)
        for h in (False, True):
            set_weights(h)
            decoder.prefill(stems, list(range(n)))
            for j in range(max(map(len, suffixes))):
                ready = [i for i, suffix in enumerate(suffixes) if len(suffix) == j + 1]
                tokens = [suffix[j] if j < len(suffix) else 0 for suffix in suffixes] + [0] * (batch - n)
                lengths = [len(stems[i]) + j if j < len(suffix) else 0
                           for i, suffix in enumerate(suffixes)] + [0] * (batch - n)
                decoder.step(tokens, lengths)
                if not ready:
                    continue
                base = trace["logits"].clone()
                for i in ready:
                    collected[selections[i][0]]["both" if h else "anchor"] = base[i].cpu().clone()
                set_weights(not h)
                try:
                    decoder.step(tokens, lengths)
                    for i in ready:
                        collected[selections[i][0]]["history" if h else "current"] = trace["logits"][i].cpu().clone()
                finally:
                    set_weights(h)
                decoder.step(tokens, lengths)
                if not torch.equal(trace["logits"], base):
                    raise ValueError("Working history did not restore exact cached outputs on intervened step")
    set_weights(False)
    return collected


@torch.inference_mode()
def run(device):
    p, lock = freeze()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    cohort = cases(p, lock)
    if len(cohort) != 10:
        raise ValueError("Expected exactly ten frozen fork contexts")
    _, main = experiment.freeze()
    model = experiment.forks.trial.model_for(p, "fusion", device)
    keys = tuple(layer.mlp.down_proj.weight for layer in model.model.layers)
    original = tuple(w.detach().clone() for w in keys)
    rows = []
    for role in experiment.DONORS:
        source = experiment.donor_weights(main["donor_models"][role], device, keys)
        matching = [(item[0]["id"], item) for item in cohort if item[0]["family"] == role]
        if not matching:
            raise ValueError(f"No native cases for donor {role}")
        for depth in DEPTHS:
            layers = experiment.BANDS[depth]

            def set_weights(changed):
                source_bank = source if changed else original
                for i in layers:
                    keys[i].copy_(source_bank[i])

            observed = replay(model, p, matching, set_weights)
            rows.extend(result_for(item[0] | {"depth": depth}, observed[uid], item[3])
                        for uid, item in matching)
            print("replayed identical tokens in both histories", role, depth, len(matching), flush=True)
        del source
    summaries = {}
    for depth in DEPTHS:
        summaries[depth] = {
            "coverage_and_target_flips": {
                scope: {
                    "n": len(group),
                    "top1": {name: sum(r["arms"][name]["top1"] == r["target"] for r in group)
                             for name in ("anchor", "current", "history", "both")},
                }
                for scope, group in (
                    ("whole_replay", [r for r in rows if r["depth"] == depth]),
                    ("original_native_bitwise", [r for r in rows if r["depth"] == depth
                                                 and r["reconstructed_matches_native_bitwise"]]),
                )
            }
        }
    write_json(OUT, {"protocol_sha256": sha(LOCK), "rows": rows, "summaries": summaries})
    print(summaries, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    stages.add_parser("run").add_argument("device")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.device)
