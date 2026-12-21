"""Measure depth bands of teacher down projections at exact live branch states."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_last_ffn_branch_states as forks
from scripts import audit_olmo31_math_code_branch_rescue as math
from scripts.ifeval_run import sha, verify, write_json

REPORT = forks.REPORT.parent / "native_fork_down_bands"
LOCK = REPORT / "protocol.json"
BANDS = {
    "01-08": tuple(range(8)), "09-16": tuple(range(8, 16)),
    "17-24": tuple(range(16, 24)), "25-32": tuple(range(24, 32)),
    "all": tuple(range(32)),
}
DONORS = ("code", "math")
read = forks.read


def freeze():
    p = forks.trial.checked()
    scope = forks.freeze()
    if LOCK.exists():
        lock = read(LOCK)
        for name, digest in lock["sources"].items():
            verify(Path(name), digest)
        return p, lock
    models = {"code": forks.trial.spec(p, "code"), "math": math.checked()["model"]}
    cases = {}
    for split in forks.SPLITS:
        known = scope["schedule"][split]
        controls = sorted((r for r in known if r["family"] == "code_guard"), key=lambda r: (r["id"], r["position"]))
        positions = [r for r in known if "target" in r]
        cases[split] = positions + controls[:4]
    if sum(sum("target" in r for r in rows) for rows in cases.values()) != 10:
        raise ValueError("The original causally supported fork inventory changed")
    sources = (Path(__file__), Path(forks.__file__), forks.LOCK, forks.trial.LOCK, native.LOCK,
               math.LOCK, Path("src/drydistill/olmo_decode.py"),
               *(Path(v["path"]) / "config.json" for v in models.values()))
    lock = {
        "sources": {str(path): sha(path) for path in sources}, "donor_models": models,
        "bands_one_based": {name: [i + 1 for i in indices] for name, indices in BANDS.items()},
        "positions": cases,
        "design": "Keep the exact fusion's original B12 native queue, token, cache slots, KV history, "
                  "CUDA graph and full physical parameters. At each registered incremental decision, "
                  "observe both teachers' complete down-projection tensors copied into each fixed depth "
                  "band or all 32 blocks. Recompute only this step in the existing graph with the original "
                  "weights everywhere else. Restore the original tensors and replay the same step, "
                  "requiring every full-vocabulary logit to reproduce across all batch rows. Each step writes "
                  "only the current KV position, preserving the shared past. Unchanged complete trajectories "
                  "must reproduce after all restorations. This is one-step conditional attribution, not a "
                  "generation score for a checkpoint with changed prompt or KV history.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    print("native down-band lock", sha(LOCK), {k: len(v) for k, v in cases.items()}, flush=True)
    return p, lock


def donor_weights(entry, device, targets):
    path = Path(entry["path"])
    for name, digest in entry["shards"].items():
        verify(path / name, digest)
    wanted = {f"model.layers.{i}.mlp.down_proj.weight": i for i in range(len(targets))}
    found = {}
    with ExitStack() as stack:
        shards = [stack.enter_context(safe_open(path / shard, framework="pt", device="cpu"))
                  for shard in entry["shards"]]
        for handle in shards:
            for key in wanted.keys() & set(handle.keys()):
                layer = wanted[key]
                weight = handle.get_tensor(key)
                if layer in found or weight.shape != targets[layer].shape or weight.dtype != torch.bfloat16:
                    raise ValueError(f"Incorrect donor physical tensor {key}")
                found[layer] = weight.to(device)
    if set(found) != set(range(len(targets))):
        raise ValueError("Incomplete teacher down tensor inventory")
    return tuple(found[i] for i in range(len(targets)))


def readout(logits, row, original_token, original_logits):
    target = row.get("target")
    winner = int(logits.argmax())
    change = logits.float() - original_logits.float()
    receipt = {
        "top1": winner, "original_token_logit": float(logits[original_token]),
        "vocab_delta_rms": float(change.square().mean().sqrt()),
        "max_abs_vocab_delta": float(change.abs().amax()),
    }
    if target is not None:
        receipt |= {
            "target_logit": float(logits[target]),
            "target_minus_original": float(logits[target]) - float(logits[original_token]),
            "target_rank": int((logits > logits[target]).sum()) + 1,
        }
    return receipt


@torch.inference_mode()
def run(splits, device):
    p, lock = freeze()
    tok = Tokenizer.from_file(p["tokenizer"])
    model = forks.trial.model_for(p, "fusion", device)
    weight = tuple(layer.mlp.down_proj.weight for layer in model.model.layers)
    anchor = tuple(w.detach().clone() for w in weight)
    donor = {role: donor_weights(lock["donor_models"][role], device, weight) for role in DONORS}
    weights_dose = {role: [float((base.float() - arm.float()).square().sum())
                           for base, arm in zip(anchor, matrices, strict=True)]
                    for role, matrices in donor.items()}

    def write_band(values, band):
        for i in band:
            weight[i].copy_(values[i])

    for split in splits:
        destination = REPORT / f"{split}.json"
        if destination.exists():
            verify(LOCK, read(destination)["protocol_sha256"])
            continue
        if split == "extension":
            items = forks.extension.entries(forks.extension.freeze(), tok)
        else:
            items = forks.trial.items(p, split, tok)
        baseline, raw = forks.baseline(split)
        source = {row["id"]: row for row in baseline}
        keys = {tuple(ids): (row["id"], len(ids)) for row, ids, _ in items}
        requested = defaultdict(dict)
        for row in lock["positions"][split]:
            requested[row["id"]][row["position"]] = row
        active, observations, decoded = {}, {}, []
        with decoder_layer_rope():
            decoder, graph = native.graph_decoder(model, p)
            prefill, step = decoder.prefill, decoder.step

            def track(seq, slots):
                for slot, ids in zip(slots, seq, strict=True):
                    active[slot] = keys[tuple(ids)]
                return prefill(seq, slots)

            def intervene(tokens, lengths):
                choices = step(tokens, lengths)
                hits = []
                for slot, (uid, size) in active.items():
                    index = lengths[slot] - size + 1
                    if index in requested[uid] and (uid, index) not in observations:
                        hits.append((slot, uid, index, requested[uid][index]))
                if not hits:
                    return choices
                original = graph["logits"].clone()
                results = {}
                for slot, uid, pos, row in hits:
                    actual = choices[slot]
                    if actual != source[uid]["tokens"][pos] or actual != int(original[slot].argmax()):
                        raise ValueError("The archived native decision was not reproduced at the intervention slot")
                    results[uid, pos] = row | {"slot": slot, "original_token": actual,
                                              "anchor": readout(original[slot], row, actual, original[slot]),
                                              "donors": {}}
                for role in DONORS:
                    for name, band in BANDS.items():
                        write_band(donor[role], band)
                        try:
                            step(tokens, lengths)
                            for slot, uid, pos, row in hits:
                                row_observation = results[uid, pos]
                                row_observation["donors"].setdefault(role, {})[name] = readout(
                                    graph["logits"][slot], row, choices[slot], original[slot]
                                )
                        finally:
                            write_band(anchor, band)
                restored = step(tokens, lengths)
                if restored != choices or not torch.equal(original, graph["logits"]):
                    raise ValueError("The live queue was not restored bitwise after counterfactual steps")
                observations.update(results)
                print(split, "same-state and restored", [(uid, pos) for _, uid, pos, _ in hits], flush=True)
                return choices

            witness = forks.trial.previous.WitnessTokenizer(tok)
            with patch.object(decoder, "prefill", track), patch.object(decoder, "step", intervene):
                for case, text, _, finish in decoder.generate(items, p["stops"], witness, lambda *_: False):
                    decoded.append({"id": case["id"], "tokens": list(witness.ids), "finish": finish,
                                    "verdict": forks.trial.previous.verdict(case, text)})
                    if len(decoded) % 48 == 0:
                        print(split, len(decoded), len(items), flush=True)
        if decoded != baseline or set(observations) != {(r["id"], r["position"]) for r in lock["positions"][split]}:
            raise ValueError("Restored complete native trajectory or position coverage disagrees")
        proof = {"protocol_sha256": sha(LOCK), "anchor_raw_sha256": sha(raw), "split": split,
                 "restored_native_rows": len(decoded), "per_layer_full_donor_bf16_square_dose": weights_dose,
                 "rows": list(observations.values())}
        write_json(destination, proof)
        print(split, "sealed", sha(destination), flush=True)
        del decoder


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("freeze")
    worker = commands.add_parser("run")
    worker.add_argument("device")
    worker.add_argument("splits", choices=forks.SPLITS, nargs="+")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.splits, args.device)
