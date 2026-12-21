"""Test whether protecting earlier native SwiGLU keys makes persistent donor weights transfer."""

import argparse
from pathlib import Path

import torch

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fork_weight_history as history
from scripts import audit_olmo31_native_fork_down_bands as bands
from scripts.ifeval_run import sha, verify, write_json

REPORT = history.REPORT / "history_projected_down"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "result.json"
DEPTH = "25-32"
PROMPT_KEYS = 12
PRECEDING_KEYS = 8
read = history.read


def freeze():
    p, _ = history.freeze()
    if LOCK.exists():
        lock = read(LOCK)
        for name, digest in lock["sources"].items():
            verify(Path(name), digest)
        return p, lock
    paths = (Path(__file__), Path(history.__file__), history.LOCK, history.OUT)
    lock = {
        "sources": {str(path): sha(path) for path in paths},
        "depth": DEPTH, "prompt_keys_per_fitting_case": PROMPT_KEYS,
        "preceding_generated_keys_per_fitting_case": PRECEDING_KEYS,
        "design": "Leave the entire measured trajectory out of the protection fit. Use original native "
                  "SwiGLU keys from the other cases of the same donor family, 12 positions from the "
                  "prompt and at most eight generated tokens before each fork. Right-project the donor "
                  "down delta away from the span of those earlier states. Compare actual BF16 tensors "
                  "with a scalar-dose-matched donor delta, under both current-only and persistent "
                  "interventions. No trajectory's current target, answer or token count selects dose.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    return p, lock


@torch.inference_mode()
def keys(model, plan, selected, layers):
    prompts, sequences = [data[1] for _, data in selected], [data[2] for _, data in selected]
    batch, n = plan["batch"], len(selected)
    captured = {}
    handles = [
        model.model.layers[i].mlp.down_proj.register_forward_pre_hook(
            lambda _m, inputs, i=i: captured.__setitem__(i, inputs[0])
        )
        for i in layers
    ]
    with decoder_layer_rope():
        try:
            decoder, graph = bands.native.graph_decoder(model, plan)
        finally:
            for handle in handles:
                handle.remove()
        step_states, prompt_states = dict(captured), {}
        prefill_hooks = [
            model.model.layers[i].mlp.down_proj.register_forward_pre_hook(
                lambda _m, inputs, i=i: prompt_states.__setitem__(i, inputs[0])
            )
            for i in layers
        ]
        try:
            decoder.prefill(prompts, list(range(n)))
        finally:
            for handle in prefill_hooks:
                handle.remove()
        protected = {}
        for j, (uid, data) in enumerate(selected):
            indexes = torch.linspace(0, len(data[1]) - 1, PROMPT_KEYS, device=model.device).long().unique()
            protected[uid] = {i: [prompt_states[i][j, indexes].clone()] for i in layers}
        del prompt_states
        targets = {}
        for turn in range(max(map(len, sequences))):
            ids = [seq[turn] if turn < len(seq) else 0 for seq in sequences] + [0] * (batch - n)
            lengths = [len(prompts[j]) + turn if turn < len(seq) else 0
                       for j, seq in enumerate(sequences)] + [0] * (batch - n)
            decoder.step(ids, lengths)
            for j, (uid, data) in enumerate(selected):
                last = len(sequences[j]) - 1
                if turn == last:
                    if not torch.equal(graph["logits"][j].cpu(), data[3]):
                        raise ValueError("History key capture did not reconstruct the original target logits")
                    targets[uid] = {i: step_states[i][j, -1].clone() for i in layers}
                if max(0, last - PRECEDING_KEYS) <= turn < last:
                    for i in layers:
                        protected[uid][i].append(step_states[i][j, -1:].clone())
    if targets.keys() != protected.keys():
        raise ValueError("Missing current or earlier keys")
    return {uid: {i: torch.cat(rows) for i, rows in v.items()} for uid, v in protected.items()}, targets


def orthonormal_rows(rows):
    x = rows.double()
    spectrum, vectors = torch.linalg.eigh(x @ x.T)
    keep = spectrum > spectrum.max() * 1e-8
    frame = ((vectors[:, keep] / spectrum[keep].sqrt()).T @ x).float()
    return frame


def at_matched_dose(original, raw_delta, dose):
    lo, hi = 0., 2.
    best = None
    for _ in range(17):
        m = (lo + hi) / 2.
        deck = (original + m * raw_delta).bfloat16()
        observed = float((deck.float() - original).square().sum())
        if best is None or abs(observed - dose) < abs(best[1] - dose):
            best = deck, observed, m
        if observed >= dose:
            hi = m
        else:
            lo = m
    if abs(best[1] / dose - 1.) > .002:
        raise ValueError("Preregistered physical BF16 dose was not matched")
    return best


@torch.inference_mode()
def fold(base, donor, training, own_history, current):
    original = base.float()
    raw = donor.float() - original
    frame = orthonormal_rows(training)
    proposed = (original + raw - (raw @ frame.T) @ frame).bfloat16()
    delta = proposed.float() - original
    dose = float(delta.square().sum())
    baseline, other_dose, alpha = at_matched_dose(original, raw, dose)
    uniform_delta = baseline.float() - original
    training32, own32, key = training.float(), own_history.float(), current.float()
    raw_history = (own32 @ raw.T)
    raw_current = (raw @ key)
    receipt = {
        "rank": len(frame), "controls": len(training), "held_history_positions": len(own_history),
        "held_current_key_remaining_energy": float(1. - (frame @ key).square().sum() / key.square().sum()),
        "bf16_proposed_dose": dose, "bf16_scale_control_dose": other_dose, "control_scalar": alpha,
        "training_relative_history_energy": float((training32 @ delta.T).square().sum() /
                                                  (training32 @ raw.T).square().sum()),
        "held_history_relative_energy": float((own32 @ delta.T).square().sum() / raw_history.square().sum()),
        "held_history_control_relative_energy": float((own32 @ uniform_delta.T).square().sum() /
                                                      raw_history.square().sum()),
        "held_current_relative_donor_projection": float(((delta @ key) @ raw_current) / raw_current.square().sum()),
    }
    return proposed, baseline, receipt


@torch.inference_mode()
def run(device):
    p, lock = freeze()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    torch.set_float32_matmul_precision("highest")
    corpus = history.cases(p, read(history.LOCK))
    _, plan = bands.freeze()
    model = bands.forks.trial.model_for(p, "fusion", device)
    live = tuple(layer.mlp.down_proj.weight for layer in model.model.layers)
    active = bands.BANDS[lock["depth"]]
    original = {i: live[i].detach().clone() for i in active}
    rows, stats = [], {}
    for role in bands.DONORS:
        donor = bands.donor_weights(plan["donor_models"][role], device, live)
        selected = [(c[0]["id"], c) for c in corpus if c[0]["family"] == role]
        preceding, current = keys(model, p, selected, active)
        for uid, data in selected:
            proposed, control, levels = {}, {}, []
            for i in active:
                fitting = torch.cat([by_layer[i] for other, by_layer in preceding.items() if other != uid])
                proposed[i], control[i], result = fold(original[i], donor[i], fitting, preceding[uid][i], current[uid][i])
                levels.append({"layer": i + 1, **result})
            stats[uid] = levels
            for role_name, weights in (("protected", proposed), ("dose_control", control)):
                def set_weights(changed):
                    for i in active:
                        live[i].copy_(weights[i] if changed else original[i])

                observed = history.replay(model, p, selected, set_weights)
                r = history.result_for(data[0] | {"family": role, "arm": role_name},
                                       observed[uid], data[3])
                if not r["reconstructed_matches_native_bitwise"]:
                    raise ValueError("The recovered anchor is not the original live trajectory")
                rows.append(r)
            print("left out entire history", role, uid, flush=True)
        del donor
    proof = {
        "protocol_sha256": sha(LOCK), "rows": rows, "per_layer_response": stats,
        "target_first": {
            name: {arm: sum(r["arms"][arm]["top1"] == r["target"] for r in rows if r["arm"] == name)
                   for arm in ("anchor", "history", "current", "both")}
            for name in ("protected", "dose_control")
        },
    }
    write_json(OUT, proof)
    print(proof["target_first"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="action", required=True)
    stages.add_parser("freeze")
    stages.add_parser("run").add_argument("device")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.device)
