"""Export one equal-size merge by protecting observed math and code history states."""

import argparse
from pathlib import Path
from time import monotonic

import torch
from safetensors import safe_open

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_history_projected_down as fitter
from scripts import eval_olmo31_answer_boundary as math
from scripts.ifeval_run import sha, verify, write_json
from scripts.query_layered_frontier import write_student

REPORT = fitter.bands.REPORT / "common_history_merge"
WORK = fitter.bands.forks.WORK / "common_history_merge"
LOCK = REPORT / "construction_protocol.json"
EXPORT = REPORT / "checkpoints.json"
ROLES = ("history_preserving", "dose_control")
LAYERS = fitter.bands.BANDS["25-32"]
MATH_COUNT, MATH_STATES = 12, 20
read = fitter.read


def freeze():
    p, _ = fitter.freeze()
    if LOCK.exists():
        lock = read(LOCK)
        for name, digest in lock["sources"].items():
            verify(Path(name), digest)
        return p, lock
    refs = math.freeze()
    outcomes = {r["id"]: r for r in math.records(refs, "fusion", "fit")}
    eligible = sorted((item for item in refs["splits"]["fit"] if outcomes[item["id"]]["strict"]),
                      key=lambda row: row["id"])
    if len(eligible) < MATH_COUNT:
        raise ValueError("Not enough existing math training rollouts with numeric correctness and EOS")
    source_files = (
        Path(__file__), Path(fitter.__file__), fitter.LOCK, fitter.OUT,
        fitter.history.LOCK, fitter.bands.LOCK, math.LOCK, math.run_path("fusion", "fit"),
        Path("src/drydistill/olmo_decode.py"),
    )
    lock = {
        "sources": {str(path): sha(path) for path in source_files},
        "layers_one_based": [i + 1 for i in LAYERS],
        "guard_math": [item | {"continuation": outcomes[item["id"]]["tokens"]} for item in eligible[:MATH_COUNT]],
        "readout": "Keep the fixed Code/Math fusion as anchor. Use the complete Code down delta in the last "
                   "8 blocks. Right-project against earlier native fork keys from all 10 training forks and "
                   "uniform native keys from 12 correct naturally ended fusion mathematics training rollouts. "
                   "Do not fit against the current target or use BF16 feedback. Only the down parameters "
                   "change. Export a scalar Code-delta control separately matched to actual BF16 dose per "
                   "matrix. No validation or diagnostic score chooses coefficients, cases or layers.",
        "budget": {"additional_teacher_rollouts": 0, "new_optimizer_steps": 0,
                   "math_states_per_case": MATH_STATES, "assumed_physical_parameters": fitter.bands.forks.trial.PARAMETERS},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    return p, lock


def math_keys(model, p, rows):
    sequences = [r["input"] + r["continuation"] for r in rows]
    indexes = [torch.linspace(0, len(seq) - 1, MATH_STATES, device=model.device).long() for seq in sequences]
    features = {}
    with decoder_layer_rope():
        decoder = Decoder(model, batch=p["batch"], context=p["context"], graph=False)
        def gather(layer):
            def select(_module, args):
                values = args[0]
                features[layer] = torch.cat([values[j, idx] for j, idx in enumerate(indexes)])
            return select
        hooks = [model.model.layers[i].mlp.down_proj.register_forward_pre_hook(gather(i)) for i in LAYERS]
        try:
            decoder.prefill(sequences, list(range(len(sequences))))
        finally:
            for hook in hooks:
                hook.remove()
    if any(len(x) != len(rows) * MATH_STATES or x.dtype != torch.bfloat16 for x in features.values()):
        raise ValueError("Unexpected mathematics state coverage or precision")
    return features


@torch.inference_mode()
def build(device):
    p, lock = freeze()
    if EXPORT.exists():
        verify(LOCK, read(EXPORT)["protocol_sha256"])
        return
    torch.set_float32_matmul_precision("highest")
    start = monotonic()
    paths = fitter.history.cases(p, read(fitter.history.LOCK))
    selected = [(data[0]["id"], data) for data in paths]
    model = fitter.bands.forks.trial.model_for(p, "fusion", device)
    history_vectors = {}
    for family in fitter.bands.DONORS:
        rows = [(uid, data) for uid, data in selected if data[0]["family"] == family]
        group, _ = fitter.keys(model, p, rows, LAYERS)
        history_vectors.update(group)
    math_vectors = math_keys(model, p, lock["guard_math"])
    print("captured native history and math states", len(selected), len(lock["guard_math"]), flush=True)
    weights = tuple(layer.mlp.down_proj.weight for layer in model.model.layers)
    _, bands_plan = fitter.bands.freeze()
    code = fitter.bands.donor_weights(bands_plan["donor_models"]["code"], device, weights)
    update = {role: {} for role in ROLES}
    details = []
    for layer in LAYERS:
        inputs = torch.cat([vectors[layer] for vectors in history_vectors.values()] + [math_vectors[layer]])
        frame = fitter.orthonormal_rows(inputs)
        parent = weights[layer].float()
        direction = code[layer].float() - parent
        proposed = (parent + direction - (direction @ frame.T) @ frame).bfloat16()
        actual = proposed.float() - parent
        dose = float(actual.square().sum())
        uniform, control_dose, scale = fitter.at_matched_dose(parent, direction, dose)
        key = f"model.layers.{layer}.mlp.down_proj.weight"
        update[ROLES[0]][key] = proposed.cpu()
        update[ROLES[1]][key] = uniform.cpu()
        weights32 = inputs.float()
        target = (weights32 @ direction.T).square().sum()
        details.append({"layer": layer + 1, "earlier_keys": len(inputs), "rank": len(frame),
                        "history_preserving_dose": dose, "dose_control": control_dose,
                        "control_scale": scale, "relative_protected_rms_sq": float(
                            (weights32 @ actual.T).square().sum() / target
                        ), "control_relative_protected_rms_sq": float(
                            (weights32 @ (uniform.float() - parent).T).square().sum() / target
                        )})
    anchor = Path(p["models"]["fusion"]["path"])
    with safe_open(anchor / "model.safetensors", framework="pt", device="cpu") as reader:
        stock = {name: reader.get_tensor(name) for name in reader.keys()}
    cfg = read(anchor / "config.json")
    total = sum(w.numel() for w in stock.values())
    if total != lock["budget"]["assumed_physical_parameters"]:
        raise ValueError("The source native parameter count changed")
    models = {}
    for role, replacement in update.items():
        location = WORK / role
        full = stock | replacement
        checkpoint = write_student(full, cfg, anchor, location)
        (location / "config.json").write_bytes((anchor / "config.json").read_bytes())
        with safe_open(location / "model.safetensors", framework="pt", device="cpu") as reader:
            if set(reader.keys()) != set(full) or any(not torch.equal(reader.get_tensor(name), expected)
                                                     for name, expected in full.items()):
                raise ValueError("Physical output reopened with different tensor values")
        models[role] = {"path": str(location), "shards": {"model.safetensors": checkpoint}, "parameters": total}
        print("exported and reopened", role, checkpoint, flush=True)
    receipt = {"protocol_sha256": sha(LOCK), "models": models, "layers": details,
               "math_reference_input_tokens": sum(len(r["input"]) + len(r["continuation"]) for r in lock["guard_math"]),
               "branch_reference_input_tokens": sum(len(data[1]) + len(data[2]) for _, data in selected),
               "actual_trainable_parameter_count": total, "activation_state_counts": {"math_per_layer": MATH_STATES * MATH_COUNT,
                                                                                            "code_contexts": len(selected)},
               "seconds": monotonic() - start}
    write_json(EXPORT, receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    actions.add_parser("freeze")
    actions.add_parser("build").add_argument("device")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        build(args.device)
