"""Capture exact SwiGLU key states and the two RMS inputs at verified teacher forks."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_math_rescue_native_states as math_native
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import eval_olmo31_fusion_branch_transport_extension as extension
from scripts.ifeval_run import sha, verify, write_json

REPORT = trial.REPORT / "last_ffn_native_states"
LOCK = REPORT / "protocol.json"
WORK = trial.WORK / "last_ffn_native_states"
MATH_EXT = extension.REPORT / "math_teacher_rescue/support.json"
SPLITS = ("seed", "fit", "extension")
read = trial.previous.read


def branch_rows(split):
    if split == "extension":
        records = []
        for family, path, target in (("code", extension.SUPPORT, "code_token"), ("math", MATH_EXT, "math_token")):
            body = read(path)
            for row in body["rows"]:
                if row["strict_supported"] and row["zero_based_native_position"] > 0:
                    records.append((row["id"], row["zero_based_native_position"],
                                    row["fusion_token"], row[target], family))
        return records
    sources = [("code", read(native.REPORT / f"{split}.json")["recorded"])]
    if split == "fit":
        sources.append(("math", read(math_native.OUT)["records"]))
    return [(row["id"], row["zero_based_emitted_position"], row["archived_fusion_token"],
             row["archived_code_token"], family) for family, rows in sources for row in rows]


def baseline(split):
    path = extension.log_path("fusion") if split == "extension" else trial.log_path(split, "fusion")
    return read(path)["rows"], path


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for filename, digest in plan["files"].items():
            verify(Path(filename), digest)
        return plan
    trial.checked()
    extension.freeze()
    paths = [
        Path(__file__), Path(native.__file__), trial.LOCK, native.LOCK, math_native.LOCK, math_native.OUT,
        extension.LOCK, extension.SUPPORT, MATH_EXT, MATH_EXT.parent / "protocol.json",
        *(native.REPORT / f"{split}.json" for split in native.SPLITS),
        *(trial.split_lock(split) for split in native.SPLITS),
    ]
    schedule = {}
    for split in SPLITS:
        rows, path = baseline(split)
        paths.append(path)
        by_id = {row["id"]: row for row in rows}
        observations = []
        for name, pos, current, target, family in branch_rows(split):
            if by_id[name]["tokens"][pos] != current:
                raise ValueError("The native branch point changed")
            observations.append({"id": name, "position": pos, "old": current, "target": target, "family": family})
            if pos > 1:
                observations.append({"id": name, "position": pos - 1, "family": "prefix_guard"})
        ordinary = sorted((row for row in rows if row["verdict"] == "pass" and len(row["tokens"]) >= 2),
                          key=lambda row: sha256(f"last-ffn-state-v1/{row['id']}".encode()).digest())[:24]
        for row in ordinary:
            for pos in {1, min(16, len(row["tokens"]) - 1)}:
                observations.append({"id": row["id"], "position": pos, "family": "code_guard"})
        current = {(row["id"], row["position"]): row for row in observations}
        if len(current) != len(observations):
            raise ValueError("A requested activation is not uniquely registered")
        schedule[split] = observations
    plan = {"files": {str(path): sha(path) for path in sorted(set(paths))}, "schedule": schedule,
            "design": "Capture original native last SwiGLU down-projector input and output plus pre-final-RMS "
                      "feature at witnessed training-only teacher forks. Include preceding original trajectory "
                      "states and the hashed ordinary-pass controls at steps 1 and ≤16, using no heldout data. "
                      "Check original full output and execution before admitting any activation. Evaluate a local "
                      "float32 directional derivative through the two actual RMS transforms."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def linearized_margin(row, feature, layer, final, readout):
    def rms(vector, gain, eps):
        return vector * torch.rsqrt(vector.square().mean() + eps) * gain

    def pullback(cotangent, vector, gain, eps):
        value = cotangent * gain
        inv = torch.rsqrt(vector.square().mean() + eps)
        return inv * value - vector * (value * vector).mean() * inv.pow(3)

    d, x = (feature[key].float() for key in ("down", "before_final"))
    post = layer.post_feedforward_layernorm
    a, b = post.weight.detach().cpu().float(), final.weight.detach().cpu().float()
    eps_a, eps_b = post.variance_epsilon, final.variance_epsilon
    target = readout[row["target"]].float() - readout[row["old"]].float()
    gradient = pullback(pullback(target, x, b, eps_b), d, a, eps_a)
    direction = gradient / gradient.norm().clamp_min(1e-20) * d.norm() * 0.001
    changed_x = x - rms(d, a, eps_a) + rms(d + direction, a, eps_a)
    realized = float((target * (rms(changed_x, b, eps_b) - rms(x, b, eps_b))).sum())
    expected = float(gradient @ direction)
    return {"directional_derivative": expected, "float32_finite_change": realized,
            "relative_error": abs(realized - expected) / max(abs(realized), 1e-20),
            "ffn_key_norm": float(feature["key"].float().norm()), "down_norm": float(d.norm()),
            "bf16_prestate_margin": float(feature["logits"][row["old"]]) - float(feature["logits"][row["target"]])}


@torch.inference_mode()
def run(split, device):
    audit, p = freeze(), trial.checked()
    result = REPORT / f"{split}.json"
    if result.exists():
        raise FileExistsError(result)
    tokenizer = Tokenizer.from_file(p["tokenizer"])
    items = extension.entries(extension.freeze(), tokenizer) if split == "extension" else trial.items(p, split, tokenizer)
    prompts = {tuple(seq): (case["id"], len(seq)) for case, seq, _ in items}
    if len(prompts) != len(items):
        raise ValueError("Native prompt identifiers are ambiguous")
    expected, _ = baseline(split)
    requested = defaultdict(dict)
    for row in audit["schedule"][split]:
        requested[row["id"]][row["position"]] = row
    model = trial.model_for(p, "fusion", device)
    layer, final = model.model.layers[-1], model.model.norm
    buffers = {}
    hooks = (
        layer.mlp.down_proj.register_forward_pre_hook(lambda _m, args: buffers.__setitem__("key", args[0])),
        layer.mlp.down_proj.register_forward_hook(lambda _m, _x, y: buffers.__setitem__("down", y)),
        final.register_forward_pre_hook(lambda _m, args: buffers.__setitem__("before_final", args[0])),
    )
    with decoder_layer_rope():
        try:
            decoder, output = native.graph_decoder(model, p)
        finally:
            for hook in hooks:
                hook.remove()
        active, observations, replay = {}, {}, []
        prefill, step = decoder.prefill, decoder.step

        def identify(sequences, slots):
            for i, tokens in zip(slots, sequences, strict=True):
                active[i] = prompts[tuple(tokens)]
            return prefill(sequences, slots)

        def trace(tokens, positions):
            choices = step(tokens, positions)
            for slot, (name, prompt_length) in active.items():
                index = positions[slot] - prompt_length + 1
                if index not in requested[name]:
                    continue
                key = (name, index)
                if key in observations or positions[slot] <= 0:
                    continue
                observation = requested[name][index]
                if "old" in observation and choices[slot] != observation["old"]:
                    raise ValueError("The saved native position emitted a different token")
                vectors = {kind: item[slot].reshape(-1).cpu().clone() for kind, item in buffers.items()}
                vectors["head"] = output["input"][slot].reshape(-1).cpu().clone()
                vectors["logits"] = output["logits"][slot].reshape(-1).cpu().clone()
                observations[key] = vectors
            return choices

        witness = trial.previous.WitnessTokenizer(tokenizer)
        with patch.object(decoder, "prefill", identify), patch.object(decoder, "step", trace):
            for case, text, _, finish in decoder.generate(items, p["stops"], witness, lambda _r, _t: False):
                replay.append({"id": case["id"], "tokens": list(witness.ids), "finish": finish,
                               "verdict": trial.previous.verdict(case, text)})
                if len(replay) % 32 == 0:
                    print(split, "last FFN replay", len(replay), len(items), flush=True)
    if replay != expected or len(observations) != len(audit["schedule"][split]):
        raise ValueError("The exact original replay or capture schedule did not reproduce")
    row_ids = sorted({row[field] for entries in requested.values() for row in entries.values()
                      if "target" in row for field in ("old", "target")})
    selected = model.lm_head.weight[row_ids].detach().cpu()
    weight = dict(zip(row_ids, selected, strict=True))
    data, witness = {}, []
    for (name, pos), feature in observations.items():
        tag = f"{name}.{pos}"
        meta = requested[name][pos]
        for field, value in feature.items():
            if field != "logits" or "target" in meta:
                data[f"{tag}.{field}"] = value
        if "target" in meta:
            witness.append(meta | linearized_margin(meta, feature, layer, final, weight))
    path = WORK / f"{split}.safetensors"
    save_file(data, path)
    report = {"protocol_sha256": sha(LOCK), "native_rows_exact": len(replay), "activation_file": str(path),
              "activation_sha256": sha(path), "positions": len(observations), "branches": witness,
              "sizes": {key: list(value.shape) for key, value in next(iter(observations.values())).items()}}
    write_json(result, report)
    print(split, report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    process = stages.add_parser("run")
    process.add_argument("split", choices=SPLITS)
    process.add_argument("device")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args.split, args.device)
