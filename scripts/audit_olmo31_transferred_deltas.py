"""Measure how much of the frozen teacher-fusion displacement the mask keeps."""

from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from drydistill.fusion_export import Weights
from scripts import transfer_olmo31_ffn128_topology as transfer
from scripts.ifeval_run import sha, write_json
from scripts.math_code_readiness import read_json


def square_sum(values):
    return float(values.square().sum(dtype=torch.float64))


@torch.inference_mode()
def run():
    plan = transfer.freeze()
    paths = [transfer.SOURCE[role] for role in ("code31", "fused31")]
    diff_names = read_json(transfer.RECEIPTS["fused31"])["changed_tensors"]
    reference = read_json(transfer.REFERENCE)
    config = read_json(transfer.budget.ART / "ffn128/config.json")
    ff = {x["layer"]: x["removed"] for x in reference["ffn"]}
    readers = [Weights(folder) for folder in paths]
    report = {}
    with ExitStack() as stack:
        shards = {
            (source.path, shard): stack.enter_context(safe_open(source.path / shard, framework="pt", device="cpu"))
            for source in readers for shard in sorted(set(source.mapping.values()))
        }
        for key in diff_names:
            a, b = [shards[source.path, source.mapping[key]].get_tensor(key) for source in readers]
            layer, group, kind = key.split(".")[2:5]
            layer = int(layer)
            delta = b.float() - a.float()
            entry = {"layer": layer, "kind": kind, "square_energy": square_sum(delta), "fully_retained": True}
            if group == "self_attn" and kind in ("q_proj", "k_proj"):
                qk = kind[:1]
                config_key = transfer.PROJECTION_CONFIGS[qk]
                keep = config[config_key][layer]["keep"]
                entry["kept_square_energy"] = square_sum(delta[keep])
                norm = key.replace(f"{kind}.weight", f"{qk}_norm.weight")
                gains = shards[readers[0].path, readers[0].mapping[norm]].get_tensor(norm).float()
                gated = delta * gains[:, None]
                entry["gain_weighted_square_energy"] = square_sum(gated)
                entry["gain_weighted_kept_square_energy"] = square_sum(gated[keep])
                entry["fully_retained"] = False
            elif group == "mlp":
                drop = ff[layer]
                removed = delta[:, drop] if kind == "down_proj" else delta[drop]
                entry["kept_square_energy"] = entry["square_energy"] - square_sum(removed)
                entry["fully_retained"] = False
            else:
                entry["kept_square_energy"] = entry["square_energy"]
            report[key] = entry
    total = {}
    for key in sorted({x["kind"] for x in report.values()}):
        entries = [x for x in report.values() if x["kind"] == key]
        fields = ("square_energy", "kept_square_energy", "gain_weighted_square_energy", "gain_weighted_kept_square_energy")
        total[key] = {k: sum(x[k] for x in entries) for k in fields if all(k in x for x in entries)}
    result = {"source_protocol_sha256": sha(transfer.LOCK), "reference_mask_sha256": sha(transfer.REFERENCE),
              "script_sha256": sha(Path(__file__)), "by_projection": total, "by_tensor": report,
              "scope": "Weight displacement on exactly the frozen changed tensors. Gain-weighted Q/K is a "
                       "coordinate sensitivity proxy; it does not measure attention outputs or generation."}
    if not plan["expected_parameters"] or len(report) != 112:
        raise ValueError("The frozen mixture or topology does not match the expected source")
    write_json(transfer.REPORT / "geometry.json", result)
    print(total, flush=True)


if __name__ == "__main__":
    run()
