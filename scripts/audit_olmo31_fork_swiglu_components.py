"""Separate gate/up and down effects on the same cached SwiGLU fork."""

import argparse
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import torch
from safetensors import safe_open

from scripts import audit_olmo31_fork_weight_history as history
from scripts import audit_olmo31_native_fork_down_bands as bands
from scripts.ifeval_run import sha, verify, write_json

REPORT = history.REPORT / "swiglu_components"
LOCK = REPORT / "protocol.json"
OUT = REPORT / "result.json"
PARTS = {"gate_up": ("gate_proj", "up_proj"), "all_ffn": ("gate_proj", "up_proj", "down_proj")}
read = history.read


def freeze():
    p, old = history.freeze()
    if LOCK.exists():
        proof = read(LOCK)
        for name, digest in proof["sources"].items():
            verify(Path(name), digest)
        return p, proof
    sources = (Path(__file__), Path(history.__file__), history.LOCK, history.OUT)
    proof = {
        "sources": {str(path): sha(path) for path in sources},
        "depths": old["depths"], "parts": PARTS,
        "design": "Use the frozen forced prefix, donors, early/late bands and two history × current "
                  "interventions from the down-only study. Add fused gate and up projections as one input-side "
                  "intervention, and all three physical SwiGLU projections as a second intervention. "
                  "Neither group changes any tensor shape, the down-only run remains a comparator, "
                  "and current anchor logits must exactly reproduce the original native trace.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, proof)
    return p, proof


def values(spec, device, wanted):
    root = Path(spec["path"])
    found = {}
    for shard, digest in spec["shards"].items():
        verify(root / shard, digest)
    with ExitStack() as stack:
        for shard in spec["shards"]:
            h = stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
            for key in wanted.keys() & set(h.keys()):
                t = h.get_tensor(key)
                if key in found or t.shape != wanted[key].shape or t.dtype != torch.bfloat16:
                    raise ValueError(f"Wrong source checkpoint tensor {key}")
                found[key] = t.to(device)
    if set(found) != set(wanted):
        raise ValueError("Missing frozen SwiGLU donor components")
    return found


@torch.inference_mode()
def run(device):
    p, lock = freeze()
    if OUT.exists():
        verify(LOCK, read(OUT)["protocol_sha256"])
        return
    cohort = history.cases(p, read(history.LOCK))
    _, bands_plan = bands.freeze()
    exact = read(history.OUT)
    verify(history.LOCK, exact["protocol_sha256"])
    down = {(r["id"], r["depth"]): r for r in exact["rows"]}
    model = bands.forks.trial.model_for(p, "fusion", device)
    layers = sorted({i for depth in lock["depths"] for i in bands.BANDS[depth]})
    keys = {(i, part): f"model.layers.{i}.mlp.{part}.weight"
            for i, part in product(layers, PARTS["all_ffn"])}
    live = {key: getattr(model.model.layers[i].mlp, part).weight for (i, part), key in keys.items()}
    stock = {key: tensor.detach().clone() for key, tensor in live.items()}
    result = []
    for role in bands.DONORS:
        source = values(bands_plan["donor_models"][role], device, live)
        selected = [(x[0]["id"], x) for x in cohort if x[0]["family"] == role]
        for depth in lock["depths"]:
            for part, members in PARTS.items():
                subset = [keys[i, name] for i, name in product(bands.BANDS[depth], members)]

                def apply(changed):
                    bank = source if changed else stock
                    for key in subset:
                        live[key].copy_(bank[key])

                current = history.replay(model, p, selected, apply)
                for uid, item in selected:
                    entry = history.result_for(item[0] | {"depth": depth, "component": part}, current[uid], item[3])
                    if not entry["reconstructed_matches_native_bitwise"]:
                        raise ValueError("The common-input control does not match the exact prior fork")
                    result.append(entry)
                print("restored native anchors", role, depth, part, len(selected), flush=True)
        del source
    lookup = {(r["id"], r["depth"], r["component"]): r for r in result}
    interactions, totals = [], {}
    for depth in lock["depths"]:
        totals[depth] = {}
        for role in bands.DONORS:
            rows = [row for row in down.values() if row["depth"] == depth and row["family"] == role]
            totals[depth][role] = {}
            for component in ("down", *PARTS):
                observations = rows if component == "down" else [lookup[r["id"], depth, component] for r in rows]
                totals[depth][role][component] = {
                    arm: sum(r["arms"][arm]["top1"] == r["target"] for r in observations)
                    for arm in ("current", "history", "both")
                }
            for reference in rows:
                uid = reference["id"]
                gate, whole = (lookup[uid, depth, part] for part in PARTS)
                value = {arm: whole["arms"][arm]["target_minus_original"] -
                         gate["arms"][arm]["target_minus_original"] -
                         reference["arms"][arm]["target_minus_original"] +
                         reference["arms"]["anchor"]["target_minus_original"]
                         for arm in ("current", "history", "both")}
                interactions.append({"id": uid, "depth": depth, "family": role, "ffn_factor_interaction": value})
    receipt = {"protocol_sha256": sha(LOCK), "top1": totals, "component_interactions": interactions, "rows": result}
    write_json(OUT, receipt)
    print(totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("freeze")
    commands.add_parser("run").add_argument("device")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.device)
