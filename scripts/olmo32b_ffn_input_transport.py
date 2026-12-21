"""Remove shared gate/up input coordinates and fold a sparse reconstruction into their retained columns."""

import argparse
import fcntl
import hashlib
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_metric as base
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from drydistill.eval_data import read_jsonl

REPORT = base.REPORT / "ffn_input_transport_120"
OUT = base.OUT / "ffn_input_transport_120"
ROLES = ("direct_slice", "folded_transport")
PROJECTIONS = ("gate_proj", "up_proj")
PRESSURE = 94_371_840
POOL, NEIGHBORS, BLOCK, CAP = 320, 8, 16, 80
RIDGE = 0.02
PROBE_TOKENS = 384


def lock(devices, tokenizer):
    parent_path = base.REPORT / "protocol.json"
    books_path = base.REPORT / "pg19_training_context_fit_120" / "protocol.json"
    standalone = base.release.DEFAULT_PACKAGE / "standalone.json"
    train = Path("data/eval/wiki_train.jsonl")
    parent, books = base.release.read(parent_path), base.release.read(books_path)["training"]["books"]
    if base.sha256(train) != parent["calibration"]["corpus_sha256"]:
        raise ValueError("The pinned WikiText-2 training corpus changed")
    selected = {row["id"] for row in parent["calibration"]["documents"]}
    ordered = sorted(read_jsonl(train), key=lambda r: hashlib.sha256(
        ("drydistill/olmo32b/ffn_input_transport/probe/" + r["id"]).encode()).digest())
    probes = []
    for row in ordered:
        if row["id"] in selected:
            continue
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if len(ids) >= 2 * PROBE_TOKENS:
            probes.append({"id": row["id"], "ids": ids[PROBE_TOKENS:2 * PROBE_TOKENS]})
        if len(probes) == 2:
            break
    if len(probes) != 2:
        raise ValueError("Expected two untouched training-partition branch probes")
    fitting = parent["calibration"]["frozen_input_tokens"] + [entry["ids"] for entry in books]
    plan = {"devices": list(map(str, devices)), "split": 32, "fit_windows": fitting, "probe_windows": probes,
            "fit_tokens": sum(map(len, fitting)), "probe_tokens": 2 * PROBE_TOKENS,
            "source_sha256": {str(path): base.sha256(path) for path in (Path(__file__), Path(base.__file__),
                                                                       parent_path, books_path, standalone, train)},
            "roles": list(ROLES), "minimum_removed": PRESSURE, "fit_pool": POOL, "donors": NEIGHBORS,
            "block": BLOCK, "maximum_per_layer": CAP, "ridge": RIDGE,
            "selection": "Normalize fitting windows to equal mass. Use the actual compact parent's input second "
                         "moment times joint gate/up column energy to prefilter; regress each omitted coordinate "
                         "against 8 correlated retained coordinates outside this layer's entire candidate pool. "
                         "Rank 16-coordinate blocks by the mean plus half the worst per-window residual times joint "
                         "column energy. Remove whole blocks until their genuine parameter savings meet the target. "
                         "Both arms use exactly the same widths and deleted coordinates. Fold the prediction into "
                         "retained gate and up columns exactly once, prior to BF16 conversion. Keep all down weights.",
            "gate": "Only the original paired +2% two-domain development gate opens the three independent holdouts. "
                    "The two extra training-partition probes are used only for mechanism measurement."}
    target = REPORT / "protocol.json"
    if target.exists() and base.release.read(target) != plan:
        raise ValueError("The transport experiment is already frozen")
    if not target.exists():
        base.save(target, plan)
    return parent, plan


def collect_inputs(model, layers, plan):
    captured = {i: [] for i in layers}

    def record(i, _module, args):
        captured[i].append(args[0].flatten(0, 1).cpu())

    windows = plan["fit_windows"] + [row["ids"] for row in plan["probe_windows"]]
    device = model.get_input_embeddings().weight.device
    with ExitStack() as stack:
        for i in layers:
            stack.callback(model.model.layers[i].mlp.register_forward_pre_hook(partial(record, i)).remove)
        for ids in windows:
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
            print("Recorded real FFN input", len(ids), flush=True)
    if any(len(rows) != len(windows) for rows in captured.values()):
        raise ValueError("A parent FFN did not capture all frozen windows")
    return captured


def fit_layer(mlp, documents):
    device = mlp.gate_proj.weight.device
    docs = [x.to(device, dtype=torch.float32) for x in documents]
    x = torch.cat([row / len(row)**0.5 for row in docs])
    energy = sum(getattr(mlp, side).weight.float().square().sum(0) for side in PROJECTIONS)
    variance = x.square().sum(0).clamp_min(1e-20)
    potential = (variance * energy).argsort(stable=True)[:POOL]
    cross = x.T @ x[:, potential]
    correlation = cross.abs() / (variance[:, None] * variance[potential]).sqrt()
    correlation[potential] = -1
    donors = correlation.argsort(dim=0, descending=True, stable=True)[:NEIGHBORS].T.contiguous()
    scale = variance[donors].sqrt()
    vectors = (x[:, donors] / scale).transpose(0, 1).contiguous()
    design = vectors.transpose(1, 2)
    gram = design @ vectors
    gram.diagonal(dim1=-2, dim2=-1).add_(RIDGE)
    coefficients = torch.linalg.solve(gram, (design @ x[:, potential].T.unsqueeze(-1))).squeeze(-1) / scale
    risks = torch.stack([(row[:, potential] - (row[:, donors] * coefficients).sum(-1)).square().mean(0)
                         * energy[potential] for row in docs])
    risk = risks.mean(0) + 0.5 * risks.amax(0)
    order = risk.argsort(stable=True)[:CAP]
    return (potential[order].cpu(), donors[order].cpu(), coefficients[order].cpu(), risk[order].cpu())


def allocate(model, fits, pressure):
    blocks = [(float(risk[start:start + BLOCK].sum()) / saved, i, saved)
              for i, (_, _, _, risk) in fits.items()
              for saved in (2 * model.model.layers[i].mlp.gate_proj.out_features * BLOCK,)
              for start in range(0, len(risk), BLOCK)]
    widths, saved = {}, 0
    for _, i, payment in sorted(blocks):
        widths[i] = widths.get(i, 0) + BLOCK
        saved += payment
        if saved >= pressure:
            return widths, saved
    raise ValueError("The fixed candidate pool cannot pay the requested physical parameter budget")


def folded_weight(weight, retained, omitted, donors, coefficients):
    original = weight.index_select(1, retained)
    position = torch.searchsorted(retained, donors.flatten())
    if not retained[position].equal(donors.flatten()):
        raise ValueError("A reconstruction donor would be physically dropped")
    removed = weight[:, omitted].float()
    update = (removed.unsqueeze(-1) * coefficients).flatten(1, 2)
    folded = original.float().index_add_(1, position, update).to(weight.dtype)
    if not folded.isfinite().all():
        raise ValueError("The actual BF16 fold contains nonfinite weight values")
    return original, folded


def test_branch(layer, inputs, keep, weights):
    mlp = layer.mlp
    norm = layer.post_feedforward_layernorm
    audit = []
    for data in inputs:
        x = data.to(keep.device)
        compressed = x[:, keep]
        original = norm(mlp(x)).float()
        audit.append({role: float((norm(mlp.down_proj(mlp.act_fn(F.linear(compressed, gate)) *
                                                       F.linear(compressed, up))).float() - original).square().sum())
                      for role, (gate, up) in weights.items()})
    return audit


def export(model, captured, fits, allocation, count_fit):
    receipt = {}
    for i, n in sorted(allocation.items()):
        layer = model.model.layers[i]
        weight = layer.mlp.gate_proj.weight
        ids, donors, coefs, risk = (values[:n].to(weight.device) for values in fits[i])
        mask = torch.ones(weight.shape[1], device=weight.device, dtype=torch.bool)
        mask[ids] = False
        keep = mask.nonzero().flatten()
        pairs = [folded_weight(getattr(layer.mlp, name).weight, keep, ids, donors, coefs) for name in PROJECTIONS]
        weights = {role: tuple(pair[r] for pair in pairs) for r, role in enumerate(ROLES)}
        audit = test_branch(layer, captured[i][count_fit:], keep, weights)
        files = {}
        for role, pair in weights.items():
            path = OUT / role / f"layer-{i:02d}.safetensors"
            path.parent.mkdir(parents=True, exist_ok=True)
            members = {key: value.cpu().contiguous() for key, value in zip(PROJECTIONS, pair, strict=True)}
            save_file(members, path, metadata={"format": "pt"})
            base.release.verify_shard(path, PROJECTIONS, members)
            files[role] = {"path": str(path), "sha256": base.sha256(path)}
        receipt[i] = {"kept_indices": keep.cpu().tolist(), "omitted_indices": ids.cpu().tolist(),
                      "dropped_width": n, "saved_parameters": n * weight.shape[0] * 2,
                      "probe_squared_errors_by_document": audit,
                      "mean_fit_proxy": float(risk.mean()), "files": files}
        print("Exported and reloaded input transport layer", i, n, audit, flush=True)
    return receipt


def compact_mlp(module, kept, x):
    reduced = x.index_select(-1, kept)
    return module.down_proj(module.act_fn(module.gate_proj(reduced)) * module.up_proj(reduced))


@contextmanager
def installed(model, receipt, role, count):
    with ExitStack() as stack:
        for i, row in receipt.items():
            mlp = model.model.layers[int(i)].mlp
            device = mlp.gate_proj.weight.device
            f = row["files"][role]
            if base.sha256(Path(f["path"])) != f["sha256"]:
                raise ValueError("The exported compact weight changed")
            with safe_open(f["path"], framework="pt", device="cpu") as source:
                for name in PROJECTIONS:
                    proj = getattr(mlp, name)
                    weight = source.get_tensor(name).to(device)
                    stack.enter_context(patch.object(proj, "weight", nn.Parameter(weight, requires_grad=False)))
                    stack.enter_context(patch.object(proj, "in_features", weight.shape[1]))
            kept = torch.tensor(row["kept_indices"], device=device)
            stack.enter_context(patch.object(mlp, "forward", partial(compact_mlp, mlp, kept)))
        if sum(p.numel() for p in model.parameters()) != count:
            raise ValueError("The installed FFN does not have the promised physical parameter count")
        yield


@torch.inference_mode()
def run(devices):
    tokenizer = Tokenizer.from_file(str(base.release.DEFAULT_PACKAGE / "tokenizer.json"))
    parent, plan = lock(devices, tokenizer)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    model = base.release.load_standalone(base.release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    begin = monotonic()
    receipt_file = REPORT / "construction.json"
    outcomes = {}
    with base.olmo_layer_rope(model), patch.object(base, "REPORT", REPORT):
        if receipt_file.exists():
            construction = base.release.read(receipt_file)
            if construction["protocol_sha256"] != base.sha256(REPORT / "protocol.json"):
                raise ValueError("Existing transport weights have a different protocol")
        else:
            source = collect_inputs(model, parent["local_zero_based_layers"], plan)
            count_fit = len(plan["fit_windows"])
            fits = {i: fit_layer(model.model.layers[i].mlp, rows[:count_fit]) for i, rows in source.items()}
            allocation, removed = allocate(model, fits, plan["minimum_removed"])
            receipt = export(model, source, fits, allocation, count_fit)
            construction = {"parameters": parent["parent_parameters"] - removed, "removed_from_parent": removed,
                            "layers": receipt, "construction_seconds": monotonic() - begin,
                            "protocol_sha256": base.sha256(REPORT / "protocol.json")}
            base.save(receipt_file, construction)
            del source, fits
        for role in ROLES:
            with installed(model, construction["layers"], role, construction["parameters"]):
                dev = base.evaluate(model, tokenizer, parent, role, "development")
                hold = (base.evaluate(model, tokenizer, parent, role, "holdout")
                        if all(row["passes_2pct"] for row in dev.values()) else None)
            outcomes[role] = {"development": dev, "holdout": hold,
                              "passes": hold is not None and all(row["passes_2pct"] for row in hold.values())}
            base.save(REPORT / "result.json", {"roles": outcomes, "protocol_sha256": construction["protocol_sha256"],
                                                "construction_sha256": base.sha256(receipt_file)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, default=("cuda:3", "cuda:7"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(device) for device in args.devices])
