"""Balanced local output subspaces over a frozen rare-token set."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import olmo32b_rare_output_anchors as anchors
import olmo32b_rare_output_witnesses as witnesses
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

first = anchors.first
REPORT = anchors.REPORT / "balanced_local_basis"
OUT = anchors.OUT / "balanced_local_basis"
ROLES = ("spectral_partition", "random_partition")
GROUPS, RANK, SEED = 16, 256, 21852


class LocalReadout(anchors.AnchoredReadout):
    def forward(self, hidden):
        dense = F.linear(hidden, self.weight)
        groups, rank, _ = self.basis.shape
        features = F.linear(hidden, self.basis.flatten(0, 1)).reshape(-1, groups, rank).transpose(0, 1)
        low = torch.bmm(features, self.coefficients.transpose(-1, -2)).transpose(0, 1)
        low = low.reshape(*hidden.shape[:-1], -1)
        ancestors = dense.index_select(-1, self.ancestors.flatten()).unflatten(-1, self.ancestors.shape)
        tail = (low.float() + (ancestors.float() * self.anchor_gains.float()).sum(-1) + self.bias.float()).bfloat16()
        return torch.cat((dense, tail), -1).index_select(-1, self.logical_rows)


def freeze():
    old, initial = anchors.freeze()
    input_bundle = witnesses.PARENT
    sources = (Path(__file__), Path(anchors.__file__), Path(witnesses.__file__), anchors.REPORT / "protocol.json",
               anchors.REPORT / "construction.json", input_bundle / first.accepted.MANIFEST,
               first.PARENT / first.accepted.MANIFEST, first.shared.REPORT / "protocol.json")
    width = first.base.read(first.PARENT / "config.json")["hidden_size"]
    count = len(old["tail"])
    if count % GROUPS:
        raise ValueError("Frozen tail cannot be split into equally sized groups")
    saving = count * (width - 5 - RANK) - GROUPS * RANK * width
    plan = {"source_sha256": {str(p): first.shared.sha256(p) for p in sources},
            "fit": old["fit"], "check": old["check"], "tail": old["tail"], "parameters": initial["physical_parameters"] - saving,
            "roles": list(ROLES), "groups": GROUPS, "rank_per_group": RANK, "seed": SEED,
            "method": "Keep the four transferred input anchors and frozen rare mask. Partition whitened residuals "
                      "into balanced leaves by recursive normalized top-eigenvector median splits. The control is "
                      "a seeded balanced uniform shuffle. Fit local SVD bases and BF16 coefficients separately.",
            "bias": "Both group factorizations use identical probability-mass calibration on the two natural training domains.",
            "gate": old["gate"]}
    lock = REPORT / "protocol.json"
    if lock.exists() and first.base.read(lock) != plan:
        raise ValueError("The partition comparison is already frozen")
    if not lock.exists():
        first.shared.save(lock, plan)
    return plan, initial


def spectral_order(whitened):
    x = F.normalize(whitened, dim=-1)
    ids = torch.arange(len(x), device=x.device)
    groups = [ids]
    for _ in range(GROUPS.bit_length() - 1):
        pieces = []
        for part in groups:
            values = x[part]
            centered = values - values.mean(0)
            direction = F.normalize(centered[centered.square().sum(1).argmax()], dim=0)
            for _ in range(10):
                direction = F.normalize(centered.T @ (centered @ direction), dim=0)
            peak = direction.abs().argmax()
            direction = direction * torch.where(direction[peak] < 0, -1, 1)
            order = (centered @ direction).argsort(stable=True)
            pieces.extend(part[order].chunk(2))
        groups = pieces
    return torch.cat(groups)


def group_factors(whitened, factor, order):
    bases, coefficients = [], []
    energy = 0.0
    for ids in order.chunk(GROUPS):
        y = whitened[ids]
        values, vectors = torch.linalg.eigh(y @ y.T)
        vectors, roots = vectors[:, -RANK:], values[-RANK:].clamp_min(1e-16).sqrt()
        directions = (vectors.T @ y) / roots[:, None]
        basis = torch.linalg.solve_triangular(factor.T, directions.T.contiguous(), upper=True).T.bfloat16().contiguous()
        projected = basis.float() @ factor
        chol = torch.linalg.cholesky(projected @ projected.T)
        coef = torch.cholesky_solve((y @ projected.T).T, chol).T.bfloat16().contiguous()
        energy += float((y - coef.float() @ projected).square().sum())
        bases.append(basis)
        coefficients.append(coef)
    return torch.stack(bases), torch.stack(coefficients), energy


def read_head(role, device):
    folder = OUT / role
    manifest = first.base.read(folder / first.accepted.MANIFEST)
    index = first.base.read(folder / first.INDEX)["weight_map"]
    files = (index["lm_head.weight"], first.LAYOUT)
    for name in files:
        if first.shared.sha256(folder / name) != manifest["files"][name]:
            raise ValueError(f"Changed physical grouped head file: {name}")
    tensors = load_file(folder / files[0], device=str(device))
    packed = load_file(folder / files[1], device=str(device))["output_logical_rows"].long()
    size = manifest["vocab_size"]
    model = LocalReadout(tensors, packed[:size], packed[size:].reshape(len(tensors["lm_head.bias"]), -1))
    return model.eval()


def materialize(plan, manifest, model, device):
    baseline = witnesses.stored_head(witnesses.PARENT, device)
    tail = torch.tensor(plan["tail"], device=device)
    if not baseline.logical_rows.argsort()[-len(tail):].equal(tail):
        raise ValueError("The inherited rare mask changed")
    states, _ = first.capture(model, plan["fit"])
    _, z = first.posterior(states, model.lm_head.weight)
    parent = model.lm_head.weight[tail]
    logical = baseline.logical_rows.argsort()
    dense_logical = logical[:-len(tail)]
    approximate = (baseline.weight[baseline.ancestors].float() * baseline.anchor_gains.float()[..., None]).sum(1)
    factor = torch.linalg.cholesky(anchors.metric(states))
    whitened = (parent.float() - approximate) @ factor
    roles = {ROLES[0]: spectral_order(whitened),
             ROLES[1]: torch.randperm(len(tail), generator=torch.Generator().manual_seed(SEED)).to(device)}
    evidence = {}
    for role, order in roles.items():
        basis, coef, energy = group_factors(whitened, factor, order)
        layout = torch.cat((dense_logical, tail[order])).argsort()
        ancestry, gain = baseline.ancestors[order], baseline.anchor_gains[order]
        assets = {"lm_head.weight": baseline.weight.detach(), "lm_head.basis": basis, "lm_head.coefficients": coef,
                  "lm_head.anchor_gains": gain, "lm_head.bias": torch.zeros_like(gain[:, 0])}
        head = LocalReadout(assets, layout, ancestry)
        bias = first.correction(anchors.moments(states, z, parent[order], head))[first.ROLES[1]]
        assets["lm_head.bias"] = bias
        frozen = sum(x.numel() for x in assets.values()) + manifest["physical_parameters"] - model.lm_head.weight.numel()
        if not bias.isfinite().all() or frozen != plan["parameters"]:
            raise ValueError("The grouped output head does not meet its exact physical budget")
        with patch.object(first, "OUT", OUT):
            saved = first.export(role, manifest, assets, torch.cat((layout, ancestry.flatten())).int(), frozen)
        receipt = {"files": saved, "residual_whitened_squared_error": energy,
                   "unexplained_fraction": energy / float(whitened.square().sum())}
        evidence[role] = receipt
        print(role, receipt, flush=True)
    first.shared.save(REPORT / "construction.json", {"roles": evidence, "parameters": plan["parameters"],
                      "protocol_sha256": first.shared.sha256(REPORT / "protocol.json")})


@torch.inference_mode()
def run(devices):
    plan, manifest = freeze()
    with patch.object(first.multi, "ROLE", "static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    with first.shared.olmo_layer_rope(model):
        receipt = REPORT / "construction.json"
        if not receipt.is_file():
            materialize(plan, manifest, model, devices[0])
        if first.base.read(receipt)["protocol_sha256"] != first.shared.sha256(REPORT / "protocol.json"):
            raise ValueError("The constructed head does not match this protocol")
        # Each candidate uses the same previously checked body and is read from its saved BF16 shard.
        for role in ROLES:
            (REPORT / role).mkdir(parents=True, exist_ok=True)
            model.set_output_embeddings(read_head(role, devices[0]))
            if sum(p.numel() for p in model.parameters()) != plan["parameters"]:
                raise ValueError("Reloaded grouped head violates the recorded parameter budget")
            with patch.object(first, "REPORT", REPORT):
                first.score(model, role, plan)


@torch.inference_mode()
def probe(role, devices):
    folder = OUT / role
    with patch.object(anchors, "AnchoredReadout", LocalReadout):
        model = anchors.load(folder, devices)
    tail = first.base.read(first.PARENT / first.accepted.MANIFEST)["tail_ids"]
    with first.shared.olmo_layer_rope(model):
        generation = first.work.generation_check(model, {"mask": tail})
    first.shared.save(REPORT / role / "independent_reload.json", generation | {
        "parameters": sum(p.numel() for p in model.parameters()),
        "passed": generation["native"] == generation["repeated_without_cache"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "probe"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--devices", type=int, nargs=2, default=(0, 2))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Two distinct CUDA indices are needed")
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for i in sorted(args.devices):
            lease = locks.enter_context((first.base.ROOT.parent / f"cuda{i}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        devices = [torch.device(f"cuda:{i}") for i in args.devices]
        if args.stage == "run":
            run(devices)
        elif args.role:
            probe(args.role, devices)
        else:
            parser.error("Probe stage requires --role")
