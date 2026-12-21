"""Approximate rare logits using retained exact logits and a shared residual."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_rare_output_mass as first
from olmo32b_vocab_rank_reallocation import choose_atoms
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F

REPORT = first.REPORT / "anchored_logits"
OUT = first.OUT / "anchored_logits"
ROLES = "native_output_ancestors", "transferred_input_ancestors"
RANK = 253


class AnchoredReadout(first.RareReadout):
    def __init__(self, weights, rows, parents):
        super().__init__(weights, rows)
        self.anchor_gains = nn.Parameter(weights["lm_head.anchor_gains"], requires_grad=False)
        self.register_buffer("ancestors", parents, persistent=False)

    def forward(self, hidden):
        dense = F.linear(hidden, self.weight)
        low = F.linear(F.linear(hidden, self.basis), self.coefficients)
        gathered = dense.index_select(-1, self.ancestors.flatten()).unflatten(-1, self.ancestors.shape)
        anchor = (gathered.float() * self.anchor_gains.float()).sum(-1)
        tail = (low.float() + anchor + self.bias.float()).to(dense.dtype)
        return torch.cat((dense, tail), -1).index_select(-1, self.logical_rows)


def freeze():
    prior, manifest = first.freeze()
    build = first.REPORT / "construction.json"
    selected = first.base.read(build)["output_tail"]
    if sorted(set(selected)) != selected or len(selected) != first.TAIL:
        raise ValueError("Expected the exact already frozen rare output mask")
    files = (Path(__file__), Path(first.__file__), Path(choose_atoms.__code__.co_filename),
             build, first.REPORT / "protocol.json", first.PARENT / first.accepted.MANIFEST)
    width = first.base.read(first.PARENT / "config.json")["hidden_size"]
    net = len(selected) * (width - 5) - RANK * (width + len(selected))
    plan = {"source_sha256": {str(f): first.shared.sha256(f) for f in files}, "tail": selected,
            "parameters": manifest["physical_parameters"] - net, "roles": list(ROLES), "rank": RANK,
            "fit": prior["fit"], "check": prior["check"], "selection": "Use the already frozen rare mask. "
            "Compare output weights selected in the regularized input metric with the same four exact ID "
            "links used in the input embedding. Both share equal storage and refit gains and residue.",
            "bias": "Match mean probability contribution on the same original training positions; "
                    "masks or parameters are never updated with development targets.",
            "gate": prior["gate"]}
    path = REPORT / "protocol.json"
    if path.exists() and first.base.read(path) != plan:
        raise ValueError("This physical head comparison was frozen")
    if not path.exists():
        first.shared.save(path, plan)
    return plan, manifest


def metric(hidden):
    width = next(iter(hidden.values())).shape[-1]
    gram = torch.zeros((width, width), device=next(iter(hidden.values())).device)
    for h in hidden.values():
        x = h.float() - h.float().mean(0)
        gram.addmm_(x.T, x, alpha=1 / (len(h) * len(hidden)))
    gram.diagonal().add_(0.25 * gram.diagonal().mean().item())
    return gram


def inherited_ancestors(tail, dense_layout):
    data = load_file(first.PARENT / "embedding_indices.safetensors", device=str(tail.device))
    table = data["layout"].argsort()
    from safetensors import safe_open
    with safe_open(first.PARENT / "embedding_common.safetensors", framework="pt") as handle:
        edge = handle.get_slice("model.embed_tokens.weight").get_shape()[0]
    indices = (data["layout"][tail] - edge).long()
    if indices.min().item() < 0:
        raise ValueError("The rare output set must remain inside the old input tail")
    physical = torch.cat((data["parents"][indices, None], data["extra"][indices]), -1).long()
    result = dense_layout[table[physical]].long()
    if int(result.max()) >= len(table) - len(tail):
        raise ValueError("An output ancestor must reference a retained row")
    return result


def moments(states, z, parent, model):
    modes = []
    boundary = model.weight.size(0)
    reverse = model.logical_rows.argsort()[boundary:]
    for domain, sequence in states.items():
        actual, exact = [], []
        for x in sequence.split(256):
            actual.append(model(x).index_select(-1, reverse).float())
            exact.append(F.linear(x, parent).float())
        modes.append((torch.cat(exact), torch.cat(actual), z[domain]))
    return modes


def load(folder, devices):
    folder = Path(folder)
    manifest = first.base.read(folder / first.accepted.MANIFEST)
    index = first.base.read(folder / first.INDEX)["weight_map"]
    shard, layout = folder / index["lm_head.weight"], folder / first.LAYOUT
    if first.shared.sha256(layout) != manifest["files"][layout.name]:
        raise ValueError("Output references do not match their sealed bundle")
    layout = load_file(layout, device=str(devices[0]))["output_logical_rows"].long()
    n = manifest["vocab_size"]
    rows, ancestry = layout[:n], layout[n:].reshape(-1, 4)
    if rows.sort().values.tolist() != list(range(n)) or ancestry.min().item() < 0 or ancestry.max().item() >= n - len(ancestry):
        raise ValueError("Invalid output ancestor addresses or incomplete logical IDs")
    with safe_open(shard, framework="pt") as data:
        shapes = {k: data.get_slice(k).get_shape() for k in data.keys()}
    factory = first.work.loader.AutoModelForCausalLM.from_config

    def make(config, **kwargs):
        model = factory(config, **kwargs)
        values = {k: torch.empty(shape, dtype=torch.bfloat16, device="meta") for k, shape in shapes.items()}
        model.set_output_embeddings(AnchoredReadout(values, rows, ancestry))
        return model

    with patch.object(first.work.loader.AutoModelForCausalLM, "from_config", side_effect=make), \
            patch.object(first.multi, "ROLE", manifest["role"]):
        model = first.multi.load_multi(folder, devices)
    if sum(v.numel() for v in model.parameters()) != manifest["physical_parameters"]:
        raise ValueError("The loader did not install the exact physical parameter count")
    return model


@torch.inference_mode()
def build(plan, manifest, devices):
    begin = monotonic()
    with patch.object(first.multi, "ROLE", "static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    with first.shared.olmo_layer_rope(model):
        frames, _ = first.capture(model, plan["fit"])
        probabilities, z = first.posterior(frames, model.lm_head.weight)
        weight = model.lm_head.weight
        tail = torch.tensor(plan["tail"], device=weight.device)
        dense_mask = torch.ones(len(weight), device=weight.device, dtype=torch.bool)
        dense_mask[tail] = False
        layout = torch.cat((dense_mask.nonzero().flatten(), tail)).argsort()
        parent, dense = weight[tail], weight[dense_mask]
        gram = metric(frames)
        chol = torch.linalg.cholesky(gram)
        target, projected = parent.float() @ chol, dense.float() @ chol
        direct, direct_gains, _ = choose_atoms(target, projected)
        inherited = inherited_ancestors(tail, layout)
        inherited_gains = first.multi.fit_gains(target, projected[inherited],
                                                torch.zeros(inherited.shape, device=weight.device))
        cases = {ROLES[0]: (direct, direct_gains), ROLES[1]: (inherited, inherited_gains)}
        evidence, captured_bias, built = {}, {}, {}
        for role, (ancestors, gains) in cases.items():
            total = (dense[ancestors].float() * gains.float()[..., None]).sum(1)
            basis, coef = first.accepted.refit(parent.float() - total, gram, RANK)
            assets = {"lm_head.weight": dense, "lm_head.basis": basis, "lm_head.coefficients": coef,
                      "lm_head.anchor_gains": gains, "lm_head.bias": torch.zeros_like(gains[:, 0])}
            module = AnchoredReadout(assets, layout, ancestors)
            recorded = moments(frames, z, parent, module)
            offsets = first.correction(recorded)[first.ROLES[1]]
            assets["lm_head.bias"] = offsets
            if sum(x.numel() for x in assets.values()) + manifest["physical_parameters"] - weight.numel() != plan["parameters"]:
                raise ValueError("Both candidates must have the exact frozen parameter count")
            with patch.object(first, "OUT", OUT):
                detail = first.export(role, manifest, assets, torch.cat((layout, ancestors.flatten())).int(), plan["parameters"])
            error = (target - (projected[ancestors] * gains.float()[..., None]).sum(1)).square().sum()
            evidence[role] = {"files": detail, "atom_only_weighted_squared_error": float(error),
                              "fit": first.mass_summary(recorded, {"probability_bias": offsets})}
            captured_bias[role] = offsets
            assets["lm_head.bias"] = torch.zeros_like(offsets)
            built[role] = (assets, ancestors)
        check, gold = first.capture(model, plan["check"])
        _, z = first.posterior(check, weight)
        for role, (assets, ancestors) in built.items():
            module = AnchoredReadout(assets, layout, ancestors)
            rows = first.mass_summary(moments(check, z, parent, module), {"probability_bias": captured_bias[role]})
            for row, name in zip(rows, check, strict=True):
                row["domain"], row["target_hits"] = name, int(torch.isin(gold[name], tail).sum())
            evidence[role]["check"] = rows
            print(role, evidence[role], flush=True)
        first.shared.save(REPORT / "construction.json", {"roles": evidence, "parameters": plan["parameters"],
                          "protocol_sha256": first.shared.sha256(REPORT / "protocol.json"), "elapsed_after_start": monotonic() - begin})


@torch.inference_mode()
def score(role, devices):
    output = REPORT / role
    output.mkdir(parents=True, exist_ok=True)
    plan, _ = freeze()
    if first.base.read(REPORT / "construction.json")["protocol_sha256"] != first.shared.sha256(REPORT / "protocol.json"):
        raise ValueError("Output anchor factors disagree with the freeze")
    model = load(OUT / role, devices)
    with first.shared.olmo_layer_rope(model), patch.object(first, "REPORT", REPORT):
        first.score(model, role, plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "score"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--devices", default=(1, 7), nargs=2, type=int)
    args = cli.parse_args()
    if len(set(args.devices)) != 2:
        cli.error("Two distinct CUDA indices are needed")
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(args.devices):
            lease = locks.enter_context((first.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        devices = [torch.device(f"cuda:{gpu}") for gpu in args.devices]
        if args.stage == "build":
            build(*freeze(), devices)
        elif args.role:
            score(args.role, devices)
        else:
            cli.error("The scoring stage needs --role")
