"""Redistribute six more shared directions to two per-row input references."""

import argparse
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_vocab_joint_anchors as joint
import torch
from open_olmo32b_vocab_branch import MANIFEST, load_bundle
from safetensors.torch import load_file
from torch.nn import functional as F

work, shared, base = joint.work, joint.shared, joint.base
REPORT = work.REPORT / "four_anchors"
OUT = work.OUT / "four_anchors"
ROLE = "four_anchors"
EXTRA, DROP, SWEEPS = 2, 6, 8


class MultiInput(work.FoldedInput):
    def __init__(self, exact, basis, coefficients, layout, parents, gain, extra):
        super().__init__(exact, basis, coefficients, layout, parents, gain)
        self.register_buffer("extra", extra, persistent=False)

    def forward(self, input_ids):
        rows = self.logical_rows[input_ids.flatten()]
        edge = len(self.weight)
        values = F.embedding(rows.clamp_max(edge - 1), self.weight)
        positions = (rows >= edge).nonzero().flatten()
        tail = rows[positions] - edge
        coef = self.coefficients[tail]
        count = self.extra.shape[-1]
        residual = F.linear(coef[:, :-count], self.basis.T).float()
        first = F.embedding(self.parents[tail], self.weight).float() * self.gain[tail, None].float()
        rest = (F.embedding(self.extra[tail], self.weight).float() * coef[:, -count:, None].float()).sum(dim=1)
        values.index_copy_(0, positions, (residual + first + rest).to(values.dtype))
        return values.view(*input_ids.shape, self.weight.shape[-1])


def freeze():
    target = REPORT / "protocol.json"
    previous = joint.REPORT / "protocol.json"
    old = joint.locked()
    files = (Path(__file__), Path(joint.__file__), previous, joint.REPORT / "construction.json", joint.OUT / MANIFEST)
    pins = {str(p): shared.sha256(p) for p in files}
    n, hidden = len(old["mask"]), base.read(work.PARENT / "config.json")["hidden_size"]
    released = DROP * (n + hidden) - EXTRA * n
    plan = {"source_sha256": pins, "rank": old["rank"] - DROP, "mask": old["mask"], "fresh": old["fresh"],
            "vocab_size": old["vocab_size"], "parameters": old["parameters"] - released,
            "net_bytes_saved_weights_and_indices": released * 2 - EXTRA * 4 * n,
            "gains_sweeps": SWEEPS, "original_fit_tokens": old["old_fit_tokens"], "new_fit_tokens": 0,
            "rules": "Keep the two existing ancestor IDs. In the complement of the top 375 shared directions, "
                     "pick two more distinct exact rows by realized bounded gain against the current residual. "
                     "Then collectively refit the four nonnegative [0,1] gains, eight coordinate sweeps, round "
                     "them once to BF16, and fit the fixed residual basis. No native model forward in construction.",
            "gates": old["gates"]}
    if target.exists() and base.read(target) != plan:
        raise ValueError("The four-anchor experiment is already frozen")
    if not target.exists():
        shared.save(target, plan)
    return plan


def fit_gains(target, references, prior, sweeps=SWEEPS):
    gram = references @ references.mT
    cross = (references * target.unsqueeze(1)).sum(-1)
    gain = prior.clone()
    diag = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-20)
    for _ in range(sweeps):
        for i in range(gain.shape[1]):
            predicted = (gram[:, i] * gain).sum(-1)
            gain[:, i] = (gain[:, i] + (cross[:, i] - predicted) / diag[:, i]).clamp(0, 1)
    return gain.to(torch.bfloat16)


def extra_rows(target, dictionary, ids, gains):
    energy = dictionary.square().sum(-1).clamp_min(1e-20)
    unit = (dictionary / energy.sqrt()[:, None]).to(torch.bfloat16)
    selected, fitted = [], []
    for x, rows, alpha in zip(target.split(joint.CHUNK), ids.split(joint.CHUNK), gains.split(joint.CHUNK), strict=True):
        remainder = x - (dictionary[rows] * alpha[..., None]).sum(1)
        for _ in range(EXTRA):
            estimated = remainder.to(torch.bfloat16) @ unit.T
            estimated.scatter_(1, rows, -torch.inf)
            subset = estimated.topk(joint.TOP, dim=1).indices
            direction = dictionary[subset]
            dot = (direction * remainder[:, None]).sum(-1)
            norms = energy[subset]
            proposed = (dot / norms).clamp(0, 1)
            best = (proposed * (2 * dot - proposed * norms)).argmax(1, keepdim=True)
            chosen, scale = subset.gather(1, best), proposed.gather(1, best)
            remainder -= dictionary[chosen[:, 0]] * scale
            rows = torch.cat((rows, chosen), dim=1)
            alpha = torch.cat((alpha, scale), dim=1)
        selected.append(rows)
        fitted.append(fit_gains(x, dictionary[rows], alpha))
    return torch.cat(selected), torch.cat(fitted)


@torch.inference_mode()
def build(plan, device):
    begin = monotonic()
    manifest = base.read(joint.OUT / MANIFEST)
    names = "embedding_common.safetensors", "embedding_indices.safetensors", "embedding_coefficients.safetensors"
    for name in names:
        if shared.sha256(joint.OUT / name) != manifest["files"][name]:
            raise ValueError("The two-anchor factors changed")
    common, ints, coeffs = (load_file(joint.OUT / name, device=str(device)) for name in names)
    exact, prev_basis, first = (common[work.PREFIX + key] for key in ("weight", "basis", "gain"))
    previous_coef = coeffs[work.PREFIX + "coefficients"]
    base_rows = torch.stack((ints["parents"], ints["second"]), dim=1).long()
    initial_gain = torch.stack((first, previous_coef[:, -1]), dim=1).float()
    basis = prev_basis[DROP:].contiguous()
    config, overlay = (base.read(work.PARENT / name) for name in ("config.json", "overlay.json"))
    with work.loader.TensorShards(work.PARENT, work.loader.source_index(work.PARENT)) as shards:
        tail = shards.weight(work.PREFIX + "weight")[sorted(plan["mask"])].to(device=device, dtype=torch.float32)
        metric, *_ = work.first_metric(shards, config, overlay["projections"], device)
    lf = torch.linalg.cholesky(metric)
    target, dictionary, bw = tail @ lf, exact.float() @ lf, basis.float() @ lf
    q, _ = torch.linalg.qr(bw.T)
    rows, gains = extra_rows(target - (target @ q) @ q.T, dictionary - (dictionary @ q) @ q.T, base_rows, initial_gain)
    atom_sum = (dictionary[rows] * gains.float()[..., None]).sum(1)
    target_residual = target - atom_sum
    coef = torch.cholesky_solve((target_residual @ bw.T).T, torch.linalg.cholesky(bw @ bw.T)).T.to(torch.bfloat16)
    old_embedding = (F.linear(previous_coef[:, :-1], prev_basis.T).float() +
                     (exact[base_rows].float() * initial_gain[..., None]).sum(1)).to(torch.bfloat16)
    new_embedding = (F.linear(coef, basis.T).float() + (exact[rows].float() * gains.float()[..., None]).sum(1)).to(torch.bfloat16)
    before = ((tail - old_embedding.float()) @ lf).square().sum(-1)
    after = ((tail - new_embedding.float()) @ lf).square().sum(-1)
    if not coef.isfinite().all() or rows.sort(dim=1).values.diff().eq(0).any():
        raise ValueError("Nonfinite factors or duplicate exact references")
    with patch.object(joint, "BODY", joint.OUT), patch.object(joint, "OUT", OUT), patch.object(joint, "ROLE", ROLE):
        receipt = joint.export(plan, manifest, {names[0]: common | {work.PREFIX + "basis": basis, work.PREFIX + "gain": gains[:, 0]},
                                names[1]: {"layout": ints["layout"], "parents": rows[:, 0].to(torch.int32),
                                           "extra": rows[:, 1:].to(torch.int32)},
                                names[2]: {work.PREFIX + "coefficients": torch.cat((coef, gains[:, 1:]), dim=-1)}})
    result = {"parameters": plan["parameters"], "physical": receipt, "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
              "static_weighted_before": float(before.sum()), "static_weighted_after": float(after.sum()),
              "rows_improved": int((after < before).sum()), "construction_seconds": monotonic() - begin}
    shared.save(REPORT / "construction.json", result)
    print(result, flush=True)


def load_multi(folder, devices):
    manifest = base.read(folder / MANIFEST)
    indices = folder / "embedding_indices.safetensors"
    if manifest["role"] != ROLE or shared.sha256(indices) != manifest["files"][indices.name]:
        raise ValueError("Invalid four-reference checkpoint")
    data = load_file(indices, device=str(devices[0]))
    extra, parent = data["extra"], data["parents"]
    limit = manifest["vocab_size"] - len(manifest["tail_ids"])
    if (extra.dtype != torch.int32 or extra.shape != (len(parent), 3) or extra.min().item() < 0 or
            extra.max().item() >= limit or torch.cat((parent[:, None], extra), dim=1).sort(dim=1).values.diff().eq(0).any()):
        raise ValueError("Invalid or duplicated exact parent indices")
    with patch.object(work, "FoldedInput", side_effect=lambda *a: MultiInput(*a, extra)):
        return load_bundle(folder, devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--devices", nargs=2, default=("cuda:3", "cuda:7"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / f"{args.stage}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(args.devices[0])
        torch.set_float32_matmul_precision("highest")
        plan = freeze()
        if args.stage == "build":
            build(plan, torch.device(args.devices[0]))
        else:
            (REPORT / "teacher").mkdir(exist_ok=True)
            work.link(joint.REPORT / "teacher" / "fresh_c4.jsonl", REPORT / "teacher" / "fresh_c4.jsonl")
            with patch.object(joint, "REPORT", REPORT), patch.object(joint, "OUT", OUT), patch.object(joint, "ROLE", ROLE), \
                    patch.object(joint, "load_joint", load_multi):
                joint.score(plan, ROLE, args.devices)
