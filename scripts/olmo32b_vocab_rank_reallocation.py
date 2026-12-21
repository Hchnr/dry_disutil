"""Trade redundant precise input rows for more shared rank using only weights."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_vocab_context_metric as old
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

work, shared, base, joint, multi = old.work, old.shared, old.base, old.joint, old.multi
PARENT = old.OUT / "static_refit"
REPORT = old.REPORT / "rank_reallocation"
OUT = old.OUT / "rank_reallocation"
ROLES = "weight_reallocation", "bpe_control"
EXTRA, RANK, FLOOR = 4096, 512, 32768
SHARDS = "embedding_common.safetensors", "embedding_indices.safetensors", "embedding_coefficients.safetensors"
E = work.PREFIX


def freeze():
    manifest = base.read(PARENT / old.MANIFEST)
    recipe = base.read(old.REPORT / "protocol.json")
    holdout = old.REPORT / "static_refit/holdout.json"
    if not all(row["passes_2pct"] for row in base.read(holdout).values()):
        raise ValueError("The parent must pass all original long and short language holdouts")
    cfg = base.read(PARENT / "config.json")
    previous = len(manifest["tail_ids"])
    hidden = cfg["hidden_size"]
    previous_rank = recipe["rank"]
    gain = EXTRA * (hidden - RANK - 4) - (RANK - previous_rank) * (hidden + previous)
    assets = (Path(__file__), Path(old.__file__), Path(multi.__file__), Path(joint.__file__),
              PARENT / old.MANIFEST, PARENT / "tokenizer.json", old.GLOBAL / "protocol.json",
              old.GLOBAL / "teacher/fresh_c4.jsonl", holdout)
    plan = {"source_sha256": {str(path): shared.sha256(path) for path in assets},
            "vocab_size": cfg["vocab_size"], "rank": RANK, "added_rows": EXTRA, "minimum_bpe_id": FLOOR,
            "parameters": manifest["physical_parameters"] - gain,
            "net_bytes_saved_weights_and_indices": 2 * gain - 16 * EXTRA,
            "old_tail": manifest["tail_ids"], "new_calibration_tokens": 0, "model_forwards_to_fit": 0,
            "selection": "Exclude tokenizer special/added IDs and every referenced exact atom. Only sufficiently "
                         "late existing BPE IDs are eligible. Search four bounded exact atoms outside the eligible "
                         "pool in the complement of the previous metric basis. Primary selects the lowest relative "
                         "residual; the equal-byte control selects the highest eligible BPE IDs.",
            "fit": "Keep the original tail atom identities and coefficients. For each same-size replacement mask, "
                   "refit a common rank-512 basis to the joint residuals under the pinned first-block weight metric.",
            "gate": recipe["gates"]}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != plan:
        raise ValueError("The rank reallocation experiment is already frozen")
    if not path.exists():
        shared.save(path, plan)
    return plan, manifest


def choose_atoms(target, dictionary):
    norm = dictionary.square().sum(dim=-1).clamp_min(1e-20)
    unit = (dictionary / norm.sqrt()[:, None]).to(torch.bfloat16)
    atoms, gains, loss = [], [], []
    for query in target.split(256):
        remainder = query.clone()
        selected, weights = [], []
        for _ in range(4):
            shortlist = remainder.to(torch.bfloat16) @ unit.T
            for row in selected:
                shortlist.scatter_(1, row[:, None], -torch.inf)
            options = shortlist.topk(8, dim=1).indices
            direction = dictionary[options]
            dot = (direction * remainder[:, None]).sum(dim=-1)
            alpha = (dot / norm[options]).clamp(0, 1)
            best = (alpha * (2 * dot - alpha * norm[options])).argmax(dim=-1, keepdim=True)
            selected.append(options.gather(-1, best).flatten())
            weights.append(alpha.gather(-1, best).flatten())
            remainder -= dictionary[selected[-1]] * weights[-1][:, None]
        indices = torch.stack(selected, dim=1)
        directions = dictionary[indices]
        fitted = multi.fit_gains(query, directions, torch.stack(weights, dim=1))
        residual = query - (directions * fitted.float().unsqueeze(-1)).sum(dim=1)
        atoms.append(indices)
        gains.append(fitted)
        loss.append(residual.square().sum(dim=-1))
    return torch.cat(atoms), torch.cat(gains), torch.cat(loss)


@torch.inference_mode()
def build(plan, manifest, device):
    begin = monotonic()
    for name in SHARDS:
        if shared.sha256(PARENT / name) != manifest["files"][name]:
            raise ValueError(f"Unverified reference shard {name}")
    common, index, factor = (load_file(PARENT / name, device=str(device)) for name in SHARDS)
    exact, old_basis, coefficient, layout = common[E + "weight"], common[E + "basis"], factor[E + "coefficients"], index["layout"]
    edge, width = exact.shape
    all_ids = layout.argsort()
    dense_ids, tail_ids = all_ids[:edge], all_ids[edge:]
    old_atoms = torch.cat((index["parents"][:, None], index["extra"]), dim=1).long()
    old_gains = torch.cat((common[E + "gain"][:, None], coefficient[:, -3:]), dim=1)
    special = torch.tensor([row["id"] for row in base.read(PARENT / "tokenizer.json")["added_tokens"]], device=device)
    eligible = (dense_ids >= FLOOR) & ~torch.isin(dense_ids, special)
    eligible[old_atoms] = False
    pool = eligible.nonzero().flatten()
    dictionary = (~eligible).nonzero().flatten()
    if len(pool) < EXTRA:
        raise ValueError("The exact dictionary has too few unreferenced BPE rows")

    cfg, overlay = (base.read(work.PARENT / name) for name in ("config.json", "overlay.json"))
    with work.loader.TensorShards(work.PARENT, work.loader.source_index(work.PARENT)) as source:
        target = source.weight(E + "weight")[tail_ids.cpu()].to(device=device, dtype=torch.float32)
        metric, *_ = work.first_metric(source, cfg, overlay["projections"], device)
    chol = torch.linalg.cholesky(metric)
    basis_space = torch.linalg.qr((old_basis.float() @ chol).T).Q
    dictionary_weight = exact[dictionary].float() @ chol
    eligible_weight = exact[pool].float() @ chol
    dictionary_remaining = dictionary_weight - (dictionary_weight @ basis_space) @ basis_space.T
    eligible_remaining = eligible_weight - (eligible_weight @ basis_space) @ basis_space.T
    atom_positions, gains, residual = choose_atoms(eligible_remaining, dictionary_remaining)
    quality = residual / eligible_weight.square().sum(-1).clamp_min(1e-20)
    choices = {ROLES[0]: quality.argsort(stable=True)[:EXTRA],
               ROLES[1]: dense_ids[pool].argsort(descending=True, stable=True)[:EXTRA]}
    new_atoms = dictionary[atom_positions]
    receipts = {}

    def rebuild(role, selected):
        new_rows = pool[selected]
        all_tail = torch.cat((tail_ids, dense_ids[new_rows]))
        order = all_tail.argsort()
        actual_tail = all_tail[order]
        live = torch.ones(edge, device=device, dtype=torch.bool)
        live[new_rows] = False
        remap = live.cumsum(0) - 1
        new_layout = torch.empty_like(layout)
        exact_count = int(live.sum())
        new_layout[dense_ids[live]] = torch.arange(exact_count, device=device, dtype=layout.dtype)
        new_layout[actual_tail] = torch.arange(exact_count, len(layout), device=device, dtype=layout.dtype)
        active_atoms = torch.cat((old_atoms, new_atoms[selected]))[order]
        active_gains = torch.cat((old_gains, gains[selected]))[order]
        if not live[active_atoms].all() or new_layout.unique().numel() != len(layout):
            raise ValueError("A missing exact atom or duplicated row makes the vocabulary invalid")
        goal = torch.cat((target, exact[new_rows].float()))[order]
        anchored = (exact[active_atoms].float() * active_gains.float()[..., None]).sum(1)
        basis, factors = old.refit(goal - anchored, metric, RANK)
        packed = torch.cat((factors, active_gains[:, 1:]), dim=-1)
        error = goal - (F.linear(factors, basis.T).float() + anchored).to(torch.bfloat16).float()
        squared = (error @ chol).square().sum(-1)
        old_size = (target - (F.linear(coefficient[:, :-3], old_basis.T).float()
                    + (exact[old_atoms].float() * old_gains.float()[..., None]).sum(1)).to(torch.bfloat16).float())
        old_error = (old_size @ chol).square().sum()
        added = torch.isin(actual_tail, dense_ids[new_rows])
        assets = {SHARDS[0]: {E + "weight": exact[live], E + "basis": basis, E + "gain": active_gains[:, 0]},
                  SHARDS[1]: {"layout": new_layout, "parents": remap[active_atoms[:, 0]].int(),
                              "extra": remap[active_atoms[:, 1:]].int()},
                  SHARDS[2]: {E + "coefficients": packed}}
        count = sum(values.numel() for name, values in assets[SHARDS[0]].items()) + packed.numel()
        previous_count = sum(values.numel() for values in common.values()) + coefficient.numel()
        if manifest["physical_parameters"] + count - previous_count != plan["parameters"]:
            raise ValueError("Physical new factor shape disagrees with the frozen budget")
        with patch.object(joint, "BODY", PARENT), patch.object(joint, "OUT", OUT / role), patch.object(joint, "ROLE", role):
            proof = joint.export(plan, manifest | {"tail_ids": actual_tail.tolist()}, assets)
        return {"physical": proof, "new_token_ids": dense_ids[new_rows].sort().values.tolist(),
                "selected_old_subspace_residual_ratio_mean": float(quality[selected].mean()),
                "old_rows_previous_weighted_squared_error": float(old_error),
                "old_rows_new_weighted_squared_error": float(squared[~added].sum()),
                "new_rows_weighted_squared_error": float(squared[added].sum())}

    for role, selected in choices.items():
        receipts[role] = rebuild(role, selected)
        print(f"{role} stored", {k: v for k, v in receipts[role].items() if k != "new_token_ids"}, flush=True)
    shared.save(REPORT / "construction.json", {"weights": receipts, "parameters": plan["parameters"],
                "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "dictionary_rows": len(dictionary),
                "eligible_rows": len(pool), "hidden_size": width, "factor_seconds": monotonic() - begin})


def score(plan, role, devices):
    manifest = base.read(OUT / role / old.MANIFEST)
    case = plan | {"mask": manifest["tail_ids"], "fresh": base.read(old.GLOBAL / "protocol.json")["fresh"]}
    with patch.object(old, "REPORT", REPORT), patch.object(old, "OUT", OUT):
        old.score(case, role, devices)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("build", "score"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--devices", nargs="+", type=int)
    args = cli.parse_args()
    gpu_ids = args.devices or ([0] if args.stage == "build" else [0, 2])
    if len(set(gpu_ids)) != (1 if args.stage == "build" else 2):
        cli.error("Build uses one device and scoring uses two distinct devices")
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for gpu in sorted(gpu_ids):
            f = locks.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices = [torch.device(f"cuda:{gpu}") for gpu in gpu_ids]
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        plan, original = freeze()
        if args.stage == "build":
            build(plan, original, devices[0])
        elif args.role:
            score(plan, args.role, devices)
        else:
            cli.error("Score requires --role")
