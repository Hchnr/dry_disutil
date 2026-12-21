"""Transplant exact Base tail5098 support into the untouched Math3.1 two-line body."""

import argparse
import fcntl
import gc
import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.query_compact import PROJECTION_CONFIGS, query_weights, read_weights
from drydistill.width_search import load_variable
from scripts import eval_olmo31_native_math_holdout as native
from scripts import olmo31_static_body_compact_overlay as overlay
from scripts import recover_olmo31_tail5098_maps as maps
from scripts import score_olmo31_margin_transport_larger_utility as published
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = maps.REPORT, maps.WORK
LOCK = REPORT / "protocol.json"
RECEIPT = REPORT / "checkpoints.json"
BASE, MARGIN = "two_line_math31_tail5098", "margin_math31_tail5098"
ROLES = (BASE, MARGIN)
MODEL, HEAD = maps.MODEL, overlay.KEY
SOURCE = published.ARTIFACT.DENSE
SOURCE_LOCK = SOURCE.parents[1] / "protocol.json"
READ = maps.read
CHUNK = 16 * 1024 * 1024


def freeze():
    mask = maps.freeze()
    fit, external, _ = published.ARTIFACT.registered(SOURCE)
    verify(SOURCE, published.ARTIFACT.PINS[SOURCE])
    margin = published.model_sources()
    source_receipt = READ(margin.CHECKPOINTS)
    verify(margin.LOCK, source_receipt["protocol_sha256"])
    verify(margin.CONSTRUCTION, source_receipt["construction_sha256"])
    verify(margin.SOURCE, margin.PINS[margin.SOURCE])
    margin_audit = margin.REPORT / "physical_audit.json"
    verify(margin_audit, source_receipt["physical_audit_sha256"])
    physical = READ(margin_audit)
    new_head = native.model_record(source_receipt["models"][published.ROLE])
    mask_config = Path(mask["base_tail"]) / "config.json"
    dense_cfg = READ(Path(fit["path"]) / "config.json")
    base_cfg = READ(mask_config)
    metadata_only = {"transformers_version", "use_cache", "intermediate_sizes", *maps.SIDES}
    if (
        fit["parameters"] != maps.DENSE
        or new_head["parameters"] != published.ARTIFACT.PARAMETERS
        or new_head["shards"] != {MODEL: physical["model_sha256"]}
        or fit["metadata"]["tokenizer.json"] != mask["tokenizer_sha256"]
        or new_head["metadata"]["tokenizer.json"] != mask["tokenizer_sha256"]
        or any(
            dense_cfg.get(k) != base_cfg.get(k) for k in (dense_cfg.keys() | base_cfg.keys()) - metadata_only
        )
        or any(k in dense_cfg for k in (*maps.SIDES, "compact_value", "intermediate_sizes"))
        or len(physical["exact_changed_rows"]) != 38
    ):
        raise ValueError("Expected exact common topology axes, native tokenizer, and frozen source heads")
    pins = (
        Path(__file__),
        Path(maps.__file__),
        Path("src/drydistill/query_compact.py"),
        Path("src/drydistill/width_search.py"),
        maps.MASK,
        SOURCE,
        SOURCE_LOCK,
        external,
        margin.CHECKPOINTS,
        margin_audit,
        mask_config,
    )
    lock = {
        "pins": {str(p): sha(p) for p in pins},
        "dense_math_parent": fit,
        "registered_margin_head": new_head,
        "base_mask_config": str(mask_config),
        "ffn_removed_by_layer": mask["ffn_removed_by_layer"],
        "qk_plan_order": maps.SIDES,
        "qk_gains": "original retained BF16 gains; discarded gains set to zero",
        "compensation": "Original uncentered rank-8 randomized PCA and one diagonal residual, on target weights",
        "compensation_seed": mask["seed"],
        "seed_offset": "zero-based layer",
        "compensation_gpu": 7,
        "new_head_rows": physical["exact_changed_rows"],
        "full_head_sha256": {
            BASE: physical["matched_full_pre_overlay_head_sha256"],
            MARGIN: physical["matched_full_projected_head_sha256"],
        },
        "physical_parameters": maps.COUNT,
        "parameters_removed": maps.DENSE - maps.COUNT,
        "preserve_dense_config_switches": {"use_cache": dense_cfg["use_cache"]},
        "construction_tokens": 0,
        "forward_calls": 0,
        "backward_calls": 0,
        "scope": (
            "Reuse exactly the 64 selected Q/K support maps and original FFN removal indices. Recompute "
            "only RMS compensators on Math3.1 weights using the source rank and numerical recipe. "
            "Retain all surviving target weights and both previously fixed BF16 head variants. "
            "No construction samples, activations, benchmark outcomes or gradients."
        ),
    }
    with (WORK / "protocol.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists() and READ(LOCK) != lock:
            raise ValueError("Canonical masks and the frozen target may not change")
        if not LOCK.exists():
            write_json(LOCK, lock)
    return lock, dense_cfg, base_cfg


def verify_dense(parent):
    root = Path(parent["path"])
    inventory = parent["shards"] | parent["metadata"]
    for f in parent["metadata"]:
        verify(root / f, inventory[f])
    with ThreadPoolExecutor(max_workers=len(parent["shards"])) as pool:
        jobs = [pool.submit(verify, root / f, digest) for f, digest in parent["shards"].items()]
        for job in jobs:
            job.result()
    if native.model_record(parent) != parent or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Expected independent dense Math3.1 ordinary checkpoint")
    return root


@torch.inference_mode()
def compress(plan, dense, compact):
    body = dict(dense)
    changed, rows = set(), []
    device = torch.device(f"cuda:{plan['compensation_gpu']}")
    lease_path = native.native.official.linear.WORK.parent / f"cuda{device.index}.lease"
    with lease_path.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        for side, key in PROJECTION_CONFIGS.items():
            for i, entry in enumerate(compact[key]):
                stem = f"model.layers.{i}.self_attn.{side}"
                w, g = (stem + v for v in ("_proj.weight", "_norm.weight"))
                value, gain = dense[w].to(device), dense[g].to(device)
                keep = torch.tensor(entry["keep"], device=device)
                dropped = torch.ones(len(gain), dtype=torch.bool, device=device)
                dropped[keep] = False
                result, newgain, selected = query_weights(
                    value, gain, dropped, entry["rank"], plan["compensation_seed"] + i, entry["diagonal"]
                )
                if (
                    not maps.exact(result[: len(keep)], value[keep])
                    or not maps.exact(newgain[keep], gain[keep])
                    or not torch.equal(selected, keep)
                    or torch.count_nonzero(newgain[dropped])
                    or not torch.isfinite(result).all()
                ):
                    raise ValueError(
                        f"Incorrect surviving rows or target-dependent RMS compensation at {stem}"
                    )
                body[w], body[g] = result.cpu(), newgain.cpu()
                changed.update((w, g))
                row_energy = value.float().square().sum(dim=1)
                gain_energy = row_energy * gain.float().square()
                rows.append(
                    {
                        "layer": i,
                        "side": side,
                        "kept_rows": len(keep),
                        "removed_active_coords": int(dropped.sum()),
                        "rms_rows": entry["rank"],
                        "target_removed_raw_energy_share": float(
                            row_energy[dropped].sum() / row_energy.sum()
                        ),
                        "target_removed_gain_weighted_energy_share": float(
                            gain_energy[dropped].sum() / gain_energy.sum()
                        ),
                        "target_removed_abs_gain_max": float(gain[dropped].float().abs().max()),
                        "target_removed_abs_gain_above_0_001": int(
                            (gain[dropped].float().abs() > 0.001).sum()
                        ),
                    }
                )
            print("Compensated target", side, len(compact[key]), "layers", flush=True)
        del value, gain, result, newgain, keep, dropped, selected, row_energy, gain_energy
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    for i, drop in enumerate(plan["ffn_removed_by_layer"]):
        if not drop:
            continue
        discarded = set(drop)
        keep = torch.tensor([j for j in range(maps.FFN) if j not in discarded])
        if len(keep) != compact["intermediate_sizes"][i]:
            raise ValueError(f"FFN width at layer {i} differs from the source allocation")
        for side in ("gate", "up", "down"):
            key = f"model.layers.{i}.mlp.{side}_proj.weight"
            body[key] = dense[key].index_select(int(side == "down"), keep).contiguous()
            changed.add(key)
    if sum(w.numel() for w in body.values()) != maps.COUNT:
        raise ValueError("Result does not match the physically frozen 5.098% budget")
    return body, changed, rows


def head_sha(tensor):
    return hashlib.sha256(tensor.view(torch.uint8).contiguous().numpy()).hexdigest()


def head_pair(base_path, margin_path, plan):
    donor = plan["registered_margin_head"]
    source = Path(donor["path"]) / MODEL
    verify(source, donor["shards"][MODEL])
    offset, last, (rows, width), _ = overlay.head_extent(base_path)
    row_bytes = 2 * width
    shutil.copyfile(base_path, margin_path)
    with safe_open(source, framework="pt", device="cpu") as reader, margin_path.open("r+b") as f:
        full = reader.get_tensor(HEAD)
        if head_sha(full) != plan["full_head_sha256"][MARGIN]:
            raise ValueError("The complete margin head differs from its frozen physical digest")
        for row in plan["new_head_rows"]:
            actual = full[row["row"]].view(torch.uint8).numpy().tobytes()
            if hashlib.sha256(actual).hexdigest() != row["written_bf16_sha256"]:
                raise ValueError("An audited donor row unexpectedly changed")
            f.seek(offset + row["row"] * row_bytes)
            initial = f.read(row_bytes)
            if hashlib.sha256(initial).hexdigest() != row["source_bf16_sha256"]:
                raise ValueError("The new compact body does not hold the original two-line head row")
            f.seek(-row_bytes, 1)
            f.write(actual)
    if last - offset != rows * row_bytes:
        raise ValueError("Physical output head has unexpected span")
    tested = sorted(row["row"] for row in plan["new_head_rows"])
    with (
        safe_open(base_path, framework="pt", device="cpu") as a,
        safe_open(margin_path, framework="pt", device="cpu") as b,
    ):
        first, second = a.get_tensor(HEAD), b.get_tensor(HEAD)
        changed = (
            (first.view(torch.int16) != second.view(torch.int16)).any(dim=1).nonzero().flatten().tolist()
        )
        if changed != tested or head_sha(second) != plan["full_head_sha256"][MARGIN]:
            raise ValueError("Full physical head pair changed outside its 38 pinned coordinates")
    return tested


def audit(config, dense, body, folders, changed, plan):
    close = {}
    source = Path(plan["dense_math_parent"]["path"])
    for role, folder in folders.items():
        write_json(folder / "config.json", config)
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "generation_config.json",
            "chat_template.jinja",
        ):
            shutil.copyfile(source / name, folder / name)
            verify(folder / name, sha(source / name))
        path = folder / MODEL
        with safe_open(path, framework="pt", device="cpu") as stored:
            names = set(stored.keys())
            if names != set(dense) or len(dense) != 355:
                raise ValueError("Physical tensor names changed from the original dense source")
            for name in sorted(names):
                got = stored.get_tensor(name)
                if name == HEAD:
                    if head_sha(got) != plan["full_head_sha256"][role]:
                        raise ValueError("An exact full output head was not preserved")
                elif not maps.exact(got, body[name] if name in changed else dense[name]):
                    raise ValueError(f"Written Math3.1 tensor differs: {role}/{name}")
        model_sha = sha(path)
        write_json(
            folder / "mapping.json",
            {
                "checkpoint": ".",
                "model_sha256": model_sha,
                "protocol_sha256": sha(LOCK),
                "source_canonical_mask_sha256": sha(maps.MASK),
                "physical_parameters": maps.COUNT,
                "ffn_removed_by_layer": plan["ffn_removed_by_layer"],
                "complete_output_head_sha256": plan["full_head_sha256"][role],
                "target_qk_compensation_seed": plan["compensation_seed"],
            },
        )
        net = load_variable(folder, "cpu")
        got = net.lm_head.weight.detach()
        if (
            sum(w.numel() for w in net.parameters()) != maps.COUNT
            or got.dtype != torch.bfloat16
            or tuple(got.shape) != (100278, maps.WIDTH)
            or head_sha(got) != plan["full_head_sha256"][role]
        ):
            raise ValueError("Ordinary compact loader failed to reproduce the expected checkpoint")
        del net, got
        gc.collect()
        if any(p.is_symlink() or p.stat().st_nlink != 1 for p in folder.iterdir()):
            raise ValueError("Expected independent ordinary checkpoint files")
        normalized = native.model_record(
            {"path": folder, "parameters": maps.COUNT, "shards": {MODEL: model_sha}}
        )
        close[role] = normalized | {
            "path": str(WORK / role),
            "full_head_sha256": plan["full_head_sha256"][role],
            "standalone": True,
            "native_cpu_reload": True,
            "bytes": sum(p.stat().st_size for p in folder.iterdir()),
            "exact_tensor_audit_count": len(dense),
            "absolute_source_non_head_tensors_unchanged": len(dense) - len(changed) - 1,
        }
        print("Cold verified", role, model_sha, flush=True)
    return close


def export(plan, dense_config, topology):
    with (WORK / "build.lease").open("a") as build:
        fcntl.flock(build, fcntl.LOCK_EX)
        if RECEIPT.exists():
            result = READ(RECEIPT)
            verify(LOCK, result["protocol_sha256"])
            for m in result["models"].values():
                verify(Path(m["path"]) / MODEL, m["shards"][MODEL])
            return result
        dense_root = verify_dense(plan["dense_math_parent"])
        dense = read_weights(dense_root)
        if sum(w.numel() for w in dense.values()) != maps.DENSE or any(
            w.dtype != torch.bfloat16 for w in dense.values()
        ):
            raise ValueError("Expected the original dense BF16 parameter inventory")
        if head_sha(dense[HEAD]) != plan["full_head_sha256"][BASE]:
            raise ValueError("Frozen dense two-line full head was not preserved")
        compact_cfg = dense_config | {key: topology[key] for key in (*maps.SIDES, "intermediate_sizes")}
        body, changed, rows = compress(plan, dense, compact_cfg)
        print("GPU7 compensation finished and lease released", flush=True)
        if any((WORK / role).exists() for role in ROLES):
            raise ValueError("Independent export directory already exists without its receipt")
        with TemporaryDirectory(prefix=".math31-tail5098-", dir=WORK) as tmp:
            folders = {role: Path(tmp) / role for role in ROLES}
            for folder in folders.values():
                folder.mkdir(mode=0o700)
            save_file(body, folders[BASE] / MODEL, metadata={"format": "pt"})
            actual = head_pair(folders[BASE] / MODEL, folders[MARGIN] / MODEL, plan)
            models = audit(compact_cfg, dense, body, folders, changed, plan)
            for role, folder in folders.items():
                folder.rename(WORK / role)
        expected_changes = sorted(changed)
        proof = {
            "protocol_sha256": sha(LOCK),
            "canonical_masks_sha256": sha(maps.MASK),
            "models": models,
            "quality_qualified": False,
            "changed_structural_tensors": expected_changes,
            "only_head_rows_differ_between_physical_pair": actual,
            "target_qk_geometry": rows,
            "original_parameters": maps.DENSE,
            "parameters_removed": maps.DENSE - maps.COUNT,
        }
        write_json(RECEIPT, proof)
        return proof


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "export"))
    args = cli.parse_args()
    frozen, target, mask = freeze()
    print(LOCK, sha(LOCK), flush=True)
    if args.stage == "export":
        out = export(frozen, target, mask)
        print(RECEIPT, sha(RECEIPT), list(out["models"]), flush=True)
