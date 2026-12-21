"""Materialize one exact-budget Math3.1 teacher-delta plane control."""

import argparse
import fcntl
import gc
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from drydistill.query_compact import query_weights, read_weights
from drydistill.width_search import load_variable
from scripts import export_olmo31_math31_tail5098 as original
from scripts import select_olmo31_tail5098_delta_planes as selection
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = selection.REPORT, selection.WORK
REGISTER = REPORT / "checkpoints.json"
LOCK = REPORT / "construction.json"
ROLE = selection.ROLE
DEST = WORK / ROLE
READ, MODEL, HEAD = selection.READ, original.MODEL, original.HEAD


def freeze():
    plan, old = selection.freeze()
    mask = READ(selection.MASK)
    verify(selection.LOCK, mask["protocol_sha256"])
    if (
        len(mask["swaps"]) != selection.DOSE
        or len({(x["layer"], x["head"]) for x in mask["swaps"]}) != selection.DOSE
        or mask["removed_and_restored_rows_per_side_each"] != 2 * selection.DOSE
    ):
        raise ValueError("Expected one fixed-dose joint-plane exchange")
    fresh = old | mask["alternative_config"]
    for side in selection.KEYS.values():
        for before, after in zip(old[side], fresh[side], strict=True):
            a, b = [
                np.bincount(np.asarray(row["keep"]) // plan["effective_head_width"], minlength=32)
                for row in (before, after)
            ]
            if (
                not np.array_equal(a, b)
                or before["rank"] != after["rank"]
                or before["diagonal"] != after["diagonal"]
            ):
                raise ValueError("A frozen per-head budget or RMS shape moved")
    pins = (Path(__file__), selection.LOCK, selection.MASK, original.RECEIPT, original.LOCK)
    contract = {
        "pins": {str(path): sha(path) for path in pins},
        "parameters": selection.COUNT,
        "role": ROLE,
        "source_compact": plan["source_compact"],
        "math_dense": plan["math_dense"],
        "head_sha256": plan["head_sha256"],
        "gpu": 7,
        "rms_seed": plan["rms_seed"],
        "paired_swap_count": len(mask["swaps"]),
        "scope": "Rebuild only changed projection and gain weights on the locked joint-plane support. "
        "Use original target-dependent RMS rank and seed. All other BF16 weights remain exact. "
        "No activations, evaluation labels or samples, model forwards, or gradients.",
    }
    if LOCK.exists() and READ(LOCK) != contract:
        raise ValueError("The immutable structural construction changed")
    if not LOCK.exists():
        write_json(LOCK, contract)
    return contract, old, fresh


@torch.inference_mode()
def reconstruct(plan, old, new, dense, state):
    replaced, changes = set(), []
    device = torch.device(f"cuda:{plan['gpu']}")
    lease = original.native.native.official.linear.WORK.parent / f"cuda{device.index}.lease"
    with lease.open("a") as resource:
        fcntl.flock(resource, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        output = dict(state)
        for side, key in selection.KEYS.items():
            for layer, (before, after) in enumerate(zip(old[key], new[key], strict=True)):
                if before == after:
                    continue
                stem = f"model.layers.{layer}.self_attn.{side}"
                w, g = (stem + suffix for suffix in ("_proj.weight", "_norm.weight"))
                full, gain = dense[w].to(device), dense[g].to(device)
                keep = torch.tensor(after["keep"], device=device)
                old_keep = torch.tensor(before["keep"], device=device)
                cut, old_cut = (
                    torch.ones(len(gain), dtype=torch.bool, device=device),
                    torch.ones(len(gain), dtype=torch.bool, device=device),
                )
                cut[keep] = False
                old_cut[old_keep] = False
                packed, updated_gain, order = query_weights(
                    full, gain, cut, after["rank"], plan["rms_seed"] + layer, after["diagonal"]
                )
                if (
                    packed.shape != state[w].shape
                    or not torch.equal(order, keep)
                    or not original.maps.exact(packed[: len(keep)], full[keep])
                    or not original.maps.exact(updated_gain[keep], gain[keep])
                    or torch.count_nonzero(updated_gain[cut])
                    or not torch.isfinite(packed).all()
                ):
                    raise ValueError(
                        f"BF16 active support or RMS compensation changed unexpectedly at {stem}"
                    )
                output[w], output[g] = packed.cpu(), updated_gain.cpu()
                replaced.update((w, g))
                energy = full.float().square().sum(dim=1)
                effective = energy * gain.float().square()
                changes.append(
                    {
                        "layer": layer,
                        "side": side,
                        "old_discard_raw_fraction": float(energy[old_cut].sum() / energy.sum()),
                        "new_discard_raw_fraction": float(energy[cut].sum() / energy.sum()),
                        "old_discard_weighted_fraction": float(effective[old_cut].sum() / effective.sum()),
                        "new_discard_weighted_fraction": float(effective[cut].sum() / effective.sum()),
                    }
                )
        del packed, updated_gain, full, gain, order, keep, old_keep, cut, old_cut, energy, effective
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    if not replaced or sum(w.numel() for w in output.values()) != selection.COUNT:
        raise ValueError("Reconstructed changes do not retain the physical parameter count")
    print("GPU lease released after structural Q/K reconstruction", len(replaced), flush=True)
    return output, sorted(replaced), changes


def export(plan, old, new):
    with (WORK / "export.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if REGISTER.exists():
            registered = READ(REGISTER)
            verify(LOCK, registered["protocol_sha256"])
            verify(DEST / MODEL, registered["models"][ROLE]["shards"][MODEL])
            return
        if DEST.exists():
            raise ValueError("Existing unregistered structural artifact")
        parent = plan["source_compact"]
        compact_dir = Path(parent["path"])
        verify(compact_dir / MODEL, parent["shards"][MODEL])
        for name, digest in parent["metadata"].items():
            verify(compact_dir / name, digest)
        dense_path = original.verify_dense(plan["math_dense"])
        dense, compact = read_weights(dense_path), read_weights(compact_dir)
        output, changed, geometry = reconstruct(plan, old, new, dense, compact)
        del dense
        gc.collect()
        if original.head_sha(output[HEAD]) != plan["head_sha256"]:
            raise ValueError("Published margin output head changed during structural reconstruction")
        with TemporaryDirectory(prefix=".delta-planes-", dir=WORK) as spot:
            path = Path(spot) / ROLE
            path.mkdir(mode=0o700)
            model = path / MODEL
            save_file(output, model, metadata={"format": "pt"})
            digest = sha(model)
            for f in compact_dir.iterdir():
                if f.name in (MODEL, "mapping.json", "config.json"):
                    continue
                if not f.is_file() or f.is_symlink() or f.suffix == ".safetensors":
                    raise ValueError("Unexpected dependency outside the independent native shard")
                shutil.copyfile(f, path / f.name)
                verify(path / f.name, sha(f))
            write_json(path / "config.json", new)
            write_json(
                path / "mapping.json",
                READ(compact_dir / "mapping.json")
                | {
                    "checkpoint": ".",
                    "model_sha256": digest,
                    "teacher_delta_protocol_sha256": sha(LOCK),
                    "teacher_delta_selection_sha256": sha(selection.MASK),
                    "ranked_joint_swaps": selection.DOSE,
                },
            )
            with safe_open(model, framework="pt", device="cpu") as reader:
                names = set(reader.keys())
                if names != set(compact) or len(names) != 355:
                    raise ValueError("Rebuilt inventory differs from the source compact artifact")
                for name in sorted(names):
                    expected = output[name] if name in changed else compact[name]
                    if not original.maps.exact(reader.get_tensor(name), expected):
                        raise ValueError(f"Physical BF16 tensor differs at {name}")
            net = load_variable(path, "cpu")
            if (
                sum(w.numel() for w in net.parameters()) != selection.COUNT
                or original.head_sha(net.lm_head.weight.detach()) != plan["head_sha256"]
            ):
                raise ValueError("Cold-loaded parameter count or unchanged full head differs")
            if any(f.is_symlink() or f.stat().st_nlink != 1 for f in path.iterdir()):
                raise ValueError("Expected independent ordinary checkpoint files")
            record = original.native.model_record(
                {"path": path, "parameters": selection.COUNT, "shards": {MODEL: digest}}
            )
            spec = record | {
                "path": str(DEST),
                "native_cpu_reload": True,
                "standalone": True,
                "full_head_sha256": plan["head_sha256"],
                "exact_tensor_audit_count": 355,
                "unchanged_source_tensors": 355 - len(changed),
                "bytes": sum(f.stat().st_size for f in path.iterdir()),
            }
            path.rename(DEST)
        write_json(
            REGISTER,
            {
                "protocol_sha256": sha(LOCK),
                "selection_sha256": sha(selection.MASK),
                "models": {ROLE: spec},
                "changed_tensors": changed,
                "tensor_geometry": geometry,
                "quality_qualified": False,
            },
        )
        print(REGISTER, sha(REGISTER), spec["shards"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "export"))
    args = parser.parse_args()
    plan, old, new = freeze()
    print(LOCK, sha(LOCK), flush=True)
    if args.stage == "export":
        export(plan, old, new)
