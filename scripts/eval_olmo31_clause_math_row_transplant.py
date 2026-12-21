"""Transplant the previously frozen physical fence row into intact Math3.1."""

import argparse
import fcntl
import hashlib
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors import safe_open

from scripts import eval_olmo31_clause_official_boundary as official
from scripts.export_olmo31_entry_readout_physical import CHUNK, INDEX, SIDECARS, header
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo31_causal_ffn_pair_writeback import dose, reverse_match

boundary, base = official.boundary, official.boundary.base
REPORT = boundary.REPORT / "math_row_transplant"
WORK = boundary.WORK / REPORT.name
LOCK, BUILD = REPORT / "protocol.json", REPORT / "construction.json"
READ = boundary.READ
KEY = "lm_head.weight"
ROLES = ("math_forward", "math_reverse")
SHAPE = (100_278, 4_096)
FORMATS = official.NEW
AUTHOR = ("development", "independent")
PANELS = {"author": (boundary.ROWS, boundary.LOCK), "official": (official.ROWS, official.LOCK)}
SOURCES = ("math31", "fusion_parent", "fusion_unrestricted")


def shape_check(rows, probe):
    for cohort, formats in rows.items():
        left, right = (formats[name] for name in FORMATS)
        if not left or [row["id"] for row in left] != [row["id"] for row in right]:
            raise ValueError(f"Underlying case IDs differ by wording in {cohort}")
        if len(left) != len({row["id"] for row in left}):
            raise ValueError(f"Repeated underlying case in {cohort}")
        for row in left:
            # The only flagged question is the reviewed toy list sort at every third index.
            reviewed_sort = row["id"] == "HumanEval/33" and "def sort_third(l: list)" in row["question"]
            if probe.outside_scope(row["question"]) and not reviewed_sort:
                raise ValueError(f"Unreviewed task in {cohort}/{row['id']}")


def freeze():
    parent, author = boundary.freeze()
    _, public = official.freeze()
    if LOCK.exists():
        p = READ(LOCK)
        for file, digest in p["pins"].items():
            verify(file, digest)
        return parent, p
    probe = official.EVAL.native.official.linear.controls.panel.probe.safety
    counts = {}
    for label, (path, _) in PANELS.items():
        rows = READ(path)
        shape_check(rows, probe)
        counts[label] = {cohort: len(forms[FORMATS[0]]) for cohort, forms in rows.items()}
    registered = AUTHOR == tuple(READ(boundary.ROWS)) and tuple(READ(official.ROWS)) == ("official",)
    if not registered or parent["target"] != 74694 or parent["batch"] != 8:
        raise ValueError("Expected the frozen opening-row model and identical scorer packets")
    if any(author["models"][role] != public["models"][role] for role in SOURCES):
        raise ValueError("Source model manifests differ across frozen evaluations")
    author_roles = tuple(boundary.ROLES)
    author_receipts = tuple(
        boundary.REPORT / f"{role}_{cohort}_{form}.json"
        for role in author_roles for cohort in AUTHOR for form in FORMATS
    )
    scripts = (Path(__file__), Path(boundary.__file__), Path(official.__file__), Path(base.__file__),
               Path(official.EVAL.native.__file__), Path("scripts/export_olmo31_entry_readout_physical.py"),
               Path("scripts/olmo31_causal_ffn_pair_writeback.py"))
    extra = tuple(item for pair in PANELS.values() for item in pair)
    math_path = Path(author["models"]["math31"]["path"])
    sidecars = {name: sha(math_path / name) for name in SIDECARS if (math_path / name).is_file()}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    p = {"pins": {str(f): sha(f) for f in (*scripts, *extra, *author_receipts)},
         "sources": {r: author["models"][r] for r in SOURCES}, "parameter_count": parent["parameters"],
         "math_sidecars": sidecars, "row_key": KEY, "row_id": parent["target"], "counts": counts,
         "formats": FORMATS, "batch": parent["batch"], "draws": 30_000, "seed": 580231,
         "shapes": {"author": author["shape"], "official": public["shape"]},
         "maximum_reverse_relative_energy_error": .0025,
         "scope": "No new calibration. The BF16-realized fusion recipient difference supplies the only "
                  "direction. Add at unit scale to the original Math3.1 row and round to BF16 once. "
                  "The negative uses only a scalar from the weight-only BF16 squared-dose matching "
                  "rule. Assess both frozen author panels first and then the already frozen official "
                  "two-break panel with these exact two arms. The old author arms serve paired diagnostics. "
                  "The other official evaluator outputs are not loaded. Code correctness is primary; "
                  "correctness with native EOS is reported separately."}
    write_json(LOCK, p)
    return parent, p


def head(path, token):
    start, tensors = header(path)
    entry = tensors[KEY]
    if (tuple(entry["shape"]) != SHAPE or entry["dtype"] != "BF16" or not 0 <= token < SHAPE[0]):
        raise ValueError("Output head no longer has the identical BF16 coordinate shape")
    return start, tensors, start + entry["data_offsets"][0] + token * SHAPE[1] * 2


def row(path, token):
    with safe_open(path, framework="pt", device="cpu") as reader:
        return reader.get_slice(KEY)[token]


def bf16_bytes(t):
    return t.contiguous().view(torch.int16).numpy().tobytes()


def physical_audit(reference, arms, offset, payloads, reference_sha):
    paths = {"source": reference, **arms}
    size = reference.stat().st_size
    if any(p.stat().st_size != size for p in paths.values()):
        raise ValueError("File size changed during one-row surgery")
    width = SHAPE[1] * 2
    hashes = {name: hashlib.sha256() for name in paths}
    with ExitStack() as stack:
        streams = {name: stack.enter_context(path.open("rb")) for name, path in paths.items()}

        def read_block(n):
            block = {name: stream.read(n) for name, stream in streams.items()}
            if any(len(data) != n for data in block.values()):
                raise ValueError("Unexpected EOF while auditing")
            for name, data in block.items():
                hashes[name].update(data)
            return block

        for end in (offset, size):
            while streams["source"].tell() < end:
                block = read_block(min(CHUNK, end - streams["source"].tell()))
                if any(block[name] != block["source"] for name in arms):
                    raise ValueError("Readout capsule changed bytes outside the target row")
            if end == offset:
                physical = read_block(width)
                if any(physical[name] != payloads[name] for name in arms):
                    raise ValueError("Target row bytes differ from the exact registered BF16 calculation")
    if hashes["source"].hexdigest() != reference_sha:
        raise ValueError("The original shard fails its frozen manifest")
    return {name: hashes[name].hexdigest() for name in arms}, size - width


def row_stats(base_row, donor_delta, proposed):
    movement = proposed.double() - base_row.double()
    norm = movement.norm()
    return {"changed_coordinates": int((proposed.view(torch.int16) != base_row.view(torch.int16)).sum()),
            "squared_energy": norm.square().item(), "projection_cosine_on_donor": float(
                movement.dot(donor_delta.double()) / (norm * donor_delta.double().norm()))}


def export(p):
    if BUILD.exists():
        receipt = READ(BUILD)
        verify(LOCK, receipt["protocol_sha256"])
        return receipt
    models = p["sources"]
    tok = p["row_id"]
    donor_paths = {role: Path(models[role]["path"]) / "model.safetensors"
                   for role in ("fusion_parent", "fusion_unrestricted")}
    d_base, d_edit = donor_paths.values()
    start, inventory, offset = head(d_base, tok)
    other_start, other_inventory, other_offset = head(d_edit, tok)
    if (start, inventory, offset) != (other_start, other_inventory, other_offset):
        raise ValueError("The original fusion and its readout edit have different physical layouts")
    fusion_parent, fusion_fitted = row(d_base, tok), row(d_edit, tok)
    donor_proof, donor_unchanged_bytes = physical_audit(
        d_base, {"fitted": d_edit}, offset, {"fitted": bf16_bytes(fusion_fitted)},
        models["fusion_parent"]["shards"][d_base.name],
    )
    if donor_proof["fitted"] != models["fusion_unrestricted"]["shards"][d_edit.name]:
        raise ValueError("The source fitted readout does not match the prior BF16 receipt")

    original = Path(models["math31"]["path"]).resolve()
    math_shards = models["math31"]["shards"]
    weight_index = READ(original / INDEX)["weight_map"]
    target_file = weight_index[KEY]
    _, _, output_offset = head(original / target_file, tok)
    names = {key: filename for filename in math_shards for key in header(original / filename)[1]}
    if names != weight_index or len(names) != len(inventory):
        raise ValueError("Original Math3.1 manifest has a different checkpoint inventory")
    if sum(math.prod(entry["shape"]) for filename in math_shards
           for entry in header(original / filename)[1].values()) != p["parameter_count"]:
        raise ValueError("Original Math3.1 manifest has a different parameter count")
    if any(sha(original / name) != digest for name, digest in p["math_sidecars"].items()):
        raise ValueError("Original config/tokenizer assets changed")
    base_row = row(original / target_file, tok)
    delta = fusion_fitted.float() - fusion_parent.float()
    if not torch.isfinite(delta).all() or delta.norm().item() == 0:
        raise ValueError("The frozen additive row has no finite, nonempty direction")
    forward = (base_row.float() + delta).bfloat16()
    forward_dose = dose(base_row, forward)
    reverse, scale = reverse_match(base_row, delta, forward_dose, 1.)
    relative = abs(dose(base_row, reverse) / forward_dose - 1.)
    if relative > p["maximum_reverse_relative_energy_error"]:
        raise ValueError("The physical reverse missed the frozen BF16 energy tolerance")
    tensors = dict(zip(ROLES, (forward, reverse), strict=True))
    payloads = {role: bf16_bytes(value) for role, value in tensors.items()}
    stats = {role: row_stats(base_row, delta, value) for role, value in tensors.items()}
    if not stats["math_forward"]["projection_cosine_on_donor"] > 0 or not stats["math_reverse"]["projection_cosine_on_donor"] < 0:
        raise ValueError("A physical arm points to the wrong side of the donor direction")
    unchanged_shards = {name: digest for name, digest in math_shards.items() if name != target_file}
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda item: verify(original / item[0], item[1]), unchanged_shards.items()))
    with TemporaryDirectory(dir=WORK) as scratch:
        final = {role: WORK / role for role in ROLES}
        stage = {role: final[role] if final[role].exists() else Path(scratch) / role for role in ROLES}
        for role, root in stage.items():
            if root == final[role]:
                continue
            root.mkdir()
            for name in p["math_sidecars"]:
                shutil.copyfile(original / name, root / name)
            for name in unchanged_shards:
                (root / name).symlink_to(original / name)
            shutil.copyfile(original / target_file, root / target_file)
            with (root / target_file).open("r+b") as out:
                out.seek(output_offset)
                if out.write(payloads[role]) != len(payloads[role]):
                    raise OSError("Short BF16 row write")
        materialized, untouched = physical_audit(
            original / target_file, {role: root / target_file for role, root in stage.items()},
            output_offset, payloads, math_shards[target_file],
        )
        for role, root in stage.items():
            if bf16_bytes(row(root / target_file, tok)) != payloads[role]:
                raise ValueError("The official safetensors loader does not reproduce the physical row")
            for name, digest in p["math_sidecars"].items():
                verify(root / name, digest)
            for name in unchanged_shards:
                if (root / name).resolve() != original / name:
                    raise ValueError("An unchanged shard does not link to the verified original")
            if root != final[role]:
                root.rename(final[role])
    specs = {role: {"path": str(root), "shards": unchanged_shards | {target_file: materialized[role]},
                    "parameters": p["parameter_count"], "changed_keys": [KEY],
                    "changed_row": tok, "identical_other_tensors": len(names) - 1} for role, root in final.items()}
    receipt = {
        "protocol_sha256": sha(LOCK), "artifacts": specs, "frozen_row_shape": SHAPE,
        "changed_shard": target_file, "row_offset_in_changed_shard": output_offset,
        "bytes_verified_outside_math_row_in_changed_shard": untouched,
        "bytes_verified_outside_source_row_in_donor_shard": donor_unchanged_bytes,
        "unchanged_math_shards": unchanged_shards, "reverse_scale": scale, "reverse_energy_error": relative,
        "row_energy": stats, "donor_energy": dose(fusion_parent, fusion_fitted),
        "math_row_equals_fusion_parent": bf16_bytes(base_row) == bf16_bytes(fusion_parent),
        "forward_row_equals_fitted_donor": bf16_bytes(forward) == bf16_bytes(fusion_fitted),
    }
    write_json(BUILD, receipt)
    print("Verified frozen physical rows", stats, "reverse relative energy error", relative, flush=True)
    return receipt


def run(parent, p, panel, role, gpu):
    artifact = READ(BUILD)
    verify(LOCK, artifact["protocol_sha256"])
    parent = parent | {"fixed": parent["fixed"] | artifact["artifacts"]}
    output, raw = REPORT / panel, WORK / panel
    output.mkdir(exist_ok=True)
    raw.mkdir(exist_ok=True, mode=0o700)
    lease = base.shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as holder, patch.multiple(
        base, REPORT=output, WORK=raw, LOCK=LOCK, ROWS=PANELS[panel][0],
    ):
        fcntl.flock(holder, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        base.run(parent, {"shape": p["shapes"][panel]}, role, device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "export", *ROLES))
    cli.add_argument("--panel", choices=tuple(PANELS), default="author")
    cli.add_argument("--gpu", type=int, choices=(4, 5))
    args = cli.parse_args()
    parent, plan = freeze()
    if args.action == "freeze":
        print(sha(LOCK), plan["counts"], flush=True)
    elif args.action == "export":
        with (WORK / "export.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            export(plan)
    elif args.gpu != dict(zip(ROLES, (4, 5), strict=True))[args.action]:
        cli.error("Register the forward role on GPU4 and the reverse role on GPU5")
    else:
        run(parent, plan, args.panel, args.action, args.gpu)
