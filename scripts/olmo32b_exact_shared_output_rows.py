"""Store exact BF16 output-row sharing and restore the original inference GEMM."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

import olmo32b_exact_packed_output_anchor as anchor
from audit_olmo32b_rank_role_exchange import exact, verified_checkpoint


base, shared, first, anchors, prior = anchor.base, anchor.shared, anchor.first, anchor.anchors, anchor.prior
load_qk = anchor.packed.load_packed
PARENT, PARENT_REPORT = anchor.OUT / anchor.ROLE, anchor.REPORT / anchor.ROLE
REPORT = anchor.REPORT.with_name("exact_shared_output_rows")
OUT = anchor.OUT.with_name(REPORT.name)
ROLE = "rank128_4096_exact_shared_output_rows"
KEY, MAP, MANIFEST = "lm_head.weight", "output_shared_row_patches.u32le", anchor.MANIFEST
FROZEN = (124, 125, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 28587, 41550,
          92064, 92072, 92073, 92074, 92075, 92076, 92077, 92078, 92079, 92080, 92081,
          92082, 92083, 92084, 92085)
REPRESENTATIVE = 185
REPLACED = tuple(i for i in FROZEN if i != REPRESENTATIVE)
ROWS, WIDTH, PATCHES = 92086, 5120, 643
LIVE_ROWS = ROWS - len(REPLACED)
VALUE_COUNT = LIVE_ROWS * WIDTH
SAVE = len(REPLACED) * WIDTH - PATCHES
TARGET = anchor.TARGET - SAVE
DESCRIPTOR = {"rows": ROWS, "columns": WIDTH, "representative_row": REPRESENTATIVE,
              "tied_rows": list(REPLACED), "absolute_bf16_override_count": PATCHES,
              "coordinates": MAP, "encoding": "flattened_replaced_rows_u32le"}


def runs():
    left = 0
    for right in (*REPLACED, ROWS):
        if left < right:
            yield left, right
        left = right + 1


def coordinates(raw):
    if len(raw) != 4 * PATCHES:
        raise ValueError("Unexpected exact row patch coordinate byte count")
    idx = torch.from_numpy(np.frombuffer(raw, dtype="<u4").astype(np.int64))
    if not idx.diff().gt(0).all() or idx[0] < 0 or idx[-1] >= len(REPLACED) * WIDTH:
        raise ValueError("Patch indices must be unique, sorted and within the replaced rows")
    return idx


def expand(packed, idx):
    if packed.dtype != torch.bfloat16 or packed.shape != (VALUE_COUNT + PATCHES,):
        raise ValueError("Unexpected physical shared-row BF16 array")
    kept = packed[:VALUE_COUNT].view(LIVE_ROWS, WIDTH)
    offsets = packed[VALUE_COUNT:]
    restored = kept.new_empty((ROWS, WIDTH))
    head = 0
    for start, end in runs():
        restored[start:end].copy_(kept[head:head + end - start])
        head += end - start
    siblings = restored[REPRESENTATIVE].expand(len(REPLACED), -1).clone()
    siblings.flatten().index_copy_(0, idx.to(packed.device), offsets)
    restored.index_copy_(0, torch.tensor(REPLACED, device=packed.device), siblings)
    return restored


class SharedOutputRows(anchor.PackedAnchorReadout):
    """Use a read-only dense slab with live parameters aliased to untied slices."""

    def materialize(self, idx):
        weights = self._parameters.pop("weight")
        dense = expand(weights, idx)
        self.register_buffer("weight", dense, persistent=False)
        self.live_rows = nn.ParameterList(
            nn.Parameter(dense[a:b], requires_grad=False) for a, b in runs()
        )
        self.overrides = nn.Parameter(weights[VALUE_COUNT:].clone(), requires_grad=False)
        if any(section.untyped_storage().data_ptr() != self.weight.untyped_storage().data_ptr()
               for section in self.live_rows):
            raise ValueError("Reconstructed readout unexpectedly duplicates ordinary GPU weight storage")


def partition():
    index = base.read(PARENT / first.INDEX)["weight_map"]
    with safe_open(PARENT / index[KEY], framework="pt", device="cpu") as reader:
        weight = reader.get_tensor(KEY)
        if weight.shape != (ROWS, WIDTH) or weight.dtype != torch.bfloat16:
            raise ValueError("Unexpected source output table")
        bits = weight.view(torch.int16)
        prefix = np.ascontiguousarray(bits[:, :16].numpy()).view("V32").reshape(-1)
        _, inv, counts = np.unique(prefix, return_inverse=True, return_counts=True)
        winners = np.flatnonzero(inv == int(counts.argmax())).tolist()
        if tuple(winners) != FROZEN or np.count_nonzero(counts > 1) != 1:
            raise ValueError("Frozen BF16 prefix group changed")
        group = bits[FROZEN, :]
        discord = group[None, :, :].ne(group[:, None, :]).sum(2).sum(1)
        if FROZEN[int(discord.argmin())] != REPRESENTATIVE:
            raise ValueError("Exact median row changed")
        tiles = weight[REPLACED, :]
        patch = tiles.view(torch.int16).ne(bits[REPRESENTATIVE])
        spots = patch.flatten().nonzero().flatten()
        live = torch.ones(ROWS, dtype=torch.bool)
        live[list(REPLACED)] = False
        values = torch.cat((weight[live].flatten(), tiles[patch]))
        if len(spots) != PATCHES:
            raise ValueError("Frozen exact patch inventory changed")
        metadata = spots.numpy().astype("<u4").tobytes()
        if not exact(expand(values, coordinates(metadata)), weight):
            raise ValueError("BF16 reconstruction is not bit exact")
    return values, metadata


def freeze(devices):
    qualified = anchor.REPORT / "outcome.json"
    if (base.read(qualified) != {"selected": anchor.ROLE, "independent_pass": True,
                                "original_utility": "pass", "finished": True} or
            base.read(PARENT / MANIFEST)["physical_parameters"] != anchor.TARGET):
        raise ValueError("Expected the last fully qualified structural checkpoint")
    source = anchor.REPORT / "protocol.json"
    files = (Path(__file__), Path(anchor.__file__), Path(anchor.packed.__file__), qualified, source,
             PARENT / MANIFEST, PARENT / first.INDEX, PARENT / first.LAYOUT, shared.REPORT / "protocol.json")
    plan = {
        "source_sha256": {str(path): shared.sha256(path) for path in files},
        "parent": str(PARENT), "devices": list(map(str, devices)),
        "physical_parent_parameters": anchor.TARGET, "physical_parameters": TARGET,
        "after_fixed_deduplication": DESCRIPTOR, "parameters_saved": SAVE,
        "new_calibration_forwards": 0, "new_corpus_scans": 0,
        "native_archive_parity_only": base.read(source)["native_archive_parity_only"],
        "rule": "One non-singleton exact 16-coordinate bit-prefix group in the qualified dense BF16 "
                "output table. Choose its observed minimum-total-Hamming exemplar, break ties by physical ID. "
                "Replace sibling rows by the exemplar plus their exact absolute nonidentical BF16 overrides. "
                "All output IDs and original GEMM operand order remain fixed after bitwise reconstruction.",
        "gate": "Require exact reconstruction of every dense output row and all unchanged weights. "
                "Native archived logits and signed head probes must be fully bitwise equal. "
                "Rerun all original development, independent and 5,994 utility records at the original thresholds.",
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        initial = base.read(lock)
        if initial != plan:
            repair = base.read(REPORT / "runtime_repair.json")
            source = str(Path(__file__))
            frozen = initial["source_sha256"][source]
            replacement = plan["source_sha256"][source]
            restored = plan | {"source_sha256": plan["source_sha256"] | {source: frozen}}
            if (restored != initial or repair["protocol_sha256"] != shared.sha256(lock)
                    or repair["original_source_sha256"] != frozen or repair["new_source_sha256"] != replacement
                    or repair["manifest_sha256"] != shared.sha256(OUT / ROLE / MANIFEST)):
                raise ValueError("Exact shared-row protocol or pre-scoring launch remedy changed")
        return initial
    else:
        shared.save(lock, plan)
    return plan


def build():
    packed, index_bytes = partition()
    package = OUT / ROLE
    if not package.exists():
        stage = OUT / "staging"
        checkpoint = stage / ROLE
        if not checkpoint.exists():
            widths = base.read(PARENT / "overlay.json")["ffn_widths"]
            with patch.multiple(prior.previous.exporter, PARENT=PARENT, OUT=stage, ROLE=ROLE):
                prior.previous.exporter.export({"parameters": TARGET}, {KEY: packed}, widths)
        (checkpoint / MAP).write_bytes(index_bytes)
        manifest = base.read(checkpoint / MANIFEST)
        manifest["files"][MAP] = shared.sha256(checkpoint / MAP)
        shared.save(checkpoint / MANIFEST, manifest | {"exact_shared_output_rows": DESCRIPTOR})
        checkpoint.rename(package)
    manifest = base.read(package / MANIFEST)
    index = base.read(package / first.INDEX)["weight_map"]
    if manifest["exact_shared_output_rows"] != DESCRIPTOR or (package / MAP).read_bytes() != index_bytes:
        raise ValueError("Serialized shared-row metadata changed")
    with safe_open(package / index[KEY], framework="pt", device="cpu") as reader:
        if not exact(reader.get_tensor(KEY), packed):
            raise ValueError("Serialized exact row values differ from the frozen source")
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                "manifest_sha256": shared.sha256(package / MANIFEST), "changed_tensors": [KEY],
                "rewritten_shards": [index[KEY]], "map_sha256": manifest["files"][MAP]})


def audit():
    path = OUT / ROLE
    manifest = base.read(path / MANIFEST)
    old_manifest = base.read(PARENT / MANIFEST)
    receipt = base.read(REPORT / "construction.json")
    if (receipt["manifest_sha256"] != shared.sha256(path / MANIFEST) or
            receipt["protocol_sha256"] != shared.sha256(REPORT / "protocol.json") or
            manifest["files"].keys() != old_manifest["files"].keys() | {MAP}):
        raise ValueError("Unexpected physical archive manifest")
    with ExitStack() as scope:
        old, new = verified_checkpoint(PARENT, scope), verified_checkpoint(path, scope)
        if old.index != new.index or new.parameter_count() != TARGET or old.parameter_count() != anchor.TARGET:
            raise ValueError("Physical logical map or parameter count changed")
        if not exact(old.tensor(KEY), expand(new.tensor(KEY), coordinates((path / MAP).read_bytes()))):
            raise ValueError("Dense output rows did not round trip bitwise")
        shard = old.index[KEY]
        others = [name for name in old.shards[shard].keys() if name != KEY]
        if any(not exact(new.tensor(name), old.tensor(name)) for name in others):
            raise ValueError("Unrelated output tensors changed")
        inherited = set(old_manifest["files"]) - {shard, first.INDEX, "overlay.json"}
        if any(old_manifest["files"][name] != manifest["files"][name] or
               not (PARENT / name).samefile(path / name) for name in inherited):
            raise ValueError("An unaffected checkpoint file changed")
        for name in (shard, first.INDEX, "overlay.json", MAP):
            if shared.sha256(path / name) != manifest["files"][name]:
                raise ValueError("Candidate manifest hash mismatch")
    sizes = {label: sum(f.stat().st_size for f in folder.iterdir() if f.is_file())
             for label, folder in (("parent", PARENT), ("candidate", path))}
    shared.save(REPORT / "physical_audit.json", {"construction_sha256": shared.sha256(REPORT / "construction.json"),
                "physical_parameters": TARGET, "removed_parameters": SAVE, "raw_bf16_bytes_removed": 2 * SAVE,
                "coordinate_map_bytes": (path / MAP).stat().st_size, "bundles_bytes": sizes,
                "bytes_saved": sizes["parent"] - sizes["candidate"], "inherited_files": len(inherited),
                "other_output_tensors_bit_exact": len(others), "dense_weight_bits_reconstructed": ROWS * WIDTH})


def load_candidate(folder, devices):
    manifest = base.read(folder / MANIFEST)
    if manifest.get("exact_shared_output_rows") != DESCRIPTOR:
        raise ValueError("Unexpected shared output row representation")
    for name in (MAP, anchor.MASK):
        if shared.sha256(folder / name) != manifest["files"][name]:
            raise ValueError("An exact output metadata asset no longer matches the checkpoint")
    idx = coordinates((folder / MAP).read_bytes())
    if manifest.get("exact_packed_output_anchor") != anchor.DESCRIPTOR:
        raise ValueError("The original exact gain storage must be preserved")
    keep = anchor.recover((folder / anchor.MASK).read_bytes())
    with patch.object(anchors, "AnchoredReadout", side_effect=lambda v, r, a: SharedOutputRows(v, r, a, keep)):
        model = load_qk(folder, devices)
    model.lm_head.materialize(idx)
    if sum(v.numel() for v in model.parameters()) != TARGET:
        raise ValueError("The loader changed the physical logical parameter count")
    return model


@torch.inference_mode()
def witness(model, plan):
    head = model.lm_head
    index = base.read(PARENT / first.INDEX)["weight_map"]
    with safe_open(PARENT / index[KEY], framework="pt", device="cpu") as reader:
        raw = reader.get_tensor(KEY)
        if not exact(head.weight.detach().cpu(), raw):
            raise ValueError("Native materialized output table is not bit exact")
        reference = raw.to(head.weight.device)
    dense_anchor = head.dense_anchor()
    packed, metadata = anchor.partition()
    old_gain = torch.zeros(anchor.SHAPE, dtype=torch.bfloat16).masked_scatter_(anchor.recover(metadata), packed)
    if not exact(dense_anchor.detach().cpu(), old_gain):
        raise ValueError("The preceding exact anchor representation changed")
    values = {f"lm_head.{name}": getattr(head, name) for name in ("basis", "coefficients", "bias")}
    original = anchor.DenseHead(values | {KEY: reference, anchor.KEY: dense_anchor}, head.logical_rows, head.ancestors)
    evidence = {}
    for name, rows in plan["native_archive_parity_only"].items():
        ids = torch.tensor(rows, device=model.get_input_embeddings().weight.device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        after = head(hidden)
        if not exact(original(hidden), after):
            raise ValueError("Exact shared rows changed an actual native logit bit")
        evidence[name] = {"positions": ids.numel(), "complete_logits_bit_identical": after.numel()}
    samples = torch.arange(7 * WIDTH, device=head.weight.device, dtype=torch.float32).reshape(7, WIDTH)
    probe = ((samples % 29 - 14) / 16).to(torch.bfloat16)
    probe[0].zero_()
    actual = head(probe)
    if not exact(original(probe), actual):
        raise ValueError("An exact signed-head probe changed")
    shared.save(REPORT / "native_exact_witness.json", {"shape": [ROWS, WIDTH], "identical_dense_weight_bits": ROWS * WIDTH,
                "actual_contexts": evidence, "signed_head_logits": actual.numel(),
                "readout_weights_share_one_gpu_slab": True, "new_calibration_forwards": 0})


def run(plan, devices):
    if (REPORT / "outcome.json").exists() and base.read(REPORT / "outcome.json")["finished"]:
        return
    if not (REPORT / "construction.json").exists():
        build()
    if not (REPORT / "physical_audit.json").exists():
        audit()
    with patch.multiple(anchor.packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                        load_packed=load_candidate, witness=witness):
        anchor.packed.run(plan, devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "audit"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    torch.set_num_threads(5)
    frozen = freeze(devices)
    print("Frozen exact shared output rows", shared.sha256(REPORT / "protocol.json"), TARGET, flush=True)
    if args.stage == "audit":
        audit()
    elif args.stage == "run":
        with ExitStack() as scope:
            for path in (REPORT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
                lock = scope.enter_context(path.open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(frozen, devices)
