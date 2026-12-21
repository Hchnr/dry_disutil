"""Omit positive-zero output anchor gains without changing the native head arithmetic."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

import olmo32b_exact_packed_qk_gain as packed
from audit_olmo32b_rank_role_exchange import exact, verified_checkpoint


base, shared, first, anchors, prior = packed.base, packed.shared, packed.first, packed.anchors, packed.prior
PARENT = packed.OUT / packed.ROLE
PARENT_REPORT = packed.REPORT / packed.ROLE
REPORT = packed.REPORT.with_name("exact_packed_output_anchor")
OUT = packed.OUT.with_name(REPORT.name)
ROLE = "rank128_4096_exact_output_anchor"
MANIFEST = packed.MANIFEST
KEY = "lm_head.anchor_gains"
MASK = "output_anchor_positive_zero.bitmap"
SHAPE = (8192, 4)
SAVE = 3631
TARGET = packed.TARGET - SAVE
DESCRIPTOR = {"bitmap_file": MASK, "shape": list(SHAPE), "bitorder": "little", "omit": "+0_BF16"}
DenseHead = anchors.AnchoredReadout
load_qk = packed.load_packed


class PackedAnchorReadout(DenseHead):
    def __init__(self, values, rows, ancestry, keep):
        super().__init__(values, rows, ancestry)
        self.register_buffer("anchor_keep", keep.to(rows.device), persistent=False)

    def dense_anchor(self):
        dense = self.anchor_gains.new_zeros(self.anchor_keep.shape)
        return dense.masked_scatter_(self.anchor_keep, self.anchor_gains)

    def forward(self, hidden):
        dense = F.linear(hidden, self.weight)
        low = F.linear(F.linear(hidden, self.basis), self.coefficients)
        gathered = dense.index_select(-1, self.ancestors.flatten()).unflatten(-1, self.ancestors.shape)
        anchor = (gathered.float() * self.dense_anchor().float()).sum(-1)
        tail = (low.float() + anchor + self.bias.float()).to(dense.dtype)
        return torch.cat((dense, tail), -1).index_select(-1, self.logical_rows)


def recover(bitmap):
    bits = np.unpackbits(np.frombuffer(bitmap, dtype=np.uint8), bitorder="little")
    if len(bits) != SHAPE[0] * SHAPE[1] or int(bits.sum()) != len(bits) - SAVE:
        raise ValueError("Output anchor mask length or live count differs")
    return torch.from_numpy(bits.astype(bool).reshape(SHAPE))


def partition():
    index = base.read(PARENT / first.INDEX)["weight_map"]
    with safe_open(PARENT / index[KEY], framework="pt", device="cpu") as shard:
        raw = shard.get_tensor(KEY)
        if raw.dtype != torch.bfloat16 or raw.shape != SHAPE or not raw.isfinite().all():
            raise ValueError("Expected the frozen BF16 native output gain array")
        keep = raw.view(torch.int16).ne(0)
        bitmap = np.packbits(keep.numpy(), bitorder="little").tobytes()
        values = raw[keep].contiguous()
        if not exact(torch.zeros_like(raw).masked_scatter_(recover(bitmap), values), raw):
            raise ValueError("A signed zero or nonzero anchor value changed")
    return values, bitmap


def freeze(devices):
    qualified = packed.REPORT / "outcome.json"
    source = packed.REPORT / "protocol.json"
    if (base.read(qualified) != {"selected": packed.ROLE, "independent_pass": True,
                                "original_utility": "pass", "finished": True} or
            base.read(PARENT / MANIFEST)["physical_parameters"] != packed.TARGET):
        raise ValueError("Expected the fully qualified original packed 32B artifact")
    parent_probe = base.read(source)["native_archive_parity_only"]
    files = (Path(__file__), Path(packed.__file__), Path(anchors.__file__), qualified, source,
             PARENT / MANIFEST, PARENT / first.INDEX, PARENT / first.LAYOUT, shared.REPORT / "protocol.json")
    plan = {"source_sha256": {str(f): shared.sha256(f) for f in files}, "devices": list(map(str, devices)),
            "parent": str(PARENT), "physical_parent_parameters": packed.TARGET, "physical_parameters": TARGET,
            "removed_positive_zero_values": SAVE, "bitmap_bytes": SHAPE[0] * SHAPE[1] // 8,
            "new_corpus_scans": 0, "new_calibration_forwards": 0, "native_archive_parity_only": parent_probe,
            "rule": "Store only BF16 gains whose Int16 bit pattern is nonzero, row-major. Use a little-endian "
                    "one-bit live mask per slot. Preserve the original BF16 gains including negative zero, the "
                    "output references, all logical rows and the full BF16/FP32 head operation order. Expand to "
                    "the original gain shape in a temporary tensor only; persist no duplicate dense weights.",
            "gate": "Compare every reconstructed gain bit and every other original weight bit, check complete "
                    "native vocabulary logits against original dense-gain head on fixed archived states and direct "
                    "head probes. Rerun original native development and cache/uncached generation; if admitted, all "
                    "original independent panels and original 60 Wiki and 5,934 utility samples."}
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The exact output-anchor protocol changed")
    else:
        shared.save(lock, plan)
    return plan


def build():
    values, bitmap = partition()
    path = OUT / ROLE
    if not path.exists():
        stage = OUT / "staging"
        checkpoint = stage / ROLE
        if not checkpoint.exists():
            widths = base.read(PARENT / "overlay.json")["ffn_widths"]
            with patch.multiple(prior.previous.exporter, PARENT=PARENT, OUT=stage, ROLE=ROLE):
                prior.previous.exporter.export({"parameters": TARGET}, {KEY: values}, widths)
        (checkpoint / MASK).write_bytes(bitmap)
        manifest = base.read(checkpoint / MANIFEST)
        manifest["files"][MASK] = shared.sha256(checkpoint / MASK)
        shared.save(checkpoint / MANIFEST, manifest | {"exact_packed_output_anchor": DESCRIPTOR})
        checkpoint.rename(path)
    index = base.read(path / first.INDEX)["weight_map"]
    if (path / MASK).read_bytes() != bitmap:
        raise ValueError("Serialized bitmap differs from the frozen source")
    with safe_open(path / index[KEY], framework="pt", device="cpu") as reader:
        if not exact(reader.get_tensor(KEY), values):
            raise ValueError("Serialized live gains differ from the frozen source")
    shared.save(REPORT / "construction.json", {"protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                "manifest_sha256": shared.sha256(path / MANIFEST), "changed_tensors": [KEY],
                "rewritten_shards": [index[KEY]], "bitmap_sha256": shared.sha256(path / MASK)})


def audit():
    path = OUT / ROLE
    src = base.read(PARENT / MANIFEST)
    dst = base.read(path / MANIFEST)
    if src["files"].keys() | {MASK} != dst["files"].keys() or dst["exact_packed_output_anchor"] != DESCRIPTOR:
        raise ValueError("Missing original file or unexpected additional archive asset")
    with ExitStack() as scope:
        old, new = verified_checkpoint(PARENT, scope), verified_checkpoint(path, scope)
        if old.index != new.index or new.parameter_count() != TARGET or old.parameter_count() - TARGET != SAVE:
            raise ValueError("Physical shape or count differs")
        assert new.tensor(KEY).dtype == torch.bfloat16
        restored = torch.zeros(SHAPE, dtype=torch.bfloat16).masked_scatter_(recover((path / MASK).read_bytes()),
                                                                            new.tensor(KEY))
        if not exact(restored, old.tensor(KEY)):
            raise ValueError("The on-disk array does not exactly restore all positive and negative gains")
        head_shard = old.index[KEY]
        tensors = [name for name in old.shards[head_shard].keys() if name != KEY]
        if any(not exact(new.tensor(name), old.tensor(name)) for name in tensors):
            raise ValueError("Unrelated output head tensors changed")
        inherited = set(src["files"]) - {head_shard, first.INDEX, "overlay.json"}
        if any(src["files"][name] != dst["files"][name] or not (PARENT / name).samefile(path / name)
               for name in inherited):
            raise ValueError("An unaffected model file changed")
        for name in (head_shard, first.INDEX, "overlay.json", MASK):
            if shared.sha256(path / name) != dst["files"][name]:
                raise ValueError("Checkpoint hash does not match the export manifest")
    size = lambda folder: sum(f.stat().st_size for f in folder.iterdir() if f.is_file())
    shared.save(REPORT / "physical_audit.json", {"construction_sha256": shared.sha256(REPORT / "construction.json"),
                "physical_parameters": TARGET, "removed_parameters": SAVE, "raw_bf16_bytes_removed": SAVE * 2,
                "mask_bytes_added": (path / MASK).stat().st_size, "parent_bundle_bytes": size(PARENT),
                "candidate_bundle_bytes": size(path), "inherited_files": len(inherited),
                "other_output_tensors_bit_exact": len(tensors), "gain_values_bit_exact_on_reconstruction": restored.numel()})


def load_candidate(folder, devices):
    folder = Path(folder)
    manifest = base.read(folder / MANIFEST)
    if manifest.get("exact_packed_output_anchor") != DESCRIPTOR or shared.sha256(folder / MASK) != manifest["files"][MASK]:
        raise ValueError("Invalid exact output anchor representation")
    keep = recover((folder / MASK).read_bytes())
    with patch.object(anchors, "AnchoredReadout", side_effect=lambda v, r, a: PackedAnchorReadout(v, r, a, keep)):
        model = load_qk(folder, devices)
    if model.lm_head.anchor_gains.ndim != 1 or model.lm_head.anchor_gains.numel() != int(keep.sum()):
        raise ValueError("The strict loader did not install the packed physical gain tensor")
    return model


def native_witness(model, plan):
    head = model.lm_head
    raw, bitmap = partition()
    device = head.weight.device
    dense = torch.zeros(SHAPE, dtype=torch.bfloat16).masked_scatter_(recover(bitmap), raw).to(device)
    if not exact(dense, head.dense_anchor()):
        raise ValueError("GPU expansion changed a BF16 gain bit")
    values = {f"lm_head.{name}": getattr(head, name) for name in ("weight", "basis", "coefficients", "bias")}
    original = DenseHead(values | {KEY: dense}, head.logical_rows, head.ancestors)
    evidence = {}
    for name, rows in plan["native_archive_parity_only"].items():
        ids = torch.tensor(rows, device=device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        before, after = original(hidden), head(hidden)
        if not exact(before, after):
            raise ValueError("Exact anchor storage changed complete native logits")
        evidence[name] = {"positions": ids.numel(), "bitwise_identical_complete_logits": after.numel()}
    features = torch.arange(7 * head.weight.shape[1], device=device, dtype=torch.float32)
    probe = ((features.reshape(7, -1) % 29 - 14) / 16).bfloat16()
    probe[0].zero_()
    test = head(probe)
    if not exact(original(probe), test):
        raise ValueError("Exact signed native probes changed head outputs")
    shared.save(REPORT / "native_exact_witness.json", {"density_shape": list(SHAPE), "all_gain_bits_equal": True,
                "signed_zero_preserved_by_bit_rule": True, "windows": evidence,
                "readout_only_logit_probe_count": test.numel(), "training_fits": 0})


@torch.inference_mode()
def run(plan, devices):
    if (REPORT / "outcome.json").exists() and base.read(REPORT / "outcome.json")["finished"]:
        return
    if not (REPORT / "construction.json").exists():
        build()
    if not (REPORT / "physical_audit.json").exists():
        audit()
    with patch.multiple(packed, REPORT=REPORT, OUT=OUT, ROLE=ROLE, PARENT_REPORT=PARENT_REPORT,
                        load_packed=load_candidate, witness=native_witness):
        packed.run(plan, devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "audit"))
    stage = parser.parse_args().stage
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    plan = freeze(devices)
    print("Frozen exact output anchor gains", shared.sha256(REPORT / "protocol.json"), TARGET, flush=True)
    if stage == "audit":
        torch.set_num_threads(4)
        audit()
    elif stage == "run":
        with ExitStack() as scope:
            for d in devices:
                fd = scope.enter_context((base.ROOT.parent / f"cuda{d.index}.lease").open("r+"))
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            torch.set_num_threads(4)
            run(plan, devices)
