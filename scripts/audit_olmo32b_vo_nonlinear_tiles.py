"""Audit exact BF16 V/O subtraction and all unaffected weights against rank192."""

from contextlib import ExitStack

import torch

import olmo32b_vo_nonlinear_tiles as experiment
from audit_olmo32b_rank_role_exchange import remaining_tensors, verified_checkpoint
from unittest.mock import patch

base, shared, first = experiment.base, experiment.shared, experiment.first


def audit():
    report, parent_dir = experiment.REPORT, experiment.PARENT
    path = report / "construction.json"
    construction = base.read(path)
    protocol = base.read(report / "protocol.json")
    probe = base.read(report / "probe_choice.json")
    if (construction["protocol_sha256"] != shared.sha256(report / "protocol.json") or
            construction["probe_choice_sha256"] != shared.sha256(report / "probe_choice.json")):
        raise ValueError("Physical arms disagree with the frozen probe choice")
    result = {}
    with ExitStack() as original, patch.object(experiment.prior.previous, "PARENT", parent_dir):
        parent = verified_checkpoint(parent_dir, original)
        parent_params = parent.parameter_count()
        if parent_params != experiment.ranked.TARGET:
            raise ValueError("Wrong physical parent")
        bands = protocol["ranges"]
        for role, record in construction["roles"].items():
            package = experiment.OUT / role
            manifest = package / experiment.MANIFEST
            if shared.sha256(manifest) != record["manifest_sha256"]:
                raise ValueError("Wrong physical role")
            layers = record["layers"]
            expected = ([row["picked"] for row in probe["native_rounds"]] if role == experiment.ROLES[0]
                        else [pair[0] for pair in probe["band_nominees_weight_order"]])
            if (len(layers) != experiment.BANDS or layers != expected or
                    not all(i in band for i, band in zip(layers, bands, strict=True)) or
                    sorted(record["changed_tensors"]) != sorted(k for i in layers for k in experiment.names(i))):
                raise ValueError("Wrong band choice or changed matrix keys")
            if base.read(manifest)["value_group_widths"] != {str(i): [experiment.WIDTH] * experiment.GROUPS for i in layers}:
                raise ValueError("Wrong native grouped widths")
            with ExitStack() as files:
                model = verified_checkpoint(package, files)
                count = model.parameter_count()
                if count != experiment.TARGET or parent_params - count != experiment.REMOVED:
                    raise ValueError("Wrong standalone parameter arithmetic")
                parent_shapes = [(1024, 5120), (5120, 5120)]
                target_shapes = [(960, 5120), (5120, 4800)]
                saved = 0
                for i in layers:
                    for key, a, b in zip(experiment.names(i), parent_shapes, target_shapes, strict=True):
                        old, new = parent.tensor(key), model.tensor(key)
                        if (tuple(old.shape) != a or tuple(new.shape) != b or
                                old.dtype != torch.bfloat16 or new.dtype != torch.bfloat16 or not new.isfinite().all()):
                            raise ValueError("Invalid stored GQA projection")
                        saved += old.numel() - new.numel()
                if saved != experiment.REMOVED:
                    raise ValueError("Parameter savings are not entirely realized by changed V/O keys")
                file_count, tensor_count = remaining_tensors(package, parent, model, record)
                for name in (parent.index["lm_head.weight"], first.LAYOUT, "tokenizer.json"):
                    if not (package / name).samefile(parent_dir / name):
                        raise ValueError("Logical vocabulary or parent rank192 head changed")
                result[role] = {
                    "layers": layers, "parameters": count, "saved_parameters": saved, "saved_bf16_tensor_bytes": 2 * saved,
                    "candidate_manifest_sha256": record["manifest_sha256"],
                    "identical_hardlinked_files": file_count, "other_tensors_in_rewritten_shards_bit_exact": tensor_count,
                    "same_tokenizer_and_complete_rank192_readout": True,
                }
                print(role, result[role], flush=True)
    shared.save(report / "physical_axis_audit.json", {"construction_sha256": shared.sha256(path), "roles": result})


if __name__ == "__main__":
    torch.set_num_threads(5)
    audit()
