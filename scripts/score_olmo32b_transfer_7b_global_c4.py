"""Score the already-frozen 7B-to-32B two-anchor bundle on the shared global C4 corpus."""

import fcntl
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_vocab_transfer_7b_joint_anchors as transfer
import score_olmo32b_joint_global_c4 as global_c4
import torch

joint, work, shared, base = transfer.joint, transfer.work, transfer.shared, transfer.base
ROLE = "transfer_7b_joint_anchors"


@torch.inference_mode()
def run():
    path = global_c4.REPORT / ROLE
    path.mkdir(parents=True, exist_ok=True)
    with (path / "score.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = global_c4.freeze()
        previous = transfer.lock()
        build = base.read(transfer.REPORT / "construction.json")
        manifest = transfer.OUT / joint.MANIFEST
        plan_hash = shared.sha256(transfer.REPORT / "protocol.json")
        manifest_hash = shared.sha256(manifest)
        if build["protocol_sha256"] != plan_hash or build["physical"]["manifest_sha256"] != manifest_hash:
            raise ValueError("The transfer checkpoint differs from its previously fixed physical receipt")
        record_ids = [x["id"] for x in plan["fresh"]["records"]]
        host_count = len({x["host"] for x in plan["fresh"]["records"]})
        if len(record_ids) != 96 or len(set(record_ids)) != 96 or host_count != 96:
            raise ValueError("Wrong global confirmation records")
        witness = {
            "global_protocol_sha256": shared.sha256(global_c4.REPORT / "protocol.json"),
            "previous_transfer_protocol_sha256": plan_hash,
            "transfer_construction_sha256": shared.sha256(transfer.REPORT / "construction.json"),
            "transfer_manifest_sha256": manifest_hash, "scoring_script_sha256": shared.sha256(Path(__file__)),
            "document_ids": record_ids, "parameters": previous["parameters"], "devices": previous["devices"],
            "scope": "Confirm the same frozen transfer package on the project-wide registered C4 sample. "
                     "This is supplemental evidence without changing the previous screening decision.",
        }
        receipt = path / "protocol_receipt.json"
        if receipt.exists() and base.read(receipt) != witness:
            raise ValueError("The frozen supplemental receipt differs")
        shared.save(receipt, witness)
        start = monotonic()
        torch.cuda.set_device(previous["devices"][0])
        torch.set_float32_matmul_precision("highest")
        with patch.object(joint, "ROLE", transfer.ROLE):
            model = joint.load_joint(transfer.OUT, previous["devices"]).eval()
        loading = monotonic() - start
        installed = sum(parameter.numel() for parameter in model.parameters())
        if installed != previous["parameters"] or any(x.dtype != torch.bfloat16 for x in model.parameters()):
            raise ValueError("Native loaded model differs from its frozen BF16 physical budget")
        with shared.olmo_layer_rope(model), patch.object(work, "REPORT", global_c4.REPORT):
            work.fresh_results(model, plan, ROLE)
        shared.save(path / "construction_witness.json", {
            "score_sha256": shared.sha256(path / "fresh_c4.jsonl"),
            "receipt_sha256": shared.sha256(receipt), "installed_parameters": installed,
            "native_reload_seconds": loading, "reload_plus_inference_seconds": monotonic() - start,
        })


if __name__ == "__main__":
    run()
