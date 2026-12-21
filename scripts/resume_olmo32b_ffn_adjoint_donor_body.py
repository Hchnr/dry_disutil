"""Resume the sealed physical FFN experiment using the legacy installer's count key."""

from contextlib import ExitStack
import fcntl

import torch

import olmo32b_ffn_adjoint_donor_body as trial


if __name__ == "__main__":
    devices = [torch.device("cuda:5"), torch.device("cuda:6")]
    frozen = trial.freeze(devices)
    report = trial.base.read(trial.REPORT / "construction.json")
    if report["protocol_sha256"] != trial.shared.sha256(trial.REPORT / "protocol.json"):
        raise ValueError("The original frozen construction cannot be resumed")
    # The older width installer uses parameters; the sealed plan uses physical_parameters.
    runtime = frozen | {"parameters": frozen["physical_parameters"]}
    trial.shared.save(trial.REPORT / "installer_resume.json", {
        "protocol_sha256": trial.shared.sha256(trial.REPORT / "protocol.json"),
        "construction_sha256": trial.shared.sha256(trial.REPORT / "construction.json"),
        "body_receipt_manifest_sha256": {r: row["manifest_sha256"] for r, row in report["roles"].items()},
        "runtime_installer_parameters": runtime["parameters"],
        "scope": "Runtime key alias only; no candidate had been scored, and the two original packages "
                 "were kept unchanged. Reuse the exact sealed masks, donor values and evaluation protocol.",
    })
    with ExitStack() as files:
        for gpu in (5, 6):
            lease = files.enter_context((trial.base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        trial.run(runtime, devices)
