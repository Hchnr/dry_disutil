"""Run native plane-exchange FIT while leaving every later quality gate sealed."""

import argparse
import fcntl
import gc

import torch

import olmo7b_page_response_plane_exchange as study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, choices=(4, 5), default=4)
    args = cli.parse_args()
    plan = study.freeze()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    lease = study.old.archive.base.ROOT.parent / f"cuda{args.device}.lease"
    with lease.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = study.REPORT / "native_fit_stage.json"
        for path in (status, study.REPORT / "archive_check.json", study.REPORT / "outcome.json"):
            if path.exists():
                raise FileExistsError(path)
        passed, changes = study.fit(plan, device)
        gc.collect()
        torch.cuda.empty_cache()
        physical = study.export(plan, changes) if changes else None
        study.save(status, {
            "protocol_sha256": study.digest(study.REPORT / "protocol.json"),
            "native_fit_pass": passed,
            "physical_export": physical is not None,
            "fit_sha256": study.digest(study.REPORT / "fit_selection.json"),
            "physical_sha256": study.digest(study.REPORT / "physical_audit.json") if physical else None,
            "independent_train": "sealed",
            "original_gates": "sealed",
        })


if __name__ == "__main__":
    main()
