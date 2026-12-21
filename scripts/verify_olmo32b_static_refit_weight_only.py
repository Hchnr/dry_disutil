"""Reproduce the admitted static refit without loading a model or a calibration corpus."""

import argparse
import fcntl
from time import monotonic

import olmo32b_vocab_context_metric as experiment
import torch
from safetensors import safe_open
from safetensors.torch import load_file

work, shared, base = experiment.work, experiment.shared, experiment.base
OLD = experiment.multi.OUT
NEW = experiment.OUT / "static_refit"
REPORT = experiment.REPORT / "static_refit"
FILES = "embedding_common.safetensors", "embedding_coefficients.safetensors", "embedding_indices.safetensors"


@torch.inference_mode()
def run(device):
    start = monotonic()
    old_manifest, new_manifest = [base.read(folder / experiment.MANIFEST) for folder in (OLD, NEW)]
    for folder, manifest in ((OLD, old_manifest), (NEW, new_manifest)):
        for name in FILES:
            if shared.sha256(folder / name) != manifest["files"][name]:
                raise ValueError("A frozen factor file changed before weight-only replay")
    prior, coefficients, layout = (load_file(OLD / f, device=str(device)) for f in FILES)
    exact, gain = (prior[work.PREFIX + key] for key in ("weight", "gain"))
    stored_code = coefficients[work.PREFIX + "coefficients"]
    fixed = stored_code[:, -3:]
    references = torch.cat((layout["parents"][:, None], layout["extra"]), dim=1).long()
    reconstruction = (exact[references].float() * torch.cat((gain[:, None], fixed), dim=1).float()[..., None]).sum(dim=1)
    cfg, overlay = (base.read(work.PARENT / name) for name in ("config.json", "overlay.json"))
    with work.loader.TensorShards(work.PARENT, work.loader.source_index(work.PARENT)) as checkpoint:
        teacher = checkpoint.weight(work.PREFIX + "weight")[sorted(old_manifest["tail_ids"])].to(device, torch.float32)
        local, *_ = work.first_metric(checkpoint, cfg, overlay["projections"], device)
    basis, coef = experiment.refit(teacher - reconstruction, local, prior[work.PREFIX + "basis"].shape[0])
    regenerated = torch.cat((coef, fixed), dim=-1)
    with safe_open(NEW / FILES[0], framework="pt", device=str(device)) as stored:
        expected_basis = stored.get_tensor(work.PREFIX + "basis")
    with safe_open(NEW / FILES[1], framework="pt", device=str(device)) as stored:
        expected_coefficients = stored.get_tensor(work.PREFIX + "coefficients")
    if not basis.view(torch.int16).equal(expected_basis.view(torch.int16)) or not regenerated.view(torch.int16).equal(
            expected_coefficients.view(torch.int16)):
        raise ValueError("The independent zero-forward replay must reproduce both actual BF16 factor files bitwise")
    result = {"protocol_sha256": shared.sha256(experiment.REPORT / "protocol.json"),
              "bundle_manifest_sha256": shared.sha256(NEW / experiment.MANIFEST), "native_teacher_model_forwards": 0,
              "native_student_model_forwards": 0, "backward_passes": 0, "new_calibration_tokens": 0,
              "unchanged_mask_historical_fit_tokens": 4096, "basis_values_bitwise": basis.numel(),
              "packed_coefficients_bitwise": regenerated.numel(), "device": str(device),
              "seconds_including_local_load_and_sha_verification": monotonic() - start}
    shared.save(REPORT / "weight_only_replay.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    with (base.ROOT.parent / f"cuda{device.index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        run(device)
