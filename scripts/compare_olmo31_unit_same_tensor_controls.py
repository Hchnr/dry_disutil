"""Replay the source arithmetic case under matched doses of real BF16 weight controls."""

import argparse
from pathlib import Path

import torch

from scripts import fit_olmo31_unit_attention as fit
from scripts import measure_olmo31_unit_weight_geometry as geometry
from scripts.ifeval_run import sha, verify, write_json

LOCK, OUT = fit.REPORT / "same_tensor_control_protocol.json", fit.REPORT / "same_tensor_controls.json"
SCALES = (1/16, 1/8, 1/4, 1/2)


def freeze():
    if LOCK.exists():
        plan = fit.source.read(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    cold = fit.source.read(fit.QUALIFICATION)
    if not cold["cold_source_preserved"]:
        raise ValueError("Require the original cold-qualified source candidate")
    verify(fit.MODEL, cold["model_sha256"])
    paths = (Path(__file__), fit.MODEL, fit.QUALIFICATION, fit.REPORT_FIT, fit.evidence.LOCK, fit.evidence.OUT)
    plan = {"pins": {str(path):sha(path) for path in paths}, "scales":SCALES,
            "scope":"Fixed source control comparison only. Measure actual unprojected Math3.1 same-tensor swap, "
                    "same-direction donor delta scaled to the realized action writeback norm, and fixed partial "
                    "scales of the realized writeback. No new fit or choice using official-test or synthetic outcomes."}
    write_json(LOCK,plan)
    return plan


@torch.inference_mode()
def run(plan,gpu):
    if OUT.exists():
        record = fit.source.read(OUT)
        verify(LOCK, record["protocol_sha256"])
        return record
    source_plan = fit.source.freeze()
    assay = fit.evidence.freeze()
    old = fit.source.read(fit.REPORT_FIT)
    receipt = fit.source.read(fit.MODEL)
    key = receipt["changed_tensor"]
    verify(fit.CHECKPOINT / "model.safetensors", receipt["weights_sha256"])
    verify(fit.evidence.FRAMES, fit.source.read(fit.evidence.OUT)["frame_sha256"])
    frames = torch.load(fit.evidence.FRAMES, weights_only=True)
    items = [frames[i] for i in old["strict_true_only_after_writeback"]]
    data = {}
    with fit.BASE.models.leases.gpu_lease(gpu) as device:
        model,tok = fit.BASE.models.open_role(source_plan,"fixed_masked",device)
        target = model.model.layers[old["selected_layer"]].self_attn.o_proj.weight
        candidate = geometry.tensor(fit.CHECKPOINT / "model.safetensors", key).to(device)
        donor = geometry.tensor(geometry.donor_file(source_plan,"math31",key),key).to(device)
        initial = target.detach().float().clone()
        learned, original_donor = candidate - initial, donor - initial
        learned_dose = learned.norm()
        relative = learned_dose / original_donor.norm()
        changes = {"base":torch.zeros_like(initial),"raw_math31_o":original_donor,
                   "rescaled_raw_math31_o":original_donor * relative}
        changes.update({f"writeback_{scale:g}":learned*scale for scale in plan["scales"]})
        changes["restored_writeback"] = learned
        with fit.evidence.NATIVE.steppable(model) as step:
            for label, change in changes.items():
                target.copy_((initial + change).to(target.dtype))
                actual = target.float() - initial
                entries = []
                for item in items:
                    case, prefix, option = item["case"], item["prefix"], item["option"]
                    state, _ = fit.evidence.shared.same_state_prefix(step,case,prefix,False)
                    scores = state.logits[0,-1].float()
                    intended = option["target"]
                    alternative = torch.cat([scores[:intended],scores[intended+1:]]).max()
                    trace, _, _ = fit.evidence.NATIVE.greedy_trace(step,tok,case,assay)
                    entries.append({"id":case["id"],"exact_native_prefix":trace["tokens"][:len(prefix)]==prefix,
                                    "teacher_action_margin_on_original_prefix":float(scores[intended]-alternative),
                                    "native_trace":fit.PILOT.brief(trace)})
                data[label] = {"relative_frobenius":float(actual.norm()/initial.norm()),"cases":entries}
                print(label,data[label],flush=True)
    result = {"protocol_sha256":sha(LOCK),"gpu":gpu,"controls":data}
    write_json(OUT,result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    run(freeze(),args.gpu)
