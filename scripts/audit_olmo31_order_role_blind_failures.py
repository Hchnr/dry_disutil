"""Attribute blind continuation changes to the static late edit on matched native states."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_order_role_balanced_matched as matched
from scripts import olmo31_order_role_blind_cases as blind
from scripts.ifeval_run import sha, verify, write_json

study, REPORT = matched.study, matched.REPORT
OUT = REPORT / "blind_readout_attribution.json"


def expected_first(archive):
    return {q["id"]: q["tokens"][0] for q in archive["results"]["4"] if q["tokens"]}


@torch.inference_mode()
def run(gpu):
    if OUT.exists():
        return study.leases.pinned(OUT)
    data = Path(blind.freeze()["held"])
    tasks = study.READ(data)
    model_plan = study.freeze()
    record = matched.result_path("teacher")
    physical = study.leases.pinned(record)
    src = matched.WORK / "teacher_matched_axes.npz"
    verify(src, physical["pins"][str(src)])
    with np.load(src, allow_pickle=False) as saved:
        axis = torch.from_numpy(saved["read_axis"]).double()
    spec = physical["model"]
    p = Path(spec["path"]) / "model.safetensors"
    verify(p, spec["weights_sha256"])
    eval_refs = tuple(matched.evaluation.path(role, "blind_anchored") for role in ("fixed_masked", "teacher_matched"))
    original, edited = [study.leases.pinned(q) for q in eval_refs]
    original_ids, edited_ids = (expected_first(q) for q in (original, edited))
    result = []
    with study.leases.gpu_lease(gpu) as device:
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        plan = model_plan["models"]["fixed_masked"]
        geometry = matched.fit.old.Geometry(plan, device)
        with safe_open(p, framework="pt", device="cpu") as tensors:
            weight = tensors.get_tensor(geometry.name).to(device)
        model, _ = study.open_role(model_plan, "fixed_masked", device)
        with olmo_layer_rope(model):
            for i in range(0, len(tasks), 4):
                cases = tasks[i:i + 4]
                observed, arrays = matched.depth.native.probe(model, cases, model_plan["stops"])
                states = {name: tensor.to(device) for name, tensor in arrays.items()}
                a = geometry.infer(states, geometry.weight)
                b = geometry.infer(states, weight)
                q = arrays["inner"].double() @ axis
                for index, (before, loading) in enumerate(zip(observed, q, strict=True)):
                    uid = before["id"]
                    sort, scan = before["choice_ids"]
                    old = a[index]
                    new = b[index]
                    result.append(before | {"loading": float(loading), "rebased_original": int(old.argmax()),
                                            "rebased_edited": int(new.argmax()),
                                            "original_cold_first": original_ids.get(uid),
                                            "edited_cold_first": edited_ids.get(uid),
                                            "margin_sort_minus_scan_before": float(old[sort] - old[scan]),
                                            "margin_sort_minus_scan_after": float(new[sort] - new[scan])})
    refs = (Path(__file__), blind.LOCK, data, record, src, *eval_refs)
    scored = {"pins": {str(f): sha(f) for f in refs}, "rows": result,
              "native_rebased_AA": sum(q["rebased_original"] == q["native"] for q in result),
              "cold_original_matches": sum(q["rebased_original"] == q["original_cold_first"] for q in result),
              "cold_edited_matches": sum(q["rebased_edited"] == q["edited_cold_first"] for q in result)}
    write_json(OUT, scored)
    print({k: v for k, v in scored.items() if k not in ("pins", "rows")}, flush=True)
    return scored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    run(parser.parse_args().gpu)
