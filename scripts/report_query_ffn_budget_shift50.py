"""Verify the fixed 6% budget and compare the two Q/K and FFN allocations."""

import argparse
import json
from pathlib import Path

from report_query_body_fisher import TASK_DATA
from report_query_ffn_robust_budget import audit, checked
from report_query_frontier import audit_checkpoint, relative, save
from safetensors.torch import load_file

from drydistill.eval_data import sha256
from drydistill.eval_report import read_run
from drydistill.single_probe import dump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/query_compact/ffn_robust_budget/shift50"))
    parser.add_argument("--results", type=Path, default=Path("results/query_history_cross_ffn_shift50"))
    args = parser.parse_args()
    plan = json.loads((args.report / "plan.json").read_text())
    freeze = json.loads((args.report / "freeze.json").read_text())
    for path, digest in freeze["files_sha256"].items():
        if sha256(path) != digest:
            raise ValueError(f"A frozen file changed before reporting: {path}")
    models = {digest: Path(path) for path, digest in freeze["models_sha256"].items()}
    base = models.pop(plan["frozen_shift54_sha256"])
    (candidate,) = models.values()
    mappings = [json.loads((model / "mapping.json").read_text()) for model in (base, candidate)]
    for model, mapping in zip((base, candidate), mappings, strict=True):
        if sha256(model / "model.safetensors") != freeze["models_sha256"][str(model)]:
            raise ValueError(f"The model no longer matches the immutable comparison: {model}")
        audit_checkpoint(model, mapping, expected_usage=None)
    template = Path(plan["cross_transfer"]["args"]["template_output"]) / "ffnrobust512"
    physical = audit(Path(plan["anchor"]), template, plan)
    if mappings[1]["unchanged_non_qk_tensors_verified"] != 227 or mappings[1]["teacher_forward_tokens_unique"] != 2048:
        raise ValueError("The physical transfer or calibration differs from the declared intervention")
    old, new = (load_file(model.parent / "plane_scores.safetensors")["historycorrffn2048"].eq(0)
                for model in (base, candidate))
    physical.update(restored_planes=int((old & ~new).sum()), added_planes=int((new & ~old).sum()),
                    net_restored_qk_rows=mappings[0]["net_qk_rows"] - mappings[1]["net_qk_rows"],
                    additional_ffn_channels=plan["channels_to_remove"] - 3564)
    data, documents, teacher_uppers, paired = [], [], [], []
    for task, source in TASK_DATA.items():
        run = args.results / task
        metadata, original = read_run(run / "teacher")
        if metadata["data"][task]["sha256"] != sha256(source):
            raise ValueError(f"The evaluation documents changed for {task}")
        teacher = original[task]
        previous, old_path, _ = checked(run, "historycorrffn2048", task, metadata, teacher)
        current, new_path, _ = checked(run, "split50", task, metadata, teacher)
        if old_path.resolve() != base.resolve() or new_path.resolve() != candidate.resolve():
            raise ValueError(f"The scored checkpoints differ from the frozen models for {task}")
        for name, values, reference in (("shift54_vs_teacher", previous, teacher),
                                        ("shift50_vs_teacher", current, teacher),
                                        ("shift50_vs_shift54", current, previous)):
            ppl, delta, lower, upper = relative(values, reference)
            data.append({"task": task, "comparison": name, "ppl": ppl, "delta": delta, "lower": lower, "upper": upper})
            if name == "shift50_vs_teacher":
                teacher_uppers.append(upper)
            if name == "shift50_vs_shift54":
                paired.append((delta, upper))
        documents.extend({"task": task, "document": a["id"], "tokens": a["tokens"], "teacher_nll": a["nll"],
                          "shift54_nll": b["nll"], "shift50_nll": c["nll"]}
                         for a, b, c in zip(teacher, previous, current, strict=True))
    advance = (all(upper < 2 for upper in teacher_uppers) and all(point <= 0.05 for point, _ in paired)
               and any(upper < 0 for _, upper in paired))
    save(args.report / "development.csv", data)
    save(args.report / "per_document.csv", documents)
    dump(args.report / "decision.json", {**physical, "candidate_model_sha256": mappings[1]["model_sha256"],
         "advance_to_holdouts": advance})
    print(json.dumps({"advance": advance, "physical": physical, "scores": data}, indent=2))


if __name__ == "__main__":
    main()
