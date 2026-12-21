"""Measure original common-base utility and same-text response of the fixed 25-row overlay."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import olmo31_static_body_compact_overlay as model
from scripts import score_olmo31_math_forward_qk_utility as reuse
from scripts.ifeval_run import sha, verify, write_json


ROLE = "math_forward_static_body_compact"
REPORT = model.REPORT / "original_utility"
RESULT = model.WORK / "original_utility"
LOCK = REPORT / "protocol.json"


def admit():
    plan = model.freeze()
    proof = model.READ(model.REPORT / "physical_audit.json")
    text = model.READ(model.REPORT / "ordinary_text.json")
    quality = model.READ(model.REPORT / "quality_pairing.json")
    if any(q["protocol_sha256"] != proof["protocol_sha256"] or q["model_sha256"] != proof["model_sha256"]
           for q in (text, quality)):
        raise ValueError("The ordinary and public gates must use the fixed compact artifact")
    if not text["passed"] or not all(quality["public"][k]["passes_dense_static_retention"] for k in ("math", "code")):
        raise ValueError("The final model must retain the passed ordinary and narrow-vs-dense public gates")
    files = (model.REPORT / "physical_audit.json", model.REPORT / "ordinary_text.json", model.REPORT / "quality_pairing.json")
    f = model.REPORT / "admission.json"
    record = {"qualification_pass": True, "independent_pass": True, "model_sha256": proof["model_sha256"],
              "physical_parameters": proof["physical_parameters"], "protocol_sha256": proof["protocol_sha256"],
              "common_utility_input": {str(k): sha(k) for k in files},
              "math_old_parent_lower_pp": quality["public"]["math"]["aggregate"]["vs_dense_single_row"]["ci95_pp"][0],
              "required_old_parent_lower_pp": plan["public_gate_lower_pp"]}
    if f.exists() and model.READ(f) != record:
        raise ValueError("Utility admission changed")
    if not f.exists():
        write_json(f, record)
    return plan


def old_compact_pairs(current):
    exact = model.compact.REPORT / "original_utility"
    receipt = model.READ(exact / "scores.json")
    old = model.READ(exact / "protocol.json")
    if receipt["protocol_sha256"] != sha(exact / "protocol.json") or not receipt["all_common_base_gates_pass"]:
        raise ValueError("The previous compact single-row parent lost its assessment")
    rows = {}
    for t in reuse.previous.TASKS:
        cm, c = reuse.previous.gate.checked_runs(current, RESULT, ROLE, t)
        bm, b = reuse.previous.gate.checked_runs(old, model.compact.WORK / "original_utility", model.compact.ROLE, t)
        if cm["protocol"] != bm["protocol"] or [(r["id"], r["label"]) for r in b] != [(r["id"], r["label"]) for r in c]:
            raise ValueError("The opposite compact bodies must have identical inputs and labels")
        paired = list(zip(c, b, strict=True))
        rows[t] = {"cases": len(paired), "changed_predictions": sum(x["pred"] != y["pred"] for x,y in paired),
                   "gained": sum(x["correct"] and not y["correct"] for x,y in paired),
                   "lost": sum(y["correct"] and not x["correct"] for x,y in paired),
                   "old_raw_sha256": receipt["results"][t]["raw_sha256"]}
    write_json(REPORT / "paired_qualified_compact_single_row.json", {"protocol_sha256": sha(LOCK),
               "previous_utility_protocol_sha256": receipt["protocol_sha256"], "tasks": rows})


@torch.inference_mode()
def ordinary_old_parent(plan, device):
    anchor = model.compact.freeze()
    spec = plan["dense_static"]
    folder = Path(spec["source_path"])
    shards = {f: h for f, h in spec["source_shards_and_sidecars"].items() if f.endswith(".safetensors")}
    for f, digest in shards.items():
        verify(folder / f, digest)
    old = model.compact.old
    dense = model.compact.prior.compression_nll.load_checkpoint(folder, device)
    candidate, _, artifact = model.load_compact(plan, device)
    with old.olmo_layer_rope(dense), old.olmo_layer_rope(candidate):
        ref, _ = old.baseline(dense, anchor["check"], False)
        delta = old.measure(candidate, anchor["check"], ref, {}, {}, {})
    result = old.summaries({"overlay": delta}, anchor["independent_bounds"])["overlay"]
    write_json(model.REPORT / "ordinary_old_single_row.json", result | {"protocol_sha256": sha(model.LOCK),
               "model_sha256": artifact["model_sha256"], "reference_shards_sha256": shards,
               "corpus_protocol_sha256": sha(model.compact.LOCK), "same_ordinary_frozen_rows": len(delta)})
    print("Ordinary text vs old single row", result["passed"], result["domains"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("run", "report", "ordinary"))
    cli.add_argument("--device", choices=("cuda:6", "cuda:7"), default="cuda:6")
    cli.add_argument("--tasks", nargs="+", choices=reuse.previous.TASKS, default=reuse.previous.TASKS)
    args = cli.parse_args()
    plan = admit()
    if args.stage == "ordinary":
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        lease = model.author.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{device.index}.lease"
        with lease.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            ordinary_old_parent(plan, device)
    else:
        with patch.multiple(reuse, model=model, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, RESULT=RESULT):
            current, baseline = reuse.freeze()
            with patch.multiple(reuse.previous, ROLE=ROLE, REPORT=REPORT, LOCK=LOCK, result_path=lambda _: RESULT):
                if args.stage == "run":
                    reuse.previous.run(current, args.tasks, args.device)
                else:
                    reuse.previous.report(current)
            if args.stage == "report":
                reuse.compare_dense(current, baseline)
                old_compact_pairs(current)
