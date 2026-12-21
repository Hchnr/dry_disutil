"""Full exact specialty comparison of the rounded late-donor two-by-two."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

from drydistill.generation_report import bootstrap
from scripts import eval_olmo31_donor_formal as donor
from scripts import eval_olmo31_topology_formal as formal
from scripts import olmo31_late_uniform_rounding as uniform
from scripts import prepare_olmo31_reciprocal_formal as reciprocal
from scripts.ifeval_run import sha, verify, write_json
from scripts.report_math_code_channel_formal import paired

REPORT = uniform.REPORT / "formal"
RAW = uniform.RAW / "formal"
LOCK = REPORT / "protocol.json"
ROLES = tuple(uniform.ROLES)
MODELS = ("trace_donor", "trace_reciprocal", *ROLES)
TEACHERS = ("code31", "math31")
TASKS = ("gsm8k", "humaneval")
read = reciprocal.read


def official_reference(lockfile, receipt_path, path, checkpoint_path, raw_digest, role):
    """Require that an existing trace cell still binds the same physical and scored entity."""
    locked = read(lockfile)
    expected = locked["candidates"][role]
    result = read(path)
    verify(path, raw_digest)
    verify(lockfile, result["protocol_sha256"])
    verify(receipt_path, result["checkpoint_sha256"])
    verify(receipt_path, expected["receipt_sha256"])
    verify(checkpoint_path / "model.safetensors", expected["weights_sha256"])
    verify(checkpoint_path / "config.json", expected["config_sha256"])
    if not all(result["verification"]["top1"]):
        raise ValueError("An archived trace control failed the original native decoder preflight")
    return {"path": str(path), "sha256": sha(path), "weights_sha256": expected["weights_sha256"],
            "receipt_path": str(receipt_path), "receipt_sha256": expected["receipt_sha256"],
            "protocol_path": str(lockfile), "protocol_sha256": sha(lockfile)}


def freeze():
    if LOCK.exists():
        data = read(LOCK)
        for file, digest in data["sources"].items():
            verify(Path(file), digest)
        return data
    if any((RAW / f"{role}.json").exists() for role in ROLES):
        raise ValueError("New formal predictions exist before the common lock")
    experiment = uniform.freeze()
    dose = read(uniform.REPORT / "dose.json")
    verify(uniform.LOCK, dose["protocol_sha256"])
    old = read(donor.LOCK)
    baseline = read(reciprocal.LOCK)
    keys = ("settings", "expected_ids", "prompt_sha256", "controls", "bootstrap", "parameters")
    if any(old[k] != baseline[k] for k in keys):
        raise ValueError("Official trace control protocols do not share exact prompts, settings and controls")
    if tuple(len(old["expected_ids"][task]) for task in TASKS) != (1319, 164):
        raise ValueError("Original complete test size differs")
    tok, prompt_sha, cases = formal.prompt_batches(old["settings"], old["expected_ids"])
    native = old["settings"]["config"]
    if prompt_sha != old["prompt_sha256"] or len(cases) != 1483:
        raise ValueError("The exact original prompt token and generation-limit stream changed")

    source_files = [Path(__file__), Path(formal.__file__), donor.LOCK, reciprocal.LOCK, donor.donor.RECEIPT,
                    reciprocal.CHECKPOINT, uniform.LOCK, uniform.REPORT / "dose.json",
                    uniform.REPORT / "weight_geometry.json", Path(native["tokenizer"]),
                    Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
                    Path("src/drydistill/generation.py"), Path("src/drydistill/generation_report.py"),
                    Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py")]
    properties = {}
    for role in ROLES:
        received = uniform.receipt(role)
        proof = read(received)
        verify(uniform.LOCK, proof["protocol_sha256"])
        verify(uniform.REPORT / "dose.json", proof["dose_sha256"])
        directory = Path(proof["path"])
        if directory != uniform.ART / role or proof["parameters"] != old["parameters"] or proof["all_native_tensors_reloaded"] != 355:
            raise ValueError("New formal checkpoint is not the audited rounded physical artifact")
        verify(directory / "tokenizer.json", proof["tokenizer_sha256"])
        verify(directory / "config.json", proof["native_config_sha256"])
        local = Tokenizer.from_file(str(directory / "tokenizer.json"))
        if any(ids != local.encode(text, add_special_tokens=False).ids or
               ids != tok.encode(text, add_special_tokens=False).ids for _, ids, _, text in cases):
            raise ValueError("New checkpoint changes an original test prompt")
        properties[role] = {"receipt_sha256": sha(received), "weights_sha256": proof["weights_sha256"],
                            "config_sha256": proof["native_config_sha256"], "path": str(directory)}
        source_files.extend((received, directory / "tokenizer.json", directory / "config.json"))

    controls = {}
    for role, provenance in old["controls"].items():
        for file, checksum in provenance.items():
            verify(Path(file), checksum)
            source_files.append(Path(file))
        control_path = next(Path(file) for file in provenance if file.endswith("formal.jsonl"))
        control_config = next(Path(file) for file in provenance if file.endswith("formal.config.json"))
        control_done = next(Path(file) for file in provenance if file.endswith("formal.done.json"))
        verify(control_path, read(control_done)["sha256"])
        cfg = read(control_config)
        if {k: v for k, v in cfg.items() if k not in ("name", "model_hash")} != old["settings"]:
            raise ValueError(f"Original completed teacher {role} used different settings")
        controls["math31" if role == "math" else role] = {"path": str(control_path), "sha256": sha(control_path),
                                                           "formal_config_sha256": sha(control_config),
                                                           "formal_done_sha256": sha(control_done),
                                                           "registered_model_hash": cfg["model_hash"]}
    if set(controls) != set(TEACHERS):
        raise ValueError("Unexpected teacher controls")
    src_donor = donor.REPORT / "scores.json"
    src_reciprocal = reciprocal.REPORT / "comparison_receipt.json"
    trace = {
        "trace_donor": official_reference(donor.LOCK, donor.donor.RECEIPT,
                                           donor.RUN / f"{donor.ROLE}.json", Path(read(donor.donor.RECEIPT)["path"]),
                                           read(src_donor)["rows_sha256"], donor.ROLE),
        "trace_reciprocal": official_reference(reciprocal.LOCK, reciprocal.CHECKPOINT,
                                                reciprocal.RAW / f"{reciprocal.ROLE}.json",
                                                Path(read(reciprocal.CHECKPOINT)["path"]),
                                                read(src_reciprocal)["raw_candidate_sha256"], reciprocal.ROLE),
    }
    source_files += [src_donor, src_reciprocal, *(Path(ref["path"]) for ref in trace.values())]
    proof = {
        **{k: old[k] for k in keys}, "sources": {str(f): sha(f) for f in sorted(set(source_files))},
        "candidates": properties, "paired_teacher_sources": controls, "trace_formal_references": trace,
        "physical_intervention": {"parent_reciprocal": read(reciprocal.CHECKPOINT)["gain_bundle_sha256"],
                                  "uniform_reciprocal": read(uniform.receipt(ROLES[1]))["reciprocal_gains_sha256"],
                                  "same_late_support_one_based": experiment["locked_layers_one_based"],
                                  "uniform_bf16_dose": dose["actual"], "original_trace_bf16_dose": dose["target"],
                                  "inherited_fitting": experiment["inherited_fitting"],
                                  "new_fitting_positions": dose["new_fitting_positions"]},
        "interpretation": "No fitting using formal prompts and no further artifact selection. The new parent inherits late FFN column selection "
                          "and the prior trace-informed realized dose, then solves only physical squared weight distance with shared scalar "
                          "and prespecified BF16 boundary rounding. Compare complete official greedy generation in a 2x2 with original "
                          "trace donor and trace+reciprocal. Each new checkpoint uses the full unsharded original B24 native scheduler. "
                          "Formal cases have been used historically; no independent split or original 14,256 utility claim.",
        "declared_reports": {
            "raw": "Original numeric GSM8K and original HumanEval execution, equally weighted by task. Resample each task and take the highest teacher in each draw.",
            "true_eos": "GSM8K numeric correct and native EOS, with original HumanEval execution unchanged.",
            "interaction": "(uniform plus reciprocal minus uniform donor) minus (trace plus reciprocal minus trace donor), paired by case and task.",
        },
    }
    if proof["physical_intervention"]["parent_reciprocal"] != proof["physical_intervention"]["uniform_reciprocal"]:
        raise ValueError("Trace and uniform reciprocal checkpoints used different physical gain bundles")
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, proof)
    print("locked 1483 x 2 exact formal", sha(LOCK), {r: v["weights_sha256"] for r, v in properties.items()}, flush=True)
    return proof


def run(role, device):
    p = freeze()
    with patch.multiple(formal, LOCK=LOCK, RUN=RAW, freeze=lambda: p), patch.object(formal.transfer, "ART", uniform.ART):
        formal.run(role, device)


def paired_outcomes(point, draws):
    # Both arrays use trace, trace+reciprocal, uniform, uniform+reciprocal, Code, Math.
    estimates = {role: paired(point[i]-point[4:].max(), draws[i]-draws[4:].max(0))
                 for i, role in enumerate(MODELS)}
    best = {
        "uniform_minus_trace": paired(point[2]-point[0], draws[2]-draws[0]),
        "uniform_reciprocal_minus_trace_reciprocal": paired(point[3]-point[1], draws[3]-draws[1]),
        "gain_in_uniform": paired(point[3]-point[2], draws[3]-draws[2]),
        "gain_in_trace": paired(point[1]-point[0], draws[1]-draws[0]),
        "transfer_interaction": paired((point[3]-point[2])-(point[1]-point[0]),
                                       (draws[3]-draws[2])-(draws[1]-draws[0])),
    }
    return {"vs_strongest_teacher": estimates, "contrasts": best}


def load_results(p):
    rows, artifacts, checks = {}, {}, {}
    for role in MODELS:
        if role in p["trace_formal_references"]:
            info = p["trace_formal_references"][role]
            path = Path(info["path"])
            verify(path, info["sha256"])
            data = read(path)
            verify(Path(info["protocol_path"]), data["protocol_sha256"])
            verify(Path(info["receipt_path"]), data["checkpoint_sha256"])
        else:
            path = RAW / f"{role}.json"
            data = read(path)
            verify(LOCK, data["protocol_sha256"])
            verify(uniform.receipt(role), data["checkpoint_sha256"])
        if not all(data["verification"]["top1"]):
            raise ValueError(f"Original protocol preflight failed for {role}")
        rows[role], artifacts[role] = data["rows"], sha(path)
        checks[role] = data["verification"]
    for role in TEACHERS:
        info = p["paired_teacher_sources"][role]
        path = Path(info["path"])
        verify(path, info["sha256"])
        rows[role] = [json.loads(line) for line in path.read_text().splitlines()]
        artifacts[role] = sha(path)
    expected = {(t, i) for t, ids in p["expected_ids"].items() for i in ids}
    indexed = {}
    for role, records in rows.items():
        u = {(x["task"], x["id"]): x for x in records}
        if set(u) != expected or len(records) != len(expected):
            raise ValueError(f"Different paired original case coverage: {role}")
        indexed[role] = u
    return indexed, artifacts, checks


def report():
    p = freeze()
    indexed, artifacts, checks = load_results(p)
    roles = MODELS + TEACHERS
    status = {}
    for mode in ("raw", "true_eos"):
        data = {task: np.array([[
                    bool(r["correct"]) and (mode == "raw" or task != "gsm8k" or r["finish"] == "eos")
                    for r in (indexed[role][task, i] for i in p["expected_ids"][task])
                ] for role in roles], dtype=float) for task in TASKS}
        point, draws = bootstrap(data, *p["bootstrap"])
        status[mode] = {
            "counts": {task: dict(zip(roles, map(int, data[task].sum(1)), strict=True)) for task in TASKS},
            "point_specialty_by_role": dict(zip(roles, map(float, point["specialty"]), strict=True)),
            "paired": {key: paired_outcomes(vector, draws[key]) for key, vector in point.items()},
        }
    completion = {}
    for role, rows in indexed.items():
        math = [rows["gsm8k", i] for i in p["expected_ids"]["gsm8k"]]
        completion[role] = {k: {"runs": sum(x["finish"] == k for x in math),
                                "correct": sum(x["finish"] == k and x["correct"] for x in math)}
                            for k in sorted({x["finish"] for x in math})}
    write_json(REPORT / "scores.json", {
        "protocol_sha256": sha(LOCK), "raw_sha256": artifacts, "native_top1_preflight": checks,
        "trace_formal_references": p["trace_formal_references"], "completion": completion,
        "scores": status,
    })
    print({metric: {"counts": result["counts"], "paired_specialty": result["paired"]["specialty"]}
           for metric, result in status.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("freeze", "run", "report"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    if args.stage == "run":
        if args.role is None:
            cli.error("--role is required for generation")
        run(args.role, args.device)
    else:
        {"freeze": freeze, "report": report}[args.stage]()
