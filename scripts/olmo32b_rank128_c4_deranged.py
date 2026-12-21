"""Break natural token-to-context matching while holding the qualified rank-128 fit fixed."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import gc
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import olmo32b_rank128_c4_tail as qualified


conditional = qualified.conditional
base, shared, first = conditional.base, conditional.shared, conditional.first
REPORT = qualified.REPORT.with_name("rank128_c4_target_derangement")
OUT = qualified.OUT.with_name(REPORT.name)
ROLE = "rank128_deranged_context"
ROLES = (ROLE,)
MATCHED = qualified.OUT / qualified.ROLE
MATCHED_REPORT = qualified.REPORT / qualified.ROLE
MANIFEST = conditional.prior.MANIFEST
SALT, ATTEMPTS = "olmo32b-rank128-c4-natural-context-derangement-v1", 1024


def freeze(devices):
    q_lock = qualified.REPORT / "protocol.json"
    q_build = qualified.REPORT / "construction.json"
    q_outcome = qualified.REPORT / "outcome.json"
    q_windows = qualified.REPORT / "natural_fit_windows.json"
    q_verdict = MATCHED_REPORT / "original_utility/quality_gate_decisions.json"
    outcome = base.read(q_outcome)
    plan = base.read(q_lock)
    build = base.read(q_build)
    admitted = base.read(q_verdict)[qualified.ROLE]["qualification"]
    matched = base.read(MATCHED / MANIFEST)
    scoring = base.read(shared.REPORT / "protocol.json")
    if (outcome != {"selected": qualified.ROLE, "independent_pass": True, "original_utility": "pass", "finished": True}
            or admitted != "pass" or matched["physical_parameters"] != conditional.PARAMETERS
            or build["protocol_sha256"] != shared.sha256(q_lock)
            or build["natural_fit_windows_sha256"] != shared.sha256(q_windows)
            or build["roles"][qualified.ROLE]["manifest_sha256"] != shared.sha256(MATCHED / MANIFEST)):
        raise ValueError("The official rank-128 source or its exact natural inputs changed")
    files = (Path(__file__), Path(qualified.__file__), Path(conditional.__file__), q_lock, q_build, q_outcome, q_windows,
             q_verdict, qualified.REPORT / "natural_fit_provenance.json", qualified.REPORT / "physical_axis_audit.json",
             MATCHED / MANIFEST, MATCHED / first.INDEX, MATCHED / first.LAYOUT, MATCHED / "tokenizer.json",
             conditional.CONTROL / MANIFEST, conditional.CONTROL / first.INDEX, conditional.CONTROL / first.LAYOUT,
             conditional.CONTROL / "tokenizer.json", conditional.CONTROL / "overlay.json",
             Path(conditional.prior.evaluator.__file__), Path(first.__file__), Path(conditional.anchors.__file__),
             shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
             first.accepted.GLOBAL / "teacher/fresh_c4.jsonl", MATCHED_REPORT / "admission.json",
             MATCHED_REPORT / "fresh_c4.jsonl", MATCHED_REPORT / "holdout.json",
             *(MATCHED_REPORT / "development" / f"{task}.jsonl" for task in shared.TASKS),
             *(MATCHED_REPORT / "holdout" / f"{task}.jsonl" for task in scoring["holdout_settings"]))
    windows = base.read(q_windows)
    counts = Counter(w["target"] for w in windows)
    if (len(windows) != build["natural_fit_windows"] or len(counts) != build["natural_fit_distinct_targets"]
            or sum(len(w["ids"]) for w in windows) != build["natural_fit_total_prefix_tokens"]):
        raise ValueError("Archived natural prefix counts are inconsistent")
    control = {
        "devices": list(map(str, devices)), "role": ROLE, "matched_role": qualified.ROLE,
        "physical_parameters": conditional.PARAMETERS, "rank": 128,
        "output_fit": plan["output_fit"], "teacher_output_tail": plan["teacher_output_tail"],
        "matched_windows": str(q_windows), "matched_window_count": len(windows),
        "matched_natural_target_id_count": len(counts), "matched_natural_prefix_tokens": sum(len(w["ids"]) for w in windows),
        "dose_grid": list(conditional.DOSES), "matched_actual_dose": build["roles"][qualified.ROLE]["dose"],
        "permutation_salt": SALT, "max_attempts": ATTEMPTS,
        "permutation": "Keep stored natural-prefix order. For each attempt, SHA-256 sort all original example "
                       "indices with the fixed salt and decimal attempt/index. Use the first bijection whose "
                       "assigned target differs at every one of the 221 positions. Recompute the exact teacher "
                       "and nested BF16 readout logits of the assigned token on that original prefix. "
                       "Never inspect development tokens or labels to choose the assignment.",
        "invariants": "Run both labeling replays over identical unchanged-ordered BF16 hidden prefixes. Hash each "
                      "capture and demand byte identity between natural hidden states. Replay the original "
                      "matched construction from the same FIT states/covariance, normalizer, gram and "
                      "ridge solver. Its BF16 coefficients and bias must be bit-exact to the original "
                      "qualified package. Keep natural row counts, regularization, tail mass clamp, "
                      "dose grid, actual dose, original body and rank budget unchanged.",
        "evaluation": "With the original scorer and checkpoints frozen, run the original native development "
                      "gates, and independently score all three archived independent language panels even if "
                      "development rejects the mechanism control. This preregistered negative-control "
                      "observation does not change the original eligibility decision. Do not enter original "
                      "utility or promote this control as a qualified release.",
        "source_sha256": {str(path): shared.sha256(path) for path in files},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != control:
            raise ValueError("Frozen derangement protocol changed")
    else:
        shared.save(lock, control)
    return control


def assignment(plan, windows):
    before = [w["target"] for w in windows]
    for attempt in range(plan["max_attempts"]):
        order = sorted(range(len(windows)), key=lambda i: sha256(f"{plan['permutation_salt']}/{attempt}/{i}".encode()).digest())
        after = [before[i] for i in order]
        if all(a != b for a, b in zip(before, after, strict=True)):
            break
    else:
        raise ValueError("Could not find a no-same-target bijection on the original instances")
    if len(set(order)) != len(windows) or Counter(before) != Counter(after):
        raise ValueError("Derangement did not preserve natural observation multiplicities")
    result = [w | {"target": j} for w, j in zip(windows, after, strict=True)]
    rule = {"attempt": attempt, "instance_indices": order, "unchanged_target_instances": 0,
            "source_prefix_count": len(windows), "target_id_count": len(set(before)),
            "per_row_observation_counts": {str(k): v for k, v in sorted(Counter(before).items())}}
    path = REPORT / "assignment.json"
    if path.exists():
        if base.read(path) != rule:
            raise ValueError("The natural instance assignment changed")
    else:
        shared.save(path, rule)
    return result


def tensor_hash(value):
    return sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def captured(model, head, tail, truth, windows, fit):
    hashes = []

    def hidden_output(_module, _inputs, output):
        hashes.append(tensor_hash(output.last_hidden_state))

    handler = model.model.register_forward_hook(hidden_output)
    try:
        features = conditional.capture_natural(model, head, tail, truth, windows, fit[2], fit[1])
    finally:
        handler.remove()
    return features, hashes


def bf16_exact(a, b):
    return a.dtype == b.dtype == torch.bfloat16 and a.view(torch.int16).equal(b.view(torch.int16))


def build(model, plan, windows, permuted):
    started = perf_counter()
    parent = model.lm_head
    tail = plan["teacher_output_tail"]
    if (parent.basis.shape != (128, conditional.prior.WIDTH)
            or parent.logical_rows.argsort()[-conditional.prior.TAIL:].tolist() != tail):
        raise ValueError("Unexpected physical rank-128 control head")
    states, _ = first.capture(model, plan["output_fit"])
    dense = conditional.prior.previous.teacher_output(parent.weight.device)
    _, normalizers = first.posterior(states, dense)
    truth = dense[tail]
    del dense
    fit = conditional.fit_data(parent, states, truth, normalizers)
    natural, matched_hashes = captured(model, parent, tail, truth, windows, fit)
    deranged, permuted_hashes = captured(model, parent, tail, truth, permuted, fit)
    if matched_hashes != permuted_hashes or not torch.equal(natural[3], deranged[3]):
        raise ValueError("Changing only the labels altered an input, hidden state, or target multiplicity")
    match_coef, match_bias, match_detail = conditional.guard(parent, states, normalizers, fit,
                                                            conditional.solve(parent, fit, natural))
    archived = conditional.prior.projected.witnesses.stored_head(MATCHED, parent.weight.device)
    if (not bf16_exact(match_coef, archived.coefficients) or not bf16_exact(match_bias, archived.bias)
            or match_detail["dose"] != plan["matched_actual_dose"]):
        mismatch = {"coefficient_values_differ": int(match_coef.view(torch.int16).ne(archived.coefficients.view(torch.int16)).sum()),
                    "bias_values_differ": int(match_bias.view(torch.int16).ne(archived.bias.view(torch.int16)).sum()),
                    "replay_dose": match_detail["dose"]}
        shared.save(REPORT / "matched_replay_mismatch.json", mismatch)
        raise ValueError(f"The qualified matched BF16 head did not replay bit-exactly: {mismatch}")
    coefficients, bias, detail = conditional.guard(parent, states, normalizers, fit,
                                                   conditional.solve(parent, fit, deranged))
    if detail["dose"] != match_detail["dose"] or detail["protected_rows"] != match_detail["protected_rows"]:
        raise ValueError("The deranged arm must retain the same actual dose and protected row count")
    params = conditional.prior.evaluator.fields(parent, parent.basis.detach(), coefficients, bias)
    cpu = {key: value.cpu().contiguous() for key, value in params.items()}
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    with patch.multiple(conditional.prior.previous, OUT=OUT, PARAMETERS={ROLE: conditional.PARAMETERS}):
        artifact = conditional.prior.previous.export_or_check(conditional.CONTROL, ROLE, cpu, widths)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
        "roles": {ROLE: artifact | detail},
        "assignment_sha256": shared.sha256(REPORT / "assignment.json"),
        "natural_fit_windows_sha256": shared.sha256(Path(plan["matched_windows"])),
        "natural_fit_windows": len(windows),
        "natural_fit_distinct_targets": len({row["target"] for row in windows}),
        "natural_fit_prefix_tokens": sum(len(row["ids"]) for row in windows),
        "all_natural_hidden_batch_sha256": matched_hashes,
        "natural_prefix_hidden_states_bit_equal": True,
        "matched_replay_coefficients_and_bias_bit_equal": True,
        "matched_replay_fit_detail": match_detail,
        "common_covariance_cholesky_sha256": tensor_hash(fit[1]),
        "common_original_fit_log_partition_sha256": {domain: tensor_hash(z) for domain, z in normalizers.items()},
        "candidate_coefficients_sha256": tensor_hash(coefficients),
        "candidate_bias_sha256": tensor_hash(bias),
        "archived_matched_coefficients_sha256": tensor_hash(archived.coefficients),
        "archived_matched_bias_sha256": tensor_hash(archived.bias),
        "fit_seconds": perf_counter() - started,
    })
    print("Certified exact matched replay; deranged package written", artifact | detail, flush=True)


def compare_reports(scoring):
    here = REPORT / ROLE
    paired = {"development": {}, "independent": {}}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        paired["development"][task] = {
            "deranged_vs_qualified_matched": shared.compare(MATCHED_REPORT / rel, here / rel),
            "deranged_vs_nested128": shared.compare(conditional.CONTROL_REPORT / rel, here / rel),
        }
    for task in scoring["holdout_settings"]:
        rel = Path("holdout") / f"{task}.jsonl"
        paired["independent"][task] = {"deranged_vs_qualified_matched": shared.compare(MATCHED_REPORT / rel, here / rel)}
    return paired


@torch.inference_mode()
def run(plan, devices, windows, permuted):
    outcome = REPORT / "outcome.json"
    if outcome.exists() and base.read(outcome)["finished"]:
        return
    tokenizer = Tokenizer.from_file(str(conditional.CONTROL / "tokenizer.json"))
    model = conditional.anchors.load(conditional.CONTROL, devices)
    scoring = base.read(shared.REPORT / "protocol.json")
    with shared.olmo_layer_rope(model):
        receipt_file = REPORT / "construction.json"
        if not receipt_file.exists():
            build(model, plan, windows, permuted)
        construction = base.read(receipt_file)
        receipt = construction["roles"][ROLE]
        if (construction["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or construction["assignment_sha256"] != shared.sha256(REPORT / "assignment.json")
                or receipt["manifest_sha256"] != shared.sha256(OUT / ROLE / MANIFEST)):
            raise ValueError("The frozen training assignments or physical candidate changed")
        dev_receipt = REPORT / ROLE / "admission.json"
        held_receipt = REPORT / ROLE / "holdout.json"
        with patch.multiple(conditional.prior.previous, OUT=OUT, PARAMETERS={ROLE: conditional.PARAMETERS}):
            if not dev_receipt.exists():
                with conditional.prior.previous.installed(model, ROLE, receipt), patch.object(conditional.prior.evaluator, "REPORT", REPORT):
                    conditional.prior.evaluator.native_development(model, ROLE, tokenizer, scoring)
            dev = base.read(dev_receipt)
            shared.save(REPORT / "mechanism_independent_run.json", {
                "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                "development_sha256": shared.sha256(dev_receipt), "original_development_admitted": dev["admitted"],
                "purpose": "predeclared paired mechanism control only", "promoted": False,
            })
            if not held_receipt.exists():
                with conditional.prior.previous.installed(model, ROLE, receipt), patch.object(shared, "REPORT", REPORT):
                    shared.save(held_receipt, shared.evaluate(model, tokenizer, scoring, ROLE, "holdout"))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    held = base.read(held_receipt)
    shared.save(REPORT / "paired_original_language.json", compare_reports(scoring))
    shared.save(outcome, {
        "role": ROLE, "original_development_admitted": dev["admitted"],
        "all_independent_pass": len(held) == 3 and all(v["passes_2pct"] for v in held.values()),
        "mechanism_independent_completed": len(held) == 3, "original_utility": None, "promoted": False,
        "finished": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
    plan = freeze(devices)
    windows = base.read(Path(plan["matched_windows"]))
    permuted = assignment(plan, windows)
    if args.stage == "run":
        with ExitStack() as files:
            for gpu in (5, 6):
                lease = files.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices, windows, permuted)
