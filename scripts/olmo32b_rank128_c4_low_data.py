"""Select a rank-128 natural-prefix subset using only the original FIT logits."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import olmo32b_rank128_c4_tail as full


conditional = full.conditional
base, shared, first = conditional.base, conditional.shared, conditional.first
REPORT = full.REPORT.with_name("rank128_c4_fit_risk_4096")
OUT = full.OUT.with_name(REPORT.name)
ROLE = "rank128_c4_fit_risk_4096"
ROLES = (ROLE,)
MATCHED = full.OUT / full.ROLE
MATCHED_REPORT = full.REPORT / full.ROLE
SOURCE = full.REPORT / "natural_fit_windows.json"
PREFIX_CAP, SELECT_IDS, CONTEXT = 4096, 64, 64
SALT = "olmo32b-rank128-c4-fit-risk-one-context-v1"


def freeze(devices):
    outcome_path = full.REPORT / "outcome.json"
    construction_path = full.REPORT / "construction.json"
    plan_path = full.REPORT / "protocol.json"
    outcome = base.read(outcome_path)
    construction = base.read(construction_path)
    enrollment = base.read(plan_path)
    source_sha = shared.sha256(SOURCE)
    windows = base.read(SOURCE)
    if (outcome != {"selected": full.ROLE, "independent_pass": True, "original_utility": "pass", "finished": True}
            or source_sha != construction["natural_fit_windows_sha256"]
            or shared.sha256(MATCHED / conditional.prior.MANIFEST) != construction["roles"][full.ROLE]["manifest_sha256"]
            or len(windows) != 221 or len({w["target"] for w in windows}) != 167
            or any(len(w["ids"]) != CONTEXT for w in windows)):
        raise ValueError("The qualified rank-128 model or its original C4 window registry changed")
    scoring = base.read(shared.REPORT / "protocol.json")
    refs = (Path(__file__), Path(full.__file__), Path(conditional.__file__), plan_path, outcome_path, construction_path,
            SOURCE, full.REPORT / "natural_fit_provenance.json", full.REPORT / "physical_axis_audit.json",
            MATCHED / conditional.prior.MANIFEST, MATCHED / first.LAYOUT,
            conditional.CONTROL / conditional.prior.MANIFEST, conditional.CONTROL / first.LAYOUT,
            conditional.CONTROL / "tokenizer.json", conditional.CONTROL / first.INDEX, conditional.CONTROL / "overlay.json",
            conditional.REPORT / "protocol.json", conditional.REPORT / "outcome.json",
            shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
            first.accepted.GLOBAL / "teacher/fresh_c4.jsonl", MATCHED_REPORT / "admission.json",
            MATCHED_REPORT / "holdout.json", MATCHED_REPORT / "original_utility/quality_gate_decisions.json",
            MATCHED_REPORT / "fresh_c4.jsonl", *(MATCHED_REPORT / "development" / f"{task}.jsonl" for task in shared.TASKS),
            *(MATCHED_REPORT / "holdout" / f"{task}.jsonl" for task in scoring["holdout_settings"]))
    plan = {
        "devices": list(map(str, devices)), "role": ROLE, "qualified_matched_role": full.ROLE,
        "physical_parameters": conditional.PARAMETERS, "rank": 128, "output_fit": enrollment["output_fit"],
        "teacher_output_tail": enrollment["teacher_output_tail"], "max_new_model_prefix_tokens": PREFIX_CAP,
        "target_distinct_ids": SELECT_IDS, "prefix_tokens_per_window": CONTEXT,
        "qualified_c4_train_registry_docs": len(windows), "qualified_c4_train_registry_ids": len({w["target"] for w in windows}),
        "qualified_c4_train_registry_sha256": source_sha,
        "prior_c4_cpu_only_scan": base.read(full.REPORT / "natural_fit_provenance.json")["training_scan_tokens_cpu_only"],
        "window_tie_salt": SALT,
        "ranking": "On the unchanged 8,188 FIT states, compute the already frozen rank-128 row priority: "
                   "equal-domain posterior-weighted squared positive native logit miss on each row's 24 highest "
                   "teacher-posterior contexts, times fourth root of mean domain peak teacher posterior. "
                   "Consider only the 167 target IDs in the earlier sealed C4 train registry. Pick the 64 "
                   "highest priorities, tie by logical ID. Use exactly one archived 64-token prefix for each "
                   "chosen ID (minimum SHA over salt, archived document ID, and numeric position). "
                   "Never forward any remaining C4 windows to choose or fit this arm. Do not use development "
                   "text, labels, IDs, or outcomes to select rows or contexts.",
        "fit_and_admission": "One sequential lower-data arm on the same body/rank, solver, bias and coefficient "
                             "storage, natural weight, 2x FIT mass guard, dose grid and actual full dose as the "
                             "already qualified broader arm. Use the original physical generation and all quality "
                             "gates. Score independent text only if original development admits, then all original "
                             "utility only after all independent gates pass.",
        "dose_grid": list(conditional.DOSES), "required_actual_dose": construction["roles"][full.ROLE]["dose"],
        "source_sha256": {str(path): shared.sha256(path) for path in refs},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The sealed 4,096-token protocol changed")
    else:
        shared.save(lock, plan)
    return plan


def select_windows(plan, fit):
    _, _, _, _, log_prob, misses, _ = fit
    vulnerability = torch.stack([(torch.softmax(.5 * log_prob[d], dim=1) * misses[d].square()).sum(1)
                                 for d in log_prob]).mean(0)
    peak = torch.stack([p[:, 0] for p in log_prob.values()]).logsumexp(0)
    priorities = (vulnerability.log() + .25 * peak).cpu().tolist()
    offsets = {word: j for j, word in enumerate(plan["teacher_output_tail"])}
    candidates = defaultdict(list)
    for window in base.read(SOURCE):
        candidates[window["target"]].append(window)
    chosen = sorted(candidates, key=lambda word: (-priorities[offsets[word]], word))[:SELECT_IDS]
    windows = []
    for word in chosen:
        selection = min(candidates[word], key=lambda w: sha256(f"{SALT}/{w['document']}/{w['position']}".encode()).digest())
        windows.append(selection)
    if len(windows) != SELECT_IDS or sum(len(w["ids"]) for w in windows) != PREFIX_CAP:
        raise ValueError("The selected genuine C4 context input does not match the 4,096-token plan")
    position = REPORT / "natural_fit_windows.json"
    if position.exists():
        if base.read(position) != windows:
            raise ValueError("The FIT-only ranked windows changed before restart")
    else:
        shared.save(position, windows)
    shared.save(REPORT / "selection_fit_only.json", {
        "source_sha256": shared.sha256(SOURCE), "selected_windows_sha256": shared.sha256(position),
        "registry_ids_considered": len(candidates),
        "ranking": [{"target": word, "log_priority": priorities[offsets[word]],
                     "registry_contexts": len(candidates[word])} for word in chosen],
        "c4_model_forward_before_selection": 0,
        "prior_c4_cpu_only_scan_tokens": plan["prior_c4_cpu_only_scan"],
        "new_cpu_scan_tokens": 0,
    })
    return windows


def forward_selected(model, head, tail, truth, windows, fit):
    observed = []

    def record_inputs(_module, _args, kwargs):
        observed.extend(kwargs["input_ids"].cpu().tolist())

    handler = model.model.register_forward_pre_hook(record_inputs, with_kwargs=True)
    try:
        measurements = conditional.capture_natural(model, head, tail, truth, windows, fit[2], fit[1])
    finally:
        handler.remove()
    if observed != [window["ids"] for window in windows]:
        raise ValueError("The exact forwarded prefixes differ from the selected subset")
    return measurements, sum(map(len, observed))


def build(model, plan):
    started = perf_counter()
    parent = model.lm_head
    tail = plan["teacher_output_tail"]
    if (parent.basis.shape != (128, conditional.prior.WIDTH)
            or parent.logical_rows.argsort()[-conditional.prior.TAIL:].tolist() != tail):
        raise ValueError("Unexpected physical rank-128 parent")
    states, gold = first.capture(model, plan["output_fit"])
    dense = conditional.prior.previous.teacher_output(parent.weight.device)
    _, normalizers = first.posterior(states, dense)
    truth = dense[tail]
    del dense
    fit = conditional.fit_data(parent, states, truth, normalizers)
    windows = select_windows(plan, fit)
    natural, actual = forward_selected(model, parent, tail, truth, windows, fit)
    coef, bias, fit_detail = conditional.guard(parent, states, normalizers, fit, conditional.solve(parent, fit, natural))
    if fit_detail["dose"] != plan["required_actual_dose"]:
        raise ValueError("The lower-data control must retain the matched full dose")
    values = conditional.prior.evaluator.fields(parent, parent.basis.detach(), coef, bias)
    cpu = {key: value.cpu().contiguous() for key, value in values.items()}
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    with patch.multiple(conditional.prior.previous, OUT=OUT, PARAMETERS={ROLE: conditional.PARAMETERS}):
        receipt = conditional.prior.previous.export_or_check(conditional.CONTROL, ROLE, cpu, widths)
    tail_tensor = torch.tensor(tail, device=parent.weight.device)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "roles": {ROLE: receipt | fit_detail},
        "natural_fit_windows_sha256": shared.sha256(REPORT / "natural_fit_windows.json"),
        "original_registry_sha256": shared.sha256(SOURCE),
        "fit_only_selection_sha256": shared.sha256(REPORT / "selection_fit_only.json"),
        "natural_fit_windows": len(windows), "natural_fit_distinct_targets": len({w["target"] for w in windows}),
        "natural_fit_total_prefix_tokens": actual, "observed_natural_prefixes_equal_selected": True,
        "unselected_c4_prefixes_forwarded": 0,
        "archived_fit_positions": {d: len(x) for d, x in states.items()},
        "archived_fit_natural_tail_targets": {d: int(torch.isin(ids, tail_tensor).sum()) for d, ids in gold.items()},
        "seconds": perf_counter() - started,
    })
    print("4096-token native candidate exported", receipt | fit_detail, flush=True)


def paired():
    candidate = REPORT / ROLE
    direct = {"development": {}, "independent": {}}
    for task in (*shared.TASKS, "fresh_c4"):
        rel = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        direct["development"][task] = shared.compare(MATCHED_REPORT / rel, candidate / rel)
    if (candidate / "holdout.json").exists():
        for task in base.read(candidate / "holdout.json"):
            p = Path("holdout") / f"{task}.jsonl"
            direct["independent"][task] = shared.compare(MATCHED_REPORT / p, candidate / p)
    shared.save(REPORT / "paired_qualified_language.json", direct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
    plan = freeze(devices)
    if args.stage == "run":
        with ExitStack() as files:
            for gpu in (5, 6):
                lease = files.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            with patch.multiple(full, REPORT=REPORT, OUT=OUT, ROLE=ROLE, ROLES=ROLES, build=build):
                full.run(plan, devices)
        paired()
