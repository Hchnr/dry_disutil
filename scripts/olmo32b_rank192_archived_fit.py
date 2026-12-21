"""Test the midpoint BF16 readout rank using only the previously locked FIT inputs."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

import olmo32b_rank128_conditional_tail as conditional
import olmo32b_rank128_c4_low_data as lower


prior = conditional.prior
base, shared, first, anchors = prior.base, prior.shared, prior.first, prior.anchors
REPORT = prior.REPORT.with_name("rank192_archived_fit")
OUT = prior.OUT.with_name(REPORT.name)
PARENT = prior.PARENT
MANIFEST = prior.MANIFEST
RANK = (prior.RANKS[prior.ROLES[0]] + prior.RANKS[prior.ROLES[1]]) // 2
TARGET = prior.PARENT_PARAMETERS - (prior.OLD_RANK - RANK) * (prior.WIDTH + prior.TAIL)
ROLES = ("rank192_nested", "rank192_fit_conditional")
PEERS = {
    "rank256_archived_fit": (prior.REPORT, prior.ROLES[1], prior.OUT),
    "rank128_4096_new_tokens": (lower.REPORT, lower.ROLE, lower.OUT),
}


def freeze(devices):
    old_lock = prior.REPORT / "protocol.json"
    inherited = base.read(old_lock)
    manifest = base.read(PARENT / MANIFEST)
    if RANK != 192 or manifest["physical_parameters"] != prior.PARENT_PARAMETERS:
        raise ValueError("The accepted nested rank-528 family changed")
    scoring = base.read(shared.REPORT / "protocol.json")
    paths = [Path(__file__), Path(conditional.__file__), Path(prior.__file__), Path(prior.previous.__file__),
             Path(prior.evaluator.__file__), Path(prior.projected.__file__), Path(first.__file__), Path(anchors.__file__),
             old_lock, PARENT / MANIFEST, PARENT / first.INDEX, PARENT / first.LAYOUT, PARENT / "overlay.json",
             PARENT / "tokenizer.json", shared.REPORT / "protocol.json", first.accepted.GLOBAL / "protocol.json",
             first.accepted.GLOBAL / "teacher/fresh_c4.jsonl", prior.previous.body.SOURCE / "source.json",
             prior.previous.body.SOURCE / first.INDEX]
    peer_roots = {}
    head_shard = base.read(PARENT / first.INDEX)["weight_map"]["lm_head.weight"]
    for label, (report, role, weights) in PEERS.items():
        receipt = report / role
        decision = base.read(report / "outcome.json")
        if (decision != {"selected": role, "independent_pass": True, "original_utility": "pass", "finished": True}
                or base.read(receipt / "original_utility/quality_gate_decisions.json")[role]["qualification"] != "pass"):
            raise ValueError("Only previously qualified peers may enter the same-layout comparison")
        peer = weights / role
        peer_manifest = base.read(peer / MANIFEST)
        if (not (peer / first.LAYOUT).samefile(PARENT / first.LAYOUT)
                or not (peer / "tokenizer.json").samefile(PARENT / "tokenizer.json")
                or base.read(peer / first.INDEX)["weight_map"] != base.read(PARENT / first.INDEX)["weight_map"]
                or any(not (peer / k).samefile(PARENT / k) for k in manifest["files"]
                       if k not in {head_shard, first.INDEX, "overlay.json"})):
            raise ValueError("A qualified peer has a different immutable body, tokenizer or logical output layout")
        peer_roots[label] = {"role": role, "report": str(receipt), "native_parameters": peer_manifest["physical_parameters"]}
        paths.extend([report / "outcome.json", peer / MANIFEST, peer / first.LAYOUT, peer / "overlay.json",
                      receipt / "admission.json", receipt / "holdout.json", receipt / "fresh_c4.jsonl",
                      receipt / "original_utility/quality_gate_decisions.json",
                      *(receipt / "development" / f"{name}.jsonl" for name in shared.TASKS),
                      *(receipt / "holdout" / f"{name}.jsonl" for name in scoring["holdout_settings"])])
    plan = {
        "devices": list(map(str, devices)), "physical_parameters": TARGET, "output_rank": RANK,
        "roles_in_admission_order": list(ROLES), "output_fit": inherited["output_fit"],
        "teacher_output_tail": inherited["teacher_output_tail"], "qualified_comparison_peers": peer_roots,
        "new_train_text_scans": 0, "new_train_contexts_forwarded": 0, "new_c4_prefix_tokens": 0,
        "rank_rule": "Use the arithmetic midpoint between the prior uniform global 128 and 256 ranks. "
                     "Both arms retain the identical last 192 ordered BF16 axes of qualified rank528.",
        "nested": "Apply the frozen BF16 whitened residual fit and original tail mass bias calibration "
                  "to the inherited 8,188 FIT positions from 8,192 archived input tokens.",
        "conditional": "Use the same nested192 physical basis and fixed anchors. Reuse the already sealed "
                       "rank128 FIT-only conditional coefficient and bias solve, 6,144 posterior-priority "
                       "rows, per-row teacher-top contexts and the original FIT tail probability-mass guard. "
                       "Do not add any natural target contexts or any new train inputs.",
        "admission": "Score both exported native artifacts against the original native generation and three "
                     "development gates. Prefer the ordinary nested arm if both qualify. Run the original "
                     "three independent panels and full original utility only on the first eligible arm "
                     "and only after each gate. Same-layout comparisons reuse qualified rank256 and "
                     "rank128+4096 archives. They hold the body and vocabulary layout constant, but may "
                     "change the rank and the fitting rule or data at once.",
        "source_sha256": {str(path): shared.sha256(path) for path in paths},
    }
    lock = REPORT / "protocol.json"
    if lock.exists():
        if base.read(lock) != plan:
            raise ValueError("The frozen midpoint-rank experiment changed")
    else:
        shared.save(lock, plan)
    return plan


def build(model, plan):
    start = perf_counter()
    head = model.lm_head
    tail = torch.tensor(plan["teacher_output_tail"], device=head.weight.device)
    if head.basis.shape != (prior.OLD_RANK, prior.WIDTH) or not head.logical_rows.argsort()[-prior.TAIL:].equal(tail):
        raise ValueError("Unexpected parent rank, tail boundary or logical vocabulary order")
    states, gold = first.capture(model, plan["output_fit"])
    dense = prior.previous.teacher_output(head.weight.device)
    truth = dense[tail]
    _, normalizers = first.posterior(states, dense)
    del dense
    scale = torch.linalg.cholesky(anchors.metric(states))
    weighted_anchors = (head.weight[head.ancestors].float() * head.anchor_gains.float().unsqueeze(-1)).sum(1)
    residual = (truth.float() - weighted_anchors) @ scale
    basis = head.basis[-RANK:].detach().contiguous()
    weights, error = prior.projected.fit_coefficients(residual, scale, basis)
    nested_params, nested = prior.evaluator.calibrated(head, basis, weights, states, normalizers, truth)
    fit = conditional.fit_data(nested, states, truth, normalizers)
    new_weights, new_bias, detail = conditional.guard(nested, states, normalizers, fit, conditional.solve(nested, fit))
    fixed_params = prior.evaluator.fields(nested, basis, new_weights, new_bias)
    widths = [layer.mlp.intermediate_size for layer in model.model.layers]
    result = {}
    for role, fields in zip(ROLES, (nested_params, fixed_params), strict=True):
        if any(t.dtype != torch.bfloat16 or not t.isfinite().all() for t in fields.values()):
            raise ValueError("Invalid physical BF16 readout tensor")
        cpu = {key: value.cpu().contiguous() for key, value in fields.items()}
        with patch.multiple(prior.previous, OUT=OUT, PARAMETERS={name: TARGET for name in ROLES}):
            result[role] = prior.previous.export_or_check(PARENT, role, cpu, widths)
        result[role]["retained_rank"] = RANK
        print(role, result[role], flush=True)
    result[ROLES[0]]["fit_whitened_residual_fraction"] = error
    result[ROLES[1]].update(detail)
    shared.save(REPORT / "construction.json", {
        "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "roles": result,
        "original_fit_inputs": sum(len(window["ids"]) for domain in plan["output_fit"].values() for window in domain),
        "original_fit_positions": {d: len(value) for d, value in states.items()},
        "original_fit_target_tail_hits": {d: int(torch.isin(value, tail).sum()) for d, value in gold.items()},
        "new_train_text_scans": 0, "new_train_contexts_forwarded": 0, "new_c4_prefix_tokens": 0,
        "construction_export_seconds_after_native_body_load": perf_counter() - start,
    })


def paired(scoring, chosen, held):
    development = {}
    independent = {}
    for task in (*shared.TASKS, "fresh_c4"):
        ref = Path("fresh_c4.jsonl") if task == "fresh_c4" else Path("development") / f"{task}.jsonl"
        development[task] = {
            role: {peer: shared.compare(report / q / ref, REPORT / role / ref)
                   for peer, (report, q, _) in PEERS.items()} for role in ROLES}
        development[task]["conditional_vs_nested"] = shared.compare(REPORT / ROLES[0] / ref, REPORT / ROLES[1] / ref)
    if held:
        for task in scoring["holdout_settings"]:
            ref = Path("holdout") / f"{task}.jsonl"
            independent[task] = {peer: shared.compare(report / q / ref, REPORT / chosen / ref)
                                 for peer, (report, q, _) in PEERS.items()}
    shared.save(REPORT / "paired_same_layout_language.json", {
        "chosen": chosen, "development": development, "independent": independent,
    })


@torch.inference_mode()
def run(plan, devices):
    outcome = REPORT / "outcome.json"
    if outcome.exists() and base.read(outcome)["finished"]:
        return
    tokenizer = Tokenizer.from_file(str(PARENT / "tokenizer.json"))
    scoring = base.read(shared.REPORT / "protocol.json")
    model = anchors.load(PARENT, devices)
    held = {}
    with shared.olmo_layer_rope(model):
        path = REPORT / "construction.json"
        if not path.exists():
            build(model, plan)
        constructed = base.read(path)
        if (constructed["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or any(constructed["roles"][role]["manifest_sha256"] != shared.sha256(OUT / role / MANIFEST) for role in ROLES)):
            raise ValueError("A frozen physical candidate or fit protocol changed")
        with patch.multiple(prior.previous, OUT=OUT, PARAMETERS={name: TARGET for name in ROLES}):
            for role in ROLES:
                if not (REPORT / role / "admission.json").exists():
                    with prior.previous.installed(model, role, constructed["roles"][role]), patch.object(prior.evaluator, "REPORT", REPORT):
                        prior.evaluator.native_development(model, role, tokenizer, scoring)
            chosen = next((r for r in ROLES if base.read(REPORT / r / "admission.json")["admitted"]), None)
            lock = REPORT / "selection.json"
            selection = {"role": chosen, "admission_order": list(ROLES),
                         "receipt_hashes": {r: shared.sha256(REPORT / r / "admission.json") for r in ROLES}}
            if lock.exists() and base.read(lock) != selection:
                raise ValueError("The frozen rank192 selection changed after independent access")
            if not lock.exists():
                shared.save(lock, selection)
            if chosen:
                where = REPORT / chosen / "holdout.json"
                if not where.exists():
                    with prior.previous.installed(model, chosen, constructed["roles"][chosen]), patch.object(shared, "REPORT", REPORT):
                        shared.save(where, shared.evaluate(model, tokenizer, scoring, chosen, "holdout"))
                held = base.read(where)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    paired(scoring, chosen, held)
    passed = len(held) == 3 and all(result["passes_2pct"] for result in held.values())
    original = None
    if passed:
        with patch.multiple(prior.evaluator.prior.reference, REPORT=REPORT, OUT=OUT):
            prior.evaluator.prior.reference.utility([chosen], devices)
        original = base.read(REPORT / chosen / "original_utility/quality_gate_decisions.json")[chosen]["qualification"]
    shared.save(outcome, {"selected": chosen, "independent_pass": passed, "original_utility": original, "finished": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(f"cuda:{i}") for i in (5, 6)]
    plan = freeze(devices)
    if args.stage == "run":
        with ExitStack() as scope:
            for gpu in (5, 6):
                lease = scope.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)
