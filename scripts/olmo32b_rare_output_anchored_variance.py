"""Match ordinary native output variance with fixed shared basis and anchor rows."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_rare_output_conditional_basis as previous
import torch
from torch.nn import functional as F

first, anchors, witnesses = previous.first, previous.anchors, previous.witnesses
base, shared = previous.base, previous.shared
REPORT = anchors.REPORT / "anchored_output_variance_1024"
OUT = anchors.OUT / "anchored_output_variance_1024"
ROLE = "anchored_variance"
SOURCE = previous.OUT / previous.ROLES[0]


def freeze(devices):
    lock = REPORT / "protocol.json"
    if lock.exists():
        plan = base.read(lock)
        if plan["devices"] != list(map(str, devices)):
            raise ValueError("Use the frozen CUDA devices")
        for source, digest in plan["source_sha256"].items():
            if shared.sha256(Path(source)) != digest:
                raise ValueError(f"Frozen reference changed {source}")
        return plan
    parent = base.read(previous.REPORT / "protocol.json")
    prior = base.read(previous.REPORT / "paired_results.json")
    bundle = base.read(SOURCE / first.accepted.MANIFEST)
    reports = {
        "old_1024": previous.REPORT / previous.ROLES[0],
        "first_use_reallocated_1024": previous.REPORT / previous.ROLES[1],
        "qualified_1515": previous.previous.REPORT / previous.previous.ROLES[0],
    }
    if prior["utility_admitted"] or any(base.read(reports[name] / "admission.json")["admitted"]
                                        for name in ("old_1024", "first_use_reallocated_1024")):
        raise ValueError("Recovery is reserved for the two sealed development failures")
    files = {Path(__file__), Path(previous.__file__), Path(first.__file__), Path(shared.__file__),
             Path(anchors.__file__), Path(witnesses.__file__), Path(first.multi.__file__),
             SOURCE / first.accepted.MANIFEST, first.PARENT / first.accepted.MANIFEST,
             first.PARENT / "tokenizer.json", previous.REPORT / "protocol.json", previous.REPORT / "construction.json",
             previous.REPORT / "paired_results.json", shared.REPORT / "protocol.json",
             first.accepted.GLOBAL / "protocol.json", first.accepted.GLOBAL / "teacher/fresh_c4.jsonl",
             Path(__file__).with_name("score_olmo32b_vocab_branch_general.py")}
    for report in reports.values():
        files |= {report / "development" / f"{task}.jsonl" for task in shared.TASKS}
        files |= {report / "fresh_c4.jsonl", report / "admission.json"}
    plan = {
        "source_sha256": {str(source): shared.sha256(source) for source in sorted(files)},
        "devices": list(map(str, devices)), "role": ROLE, "fit": parent["fit"], "check": parent["check"],
        "tail": parent["rare_ids"], "physical_parameters": bundle["physical_parameters"],
        "source_rank": parent["rank"], "fit_inputs_reused": 8192, "check_inputs_reused": 8192,
        "new_real_inputs": 0, "new_synthetic_inputs": 0,
        "scope": "An adaptive follow-up to the public frozen 1024 development boundary. The same development "
                 "texts are descriptive continuation of the standard gate, not a fresh independent panel. "
                 "No evaluation examples, target IDs, or logits enter coefficient construction.",
        "amplitude": "Measure the true BF16 target logits y, FP32 sum a of the four gathered BF16 "
                     "anchor logits, and BF16 two-GEMM shared contribution s at every original FIT "
                     "state. Average the two within-domain central covariance moments equally. "
                     "Solve Var(a+alpha*s) = Var(y) per row. Choose the real root nearest one among "
                     "nonnegative roots. If no such root, choose the vertex of the variance function "
                     "before clipping to [0.5,1.5]. Round the scaled existing coefficients to BF16. "
                     "The basis, row layout and four BF16 gains remain exact. No extra tensors persist.",
        "zero_shared_variance": "Keep alpha=1 if the measured shared variance is 1e-12 or less.",
        "bias": "On the same original FIT match exact teacher mean probability mass by the original "
                "equal-domain bias rule. Remeasure variance after end-to-end BF16 rounding.",
        "controls": "Read the previously scored equal-parameter pure PCA 1024 arm, without rescoring or "
                    "picking evaluation examples. The previously scored conditional basis and passed 1515 "
                    "serve as context, not construction.",
        "references": {name: str(report) for name, report in reports.items()},
        "gates": parent["gates"],
        "continuation": "Keep the three original +2% eligibility panels and exact parity unchanged; open "
                        "the still untouched independent panels for this new artifact only after admitted. "
                        "Continue to original downstream utility only after all three independent pass.",
    }
    if plan["physical_parameters"] != 30_802_534_656 or plan["source_rank"] != 1024:
        raise ValueError("The adaptive case did not preserve the exact physical 1024 budget")
    shared.save(lock, plan)
    return plan


def moments(model, head, states, tail):
    result = {}
    for name, frame in states.items():
        a, s, y, z = [], [], [], []
        for h in frame.split(256):
            dense = F.linear(h, head.weight)
            atom = dense[:, head.ancestors].float()
            a.append((atom * head.anchor_gains.float()).sum(-1))
            s.append(F.linear(F.linear(h, head.basis), head.coefficients).float())
            full = model.lm_head(h).float()
            y.append(full[:, tail])
            z.append(full.logsumexp(-1))
        result[name] = tuple(map(torch.cat, (a, s, y, z)))
    return result


def scale(rows):
    covariances = []
    for anchor, shared_part, true, _ in rows.values():
        a = anchor - anchor.mean(0)
        s = shared_part - shared_part.mean(0)
        covariances.append(torch.stack((a.square().mean(0), s.square().mean(0),
                                        (a*s).mean(0), true.var(0, correction=0))))
    va, vs, cov, vy = torch.stack(covariances).mean(0)
    determinant = cov.square() + vs * (vy-va)
    denominator = vs.clamp_min(1e-12)
    adjustment = determinant.clamp_min(0).sqrt() / denominator
    center = -cov / denominator
    two = torch.stack((center - adjustment, center + adjustment))
    distances = torch.where((two >= 0) & (determinant >= 0)[None], (two-1).abs(), float("inf"))
    value = two.gather(0, distances.argmin(0, keepdim=True)).flatten()
    value = torch.where(distances.isfinite().any(0), value, center)
    value = torch.where(vs > 1e-12, value, 1.0)
    return value.clamp(.5, 1.5), {"no_positive_real_root": int((~distances.isfinite().any(0)).sum()),
                                 "scales_at_clip": int(((value<=.5) | (value>=1.5)).sum())}


def measure(frames, data, old, new, tail):
    all_domain = {}
    for domain, states in frames.items():
        prior, candidate = [], []
        for h in states.split(256):
            prior.append(old(h).float().index_select(-1, tail))
            candidate.append(new(h).float().index_select(-1, tail))
        original = data[domain][2].var(0, correction=0)
        all_domain[domain] = {}
        for name, values in (("old_1024", prior), (ROLE, candidate)):
            native = torch.cat(values)
            absolute = (native - data[domain][2]).abs()
            error = (native.var(0, correction=0) / original.clamp_min(1e-10)).log().abs()
            all_domain[domain][name] = {"mean_absolute_log_variance_error": float(error.mean()),
                                        "p95_abs_log_variance_error": float(error.quantile(0.95)),
                                        "ordinary_mae": float(absolute.mean())}
    return all_domain


def build(plan, model, device):
    this_start = monotonic()
    old = witnesses.stored_head(SOURCE, device)
    tail = torch.tensor(plan["tail"], device=device)
    previous_support = old.logical_rows.argsort()[-len(tail):]
    if not previous_support.equal(tail):
        raise ValueError("Fixed physical output support changed")
    fit, _ = first.capture(model, plan["fit"])
    observed = moments(model, old, fit, tail)
    alpha, scale_evidence = scale(observed)
    keys = "weight", "basis", "anchor_gains"
    values = {"lm_head." + name: getattr(old, name).detach() for name in keys}
    values["lm_head.coefficients"] = (old.coefficients.float() * alpha[:, None]).bfloat16().contiguous()
    values["lm_head.bias"] = torch.zeros_like(old.bias)
    compact = anchors.AnchoredReadout(values, old.logical_rows, old.ancestors)
    exact = model.lm_head.weight[tail]
    z = {name: all_moments[3] for name, all_moments in observed.items()}
    fit_mass = anchors.moments(fit, z, exact, compact)
    values["lm_head.bias"] = first.correction(fit_mass)[first.ROLES[1]]
    if any(t.dtype != torch.bfloat16 or not t.isfinite().all() for t in values.values()):
        raise ValueError("Nonfinite variance-aligned BF16 parameters")
    parent = base.read(first.PARENT / first.accepted.MANIFEST)
    physical = parent["physical_parameters"] - model.lm_head.weight.numel() + sum(v.numel() for v in values.values())
    if physical != plan["physical_parameters"]:
        raise ValueError("Variance alignment added physical parameters")
    with patch.object(first, "OUT", OUT):
        receipt = first.export(ROLE, parent, values, torch.cat((old.logical_rows, old.ancestors.flatten())).int(), physical)
    new = witnesses.stored_head(OUT / ROLE, device)
    if any(not getattr(new, key).equal(getattr(old, key)) for key in (*keys, "ancestors", "logical_rows")):
        raise ValueError("Exact BF16 anchors or shared basis changed on reload")
    fit_metrics = measure(fit, observed, old, new, tail)
    del observed, fit, fit_mass, compact
    check, _ = first.capture(model, plan["check"])
    seen = moments(model, old, check, tail)
    ordinary = measure(check, seen, old, new, tail)
    del seen
    tail_metrics = previous.check_complement(model, {"old_1024": old, ROLE: new}, tail, check, plan["check"])
    result = {"physical_parameters": physical, "artifact": receipt,
              "safetensors_bytes": sum(p.stat().st_size for p in (OUT / ROLE).glob("*.safetensors")),
              "fit_native_variance": fit_metrics, "check_native_variance": ordinary, "check_first_use": tail_metrics,
              "scale_distribution_p05_p50_p95": alpha.quantile(alpha.new_tensor([.05, .5, .95])).tolist(),
              "scale_bounds": scale_evidence, "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
              "build_native_checks_seconds": monotonic() - this_start}
    shared.save(REPORT / "construction.json", result)
    print("Same-size native variance artifact and ordinary checks", result, flush=True)


@torch.inference_mode()
def run(plan, devices):
    with patch.object(first.multi, "ROLE", "static_refit"):
        model = first.multi.load_multi(first.PARENT, devices)
    passed = False
    with shared.olmo_layer_rope(model):
        if not (REPORT / "construction.json").exists():
            build(plan, model, devices[0])
        locked = base.read(REPORT / "construction.json")
        if (locked["protocol_sha256"] != shared.sha256(REPORT / "protocol.json")
                or locked["artifact"]["manifest_sha256"] != shared.sha256(OUT / ROLE / first.accepted.MANIFEST)):
            raise ValueError("The independent candidate changed after writeout")
        dest = REPORT / ROLE
        dest.mkdir(exist_ok=True)
        model.set_output_embeddings(witnesses.stored_head(OUT / ROLE, devices[0]))
        if sum(t.numel() for t in model.parameters()) != plan["physical_parameters"]:
            raise ValueError("Wrong native parameter count on resume")
        gc.collect()
        torch.cuda.empty_cache()
        with patch.object(first, "REPORT", REPORT):
            first.score(model, ROLE, plan)
        with patch.object(previous.previous.reference.reference, "REPORT", REPORT):
            previous.previous.reference.reference.score_comparisons(plan, ROLE)
        if base.read(dest / "admission.json")["admitted"]:
            valid = base.read(dest / "holdout.json")
            passed = len(valid) == 3 and all(record["passes_2pct"] for record in valid.values())
        shared.save(REPORT / "outcome.json", {"utility_admitted": passed, "role": ROLE})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if passed:
        with patch.multiple(previous.previous.reference, REPORT=REPORT, OUT=OUT):
            previous.previous.reference.utility([ROLE], devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--devices", type=int, nargs=2, default=(1, 3))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Two distinct devices are needed")
    devices = [torch.device(f"cuda:{i}") for i in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        fcntl.flock(stack.enter_context((REPORT / "run.lock").open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze(devices)
        print("Frozen same-parameter anchored variance", shared.sha256(REPORT / "protocol.json"), flush=True)
        if args.stage == "run":
            for index in sorted(args.devices):
                lease = stack.enter_context((base.ROOT.parent / f"cuda{index}.lease").open("r+"))
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(devices[0])
            torch.set_float32_matmul_precision("highest")
            run(plan, devices)


if __name__ == "__main__":
    main()
