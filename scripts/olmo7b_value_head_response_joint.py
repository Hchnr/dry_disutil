"""Select a native joint V/O dose without reusing the unopened training check."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch

import olmo7b_value_head_response as study
from drydistill.eval_run import save
from drydistill.olmo_rope import olmo_layer_rope


REPORT = study.REPORT.with_name("value_head_response_joint")
WORK = study.WORK.with_name(REPORT.name)
ROLE = "rank384_value_head_response_joint"
OUT = WORK / ROLE
DOSES, MODES = (4, 3, 2), ("direct", "half_fold", "ridge_fold")


def freeze():
    root = study.REPORT
    old = study.read(root / "protocol.json")
    first = study.read(root / "fit_selection.json")
    result = study.read(root / "outcome.json")
    if first["winner"] is not None or result["fit_selected"] or not result["finished"] or (root / "archive_check.json").exists():
        raise ValueError("The initial wider FIT must close before any of the independent TRAIN inputs is forwarded")
    if first["protocol_sha256"] != study.digest(root / "protocol.json"):
        raise ValueError("The original actual V/O native FIT history changed")
    sources = (Path(__file__), Path(study.__file__), root / "protocol.json", root / "fit_selection.json", root / "outcome.json")
    record = {"source_sha256": {str(f): study.digest(f) for f in sources}, "layout_provenance": str(root / "fit_selection.json"),
              "joint_layer_counts": list(DOSES), "modes": list(MODES), "windows": old["windows"],
              "fit_and_independent_bounds": list(study.CHECK_GATES),
              "rule": "Reuse the exact existing layer packet masks and full ridge directions. Shortlist joint sets in two "
                      "fixed orders: existing native document risk, and minimum native per-layer worst-domain KL. Test "
                      "2/3/4 layers in each order with uniform direct, half-fold or full-fold O columns. The half fold "
                      "is the mean of the stored BF16 parent-sliced and ridge O operands rounded once. Choose the largest "
                      "passing joint model under the already-frozen stricter independent limits, then smallest native "
                      "cross-domain NLL risk. Require the same limits on untouched original TRAIN CHECK before cold gates.",
              "official_gate": old["official_gate"]}
    sealed = REPORT / "protocol.json"
    if sealed.exists() and study.read(sealed) != record:
        raise ValueError("The separate native joint-dose protocol changed")
    if not sealed.exists():
        save(sealed, record)
    return record, first


def shortlist(first):
    metrics = {int(d): modes for d, modes in first["native_single_layer"].items()}
    risk = {d: min((study.priority(r), mode) for mode, r in modes.items()) for d, modes in metrics.items()}
    divergence = {d: min(max(v["mean_kl"] for v in r["domains"].values()) for r in modes.values()) for d, modes in metrics.items()}
    orders = (sorted(metrics, key=lambda d: (risk[d], d)), sorted(metrics, key=lambda d: (divergence[d], d)))
    return sorted({tuple(sorted(order[:dose])) for order in orders for dose in DOSES}, key=lambda t: (len(t), t))


@torch.inference_mode()
def run_fit(plan, first, device):
    model = study.load_paired_parent_vocab(study.PARENT, device)
    proposals = shortlist(first)
    active_layers = sorted({d for pack in proposals for d in pack})
    package, layout, marks = {}, {}, {}
    with study.olmo_layer_rope(model):
        fit, snapshots = study.baseline(model, plan["windows"]["fit"], True)
        for d in active_layers:
            keep, options, facts = study.packet(model.model.layers[d], snapshots[d])
            if keep != first["keep"][str(d)]:
                raise ValueError("Initial frozen V/O coordinates were not exactly reproduced")
            first_value, direct = options["direct"]
            _, folded = options["ridge_fold"]
            layout[d] = keep
            package[d] = options | {"half_fold": (first_value, ((direct.float()+folded.float())*0.5).bfloat16())}
            marks[d] = facts
        del snapshots
        configs = {"-".join(map(str, group)) + "/" + mode: {d: mode for d in group} for group in proposals for mode in MODES}
        scores = {}
        for name, choice in configs.items():
            docs = study.measure(model, plan["windows"]["fit"], fit, package, layout, choice)
            score = study.summaries({name: docs}, study.CHECK_GATES)[name]
            scores[name] = score
            print("V/O joint FIT", name, score["passed"], score["domains"], flush=True)
        valid = [n for n, evidence in scores.items() if evidence["passed"]]
        choice = min(valid, key=lambda n: (-len(configs[n]), study.priority(scores[n]), n), default=None)
        sealed = {"protocol_sha256": study.digest(REPORT / "protocol.json"), "winner": choice,
                  "choices": None if choice is None else {str(d): kind for d, kind in configs[choice].items()},
                  "keep": {str(d): v for d, v in layout.items()}, "all_joint_native_fit": scores,
                  "layout_verified_against_initial_frozen_fit": True, "ridge_profiles": {str(k): v for k, v in marks.items()}}
        save(REPORT / "fit_selection.json", sealed)
        if choice is None:
            save(REPORT / "outcome.json", {"fit_selected": False, "train_archive_pass": False, "finished": True})
            return None
        del fit
        check_source = plan["windows"]["check"]
        reference, _ = study.baseline(model, check_source, False)
        selected = configs[choice]
        check = study.summaries({"candidate": study.measure(model, check_source, reference, package, layout, selected)},
                                study.CHECK_GATES)["candidate"]
    save(REPORT / "archive_check.json", check | {"selected": choice,
         "fit_selection_sha256": study.digest(REPORT / "fit_selection.json")})
    print("V/O untouched TRAIN gate", choice, check["passed"], check["domains"], flush=True)
    values = {f"model.layers.{d}.self_attn.{side}.weight": value.cpu().contiguous()
              for d, variant in selected.items() for side, value in zip(("v_proj", "o_proj"), package[d][variant], strict=True)}
    del model, package, reference
    gc.collect()
    torch.cuda.empty_cache()
    return sealed, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda", args.device)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(device)
    with ExitStack() as scope:
        for path in (WORK / "run.lock", study.archive.base.ROOT.parent / f"cuda{args.device}.lease"):
            lock = scope.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, first = freeze()
        if (REPORT / "outcome.json").exists() or (REPORT / "physical_audit.json").exists():
            return
        for file, checksum in study.read(study.REPORT / "protocol.json")["parent_physical_files"].items():
            study.original.source.verify(study.PARENT / file, checksum)
        result = run_fit(plan, first, device)
        if result is not None:
            with patch.multiple(study, REPORT=REPORT, WORK=WORK, OUT=OUT, ROLE=ROLE):
                study.export(*result)
            if not study.read(REPORT / "archive_check.json")["passed"]:
                save(REPORT / "outcome.json", {"fit_selected": True, "train_archive_pass": False, "finished": True})


if __name__ == "__main__":
    main()
