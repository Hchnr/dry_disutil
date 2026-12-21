"""Check the sole eligible 32-channel singleton without reopening distributed FIT."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import torch

import olmo32b_distributed_ffn_native_packets as packet


trial, base, shared = packet.trial, packet.base, packet.shared
REPORT = packet.REPORT.with_name("block47_native_packet32")
OUT = packet.OUT.with_name(REPORT.name)
ROLE = "rank128_block47_native_packet32"
DEPTH = 47
SAVE = packet.PACKET * 3 * 5120
TARGET = trial.rows.TARGET - SAVE


def protocol(devices):
    source = packet.REPORT / "fit_selection.json"
    fit = base.read(source)
    old = base.read(packet.REPORT / "outcome.json")
    if fit["depths"] is not None or old["fit_selected"] or old["archive_check_pass"] or not old["finished"]:
        raise ValueError("The prerequisite distributed experiment did not close on FIT")
    if (packet.REPORT / "archive_check.json").exists():
        raise ValueError("The prospectively frozen training CHECK is no longer unused")
    passing = [int(depth) for depth, r in fit["singleton_native_fit"].items() if r["passed"]]
    if passing != [DEPTH] or len(fit["packets"][str(DEPTH)]) != packet.PACKET:
        raise ValueError("The independent confirmation requires the sole eligible native FIT packet")
    windows = packet.REPORT / "training_windows.json"
    sources = (Path(__file__), Path(packet.__file__), packet.REPORT / "protocol.json", source,
               packet.REPORT / "outcome.json", windows, trial.PARENT / trial.MANIFEST)
    plan = {"sources_sha256": {str(p): shared.sha256(p) for p in sources}, "devices": list(map(str, devices)),
            "layer_zero_based": DEPTH, "drop": fit["packets"][str(DEPTH)], "candidate_parameters": TARGET,
            "removed_parameters": SAVE, "learned_parameters": 0, "new_training_sources": 0,
            "rule": "Confirm only the unique eligible singleton whose unchanged 32-channel mask was frozen in the "
                    "previous experiment. The distributed experiment returned before forwarding any CHECK inputs. "
                    "Use that untouched pre-existing CHECK split with the same full native model and thresholds. "
                    "Export an actual checkpoint by slicing the same input and output channels. Apply all original "
                    "cold development and subsequent held gates if the CHECK passes."}
    path = REPORT / "protocol.json"
    if path.exists() and base.read(path) != plan:
        raise ValueError("The single-packet confirmation protocol changed")
    if not path.exists():
        shared.save(path, plan)
    return plan, base.read(windows)["windows"]["check"]


@torch.inference_mode()
def build(plan, windows, devices):
    model = trial.rows.load_candidate(trial.PARENT, devices)
    layer = packet.source_layer(model, DEPTH)
    removed = torch.tensor(plan["drop"], device=layer.down_proj.weight.device)
    weights = packet.build_packet(model, DEPTH, removed)
    group = (DEPTH,)
    with shared.olmo_layer_rope(model):
        samples = packet.ids_on_input(model, windows)
        baseline, _ = packet.observe_parent(model, samples, False)
        scores = packet.measure(model, {DEPTH: weights}, group, samples, baseline)
    result = packet.results_by_group({group: scores}, packet.CHECK_MEAN, packet.CHECK_WORST, packet.CHECK_KL)[group]
    check = {"predevelopment_archive_pass": result["passed"], "layers_and_drop": {str(DEPTH): plan["drop"]},
             "per_domain": result["domains"], "per_document": result["documents"],
             "whole_native_bf16_model_vs_parent": True, "protocol_sha256": shared.sha256(REPORT / "protocol.json")}
    shared.save(REPORT / "archive_check.json", check)
    print("Earlier-block singleton native CHECK", result["passed"], result["domains"], flush=True)
    widths = [l.mlp.intermediate_size for l in model.model.layers]
    widths[DEPTH] -= packet.PACKET
    changed = {f"model.layers.{DEPTH}.mlp.{side}.weight": value.cpu().contiguous() for side, value in weights.items()}
    del model, layer, baseline, weights, removed
    gc.collect()
    torch.cuda.empty_cache()
    exporter = trial.prior.previous.exporter
    with patch.multiple(exporter, PARENT=trial.PARENT, OUT=OUT, ROLE=ROLE):
        receipt = exporter.export({"parameters": TARGET}, changed, widths)
    shared.save(REPORT / "construction.json", receipt | {"archive_check_sha256": shared.sha256(REPORT / "archive_check.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(4, 5))
    args = parser.parse_args()
    devices = [torch.device("cuda", n) for n in args.devices]
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(devices[0])
    with ExitStack() as scope:
        for path in (OUT / "run.lock", *(base.ROOT.parent / f"cuda{d.index}.lease" for d in devices)):
            lease = scope.enter_context(path.open("a"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, windows = protocol(devices)
        if not (REPORT / "construction.json").exists():
            build(plan, windows, devices)
        if not (REPORT / "outcome.json").exists():
            with patch.multiple(packet, REPORT=REPORT, OUT=OUT, ROLE=ROLE), patch.multiple(
                    trial, REPORT=REPORT, OUT=OUT, ROLE=ROLE, SAVE=SAVE, TARGET=TARGET, audit=packet.audit):
                trial.evaluate(devices)


if __name__ == "__main__":
    main()
