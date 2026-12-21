"""Identify stage-local, writeback, and cross-stage effects under fixed FFN cuts."""

import gc
from pathlib import Path

import torch
from safetensors import safe_open

import score_qwen15b_ffn_depth_extend as experiment
from drydistill.eval_data import sha256
from drydistill.eval_run import save

prior = experiment.prior
REPORT = experiment.REPORT
OUT = REPORT / "registered_training_group_diagnostic"
CORE = set(range(11, 20))
MODE = {
    "slice_core": ("slice", CORE),
    "slice_outer": ("slice", set(experiment.LAYERS) - CORE),
    "slice_full": ("slice", set(experiment.LAYERS)),
    "fold_core": ("fold", CORE),
    "fold_outer": ("fold", set(experiment.LAYERS) - CORE),
    "fold_full": ("fold", set(experiment.LAYERS)),
}
NAMES = ("gate_proj", "up_proj", "down_proj")


def lock():
    _, training, docs, counts = prior.calibration.inputs()
    chosen = experiment.read(REPORT / "plan.json")
    if docs != chosen["training_only_documents"] or counts != chosen["unique_training_body_positions"]:
        raise ValueError("Depth diagnosis requires the fixed training-only split")
    sources = (Path(__file__), Path(experiment.__file__), Path(prior.__file__), Path(prior.readout.__file__),
               REPORT / "plan.json", REPORT / "fold_fit_decision.json", REPORT / "construction.json",
               REPORT / "probe_per_position.csv", prior.REPORT / "construction.json")
    plan = {"source_sha256": {str(p): sha256(p) for p in sources}, "training_only_documents": docs,
            "token_budget": counts, "core_layers": sorted(i + 1 for i in CORE),
            "arms": {name: {"mode": mode, "changed_layers": sorted(i + 1 for i in layers)}
                     for name, (mode, layers) in MODE.items()},
            "interpretation": "Use only the registered FIT and separate PROBE training examples. Earlier natural "
                              "documents and scores do not enter. Diagnose fixed candidate effects against the "
                              "same parent with full native BF16 original-label NLL. Core is the contiguous "
                              "nine-layer high-budget cluster from the fixed allocation. Probe outputs are "
                              "diagnostic only and do not enter a future fit."}
    OUT.mkdir(exist_ok=True)
    target = OUT / "protocol.json"
    if target.exists() and experiment.read(target) != plan:
        raise ValueError("The diagnostic treatment changed")
    if not target.exists():
        save(target, plan)
    return training


def install(model, widths, original, thin, which):
    for i in experiment.LAYERS:
        layer = model.model.layers[i].mlp
        for name, module in (thin[i] if i in which else original[i]).items():
            setattr(layer, name, module)
        layer.intermediate_size = len(widths[i]) if i in which else original[i]["gate_proj"].out_features


@torch.inference_mode()
def run():
    training = lock()
    fit = experiment.read(REPORT / "fold_fit_decision.json")
    build = experiment.read(REPORT / "construction.json")
    path = Path(build["path"])
    if sha256(path / "model.safetensors") != build["files"]["model.safetensors"]:
        raise ValueError("Previously scored artifact changed")
    model = prior.native(experiment.DEVICE)
    original = {i: {name: getattr(model.model.layers[i].mlp, name) for name in NAMES} for i in experiment.LAYERS}
    weights = {i: {name: m.weight.detach() for name, m in modules.items()} for i, modules in original.items()}
    widths, down, folds = {}, {}, {}
    with safe_open(path / "model.safetensors", framework="pt", device=0) as tensor_file:
        for i, layer in weights.items():
            keep = torch.ones(layer["down_proj"].shape[1], device=experiment.DEVICE, dtype=torch.bool)
            keep[fit["removed_current_physical_channels"][str(i + 1)]] = False
            widths[i] = keep.nonzero().flatten()
            down[i] = layer["down_proj"].index_select(1, widths[i]).contiguous()
            folds[i] = tensor_file.get_tensor(f"model.layers.{i}.mlp.down_proj.weight")
            for name in ("gate_proj", "up_proj"):
                if not tensor_file.get_tensor(f"model.layers.{i}.mlp.{name}.weight").equal(
                        layer[name].index_select(0, widths[i])):
                    raise ValueError("The control failed to match the actual native physical slice")
    arms = {}
    for name, weight in (("slice", down), ("fold", folds)):
        prior.install(model, weights, widths, weight)
        arms[name] = {i: {key: getattr(model.model.layers[i].mlp, key) for key in NAMES}
                      for i in experiment.LAYERS}
    summaries, raw = [], []
    for split in ("fit", "probe"):
        install(model, widths, original, arms["slice"], set())
        inputs = {(d, j + 1): ids for d, roles in training.items() for j, ids in enumerate(roles[split])}
        reference = prior.readout.run_reference(model, inputs, experiment.DEVICE)
        measured = {}
        for arm, (mode, group) in MODE.items():
            install(model, widths, original, arms[mode], group)
            rows = prior.readout.measure(model, arm, experiment.DEVICE, inputs, reference)
            raw.extend({"split": split, **row} for row in rows)
            measured[arm] = {d: prior.readout.describe([r for r in rows if r["domain"] == d]) for d in training}
        del reference
        gc.collect()
        for domain in training:
            s = {arm: result[domain]["delta_nll_vs_qualified"] for arm, result in measured.items()}
            summaries.append({"split": split, "domain": domain, "targets": measured["fold_full"][domain]["next_token_targets"],
                              **s, "slice_group_interaction": s["slice_full"] - s["slice_core"] - s["slice_outer"],
                              "fold_group_interaction": s["fold_full"] - s["fold_core"] - s["fold_outer"],
                              "core_writeback_delta": s["fold_core"] - s["slice_core"],
                              "outer_writeback_delta": s["fold_outer"] - s["slice_outer"],
                              "full_writeback_delta": s["fold_full"] - s["slice_full"]})
    prior.csv_save(OUT / "per_position.csv", raw)
    prior.csv_save(OUT / "summary.csv", summaries)
    save(OUT / "receipt.json", {"roles": list(MODE), "registered_train_only": True,
                              "summary_sha256": sha256(OUT / "summary.csv"),
                              "protocol_sha256": sha256(OUT / "protocol.json")})


if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    run()
