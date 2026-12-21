"""Compare fresh-process setup costs of two exact compact Q/K graph layouts."""

import argparse
from pathlib import Path

import torch
from bench_compact_qk_pair import PairedProjectionGraphs, setup
from bench_fixed_olmo_mask_graph import MASK
from bench_olmo_bpe_native import gpu_snapshot
from compression_nll import load_checkpoint
from olmo_bpe_weight_trim import source_plan

from drydistill.compact_projection_graph import CompactProjectionGraphs
from drydistill.single_export import file_hash
from drydistill.single_probe import dump


@torch.inference_mode()
def run(name, device, out):
    if out.exists():
        raise FileExistsError(out)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    lock = MASK / "plan.json"
    student = source_plan(lock)["models"]["ascii"]
    folder = Path(student["path"])
    if not student["files"]["model.safetensors"].startswith("c4282737f122"):
        raise ValueError("The fixed student changed")
    model = load_checkpoint(folder, device)
    if sum(p.numel() for p in model.parameters()) != student["parameters"]:
        raise ValueError("The same-size checkpoint is required")
    for layer in model.model.layers:
        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj):
            proj(proj.weight.new_zeros((1, 1, proj.weight.shape[1])))
    torch.cuda.synchronize(device)
    config = gpu_snapshot(torch.device(device))
    torch.cuda.reset_peak_memory_stats(device)
    a, r = torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)
    graphs, results = setup({"single": CompactProjectionGraphs, "paired": PairedProjectionGraphs}[name], model)
    count = len(graphs.pairs if name == "paired" else graphs.replays)
    record = results | {"family": name, "graphs": count, "verified_student_sha256": student["files"]["model.safetensors"],
                        "plan_sha256": file_hash(lock), "script_sha256": file_hash(Path(__file__)),
                        "pair_sha256": file_hash(Path("scripts/bench_compact_qk_pair.py")),
                        "single_sha256": file_hash(Path("src/drydistill/compact_projection_graph.py")),
                        "device_before": config,
                        "extra_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) - a,
                        "additional_reserved_bytes": torch.cuda.memory_reserved(device) - r}
    out.parent.mkdir(parents=True, exist_ok=True)
    dump(out, record)
    print(name, results, count, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=("single", "paired"))
    cli.add_argument("--device", default="cuda:7")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    run(args.family, args.device, args.output)
