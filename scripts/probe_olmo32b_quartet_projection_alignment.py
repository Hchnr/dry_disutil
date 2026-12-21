"""Test padding Q/K output rows with real 32B input activations, before any rollout change."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import median

import export_olmo32b_quartet_standalone as release
import torch
from score_sharded_olmo_qk import TensorShards, source_index
from torch.nn import functional as F

from drydistill.eval_data import sha256
from drydistill.eval_run import save

ROOT = release.LANGUAGE / "resident_streaming"
REPORT = ROOT / "projection_alignment"
LAYERS = (0, 16, 32, 63)
ALIGN = 128
REPEATS = 20


def read(path):
    return json.loads(path.read_text())


def freeze(device):
    main = ROOT / "protocol.json"
    package = release.DEFAULT_PACKAGE
    original = read(main)
    if sha256(package / "standalone.json") != original["standalone_sha256"]:
        raise ValueError("The projection probe must use the same resident-build package")
    plan = {
        "source_benchmark_sha256": sha256(main),
        "code_sha256": sha256(Path(__file__)),
        "layers": [i + 1 for i in LAYERS],
        "alignment": ALIGN,
        "gpu": str(device),
        "pairs": REPEATS,
        "hypothesis": "Changing GEMM output-row alignment alone may make the operation faster, "
                      "but can also change rounded BF16 active values. Compare all original columns "
                      "before Q/K restoration on the same hidden tensor with unchanged learned rows.",
        "input": "Actual layer-1 pre-attention embeddings from both held-out resident "
                 "benchmark prompts. Reuse this exact tensor to probe output shapes from selected "
                 "deeper layers. Single-token stress uses the first request's final position.",
        "measurement": "Standalone native CUDA-event time per F.linear. Reuse preallocated padded "
                       "weight; slice padded output. Alternating native/native control and padded. "
                       "No output restoration, model-wide latency or resource accounting inferred.",
    }
    previous = REPORT / "initial_pre_norm_assumption.json"
    if previous.exists():
        plan["initial_invalid_pre_norm_plan_sha256"] = sha256(previous)
        plan["initial_failure"] = "The installed OLMo3 layer normalizes after attention; no input norm exists."
    REPORT.mkdir(exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and read(lock) != plan:
        raise ValueError("The independently frozen pad probe changed")
    if not lock.exists():
        save(lock, plan)
    return original


def inputs(bench, tensors, device):
    embedding = tensors.weight("model.embed_tokens.weight")
    contexts = {}
    for case in bench["requests"]:
        tokens = torch.tensor(case["ids"], dtype=torch.long)
        contexts[case["name"]] = embedding[tokens].to(device)
    contexts["single_tail"] = contexts[bench["requests"][0]["name"]][:, -1:].contiguous()
    return contexts


def output_summary(a, b, active, device):
    difference = a.view(torch.int16) != b.view(torch.int16)
    change = (a.float() - b.float()).abs()
    return {
        "linear_coordinates": a.numel(),
        "linear_unequal": int(difference.sum()),
        "active_coordinates": a[..., :active].numel(),
        "active_unequal": int(difference[..., :active].sum()),
        "energy_coordinate_unequal": int(difference[..., active:].sum()),
        "max_abs": float(change.max()),
        "mean_abs": float(change.mean()),
        "max_active_abs": float(change[..., :active].max()),
        "gpu": str(device),
    }


def times(x, w, padded, count, device):
    def single(weights):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value = F.linear(x, weights)
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000, value

    for _ in range(4):
        F.linear(x, w)
        F.linear(x, padded)
    torch.cuda.synchronize(device)
    rows = []
    for k in range(count):
        order = (("native_a", w), ("native_b", w), ("pad", padded))
        if k % 2:
            order = order[::-1]
        recorded = {}
        for role, weights in order:
            recorded[role], result = single(weights)
            del result
        rows.append(recorded)
    return {
        "native_AA_pct": median(100 * (r["native_a"] - r["native_b"]) / ((r["native_a"] + r["native_b"]) / 2)
                               for r in rows),
        "padded_relative_pct": median(100 * (r["pad"] / ((r["native_a"] + r["native_b"]) / 2) - 1) for r in rows),
        "native_us": median((r["native_a"] + r["native_b"]) / 2 for r in rows),
        "padded_us": median(r["pad"] for r in rows),
        "pairs": rows,
    }


@torch.inference_mode()
def run(device):
    bench = freeze(device)
    pkg = release.DEFAULT_PACKAGE
    shape = read(pkg / "overlay.json")
    observed = []
    with TensorShards(pkg, source_index(pkg)) as tensors:
        cases = inputs(bench, tensors, device)
        for index in LAYERS:
            for side in ("q", "k"):
                model_cfg = shape["projections"][side][index]
                name = f"model.layers.{index}.self_attn.{side}_proj.weight"
                w = tensors.weight(name).to(device)
                w = w[:-1] if model_cfg.get("diagonal", False) else w
                tail = -w.shape[0] % ALIGN
                if tail == 0:
                    print("Already aligned", name, w.shape[0], flush=True)
                    continue
                padded = F.pad(w, (0, 0, 0, tail))
                for label, x in cases.items():
                    direct = F.linear(x, w)
                    extended = F.linear(x, padded)[..., :w.shape[0]].contiguous()
                    values = output_summary(direct, extended, len(model_cfg["keep"]), device)
                    timing = times(x, w, padded, REPEATS, device)
                    observed.append({"name": name, "rows": w.shape[0], "padded_rows": padded.shape[0],
                                     "context": label, "geometry": values, "timing": timing})
                    print(label, name, w.shape[0], padded.shape[0], values["active_unequal"],
                          round(timing["padded_relative_pct"], 2), flush=True)
                    del direct, extended
                del padded, w
    save(REPORT / "result.json", {"protocol_sha256": sha256(REPORT / "protocol.json"), "observed": observed})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=3)
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.device}")
    with (release.ROOT.parent / f"cuda{args.device}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(device)
