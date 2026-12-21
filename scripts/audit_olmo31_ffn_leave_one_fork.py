"""Test off-support transfer of two-teacher SwiGLU edits by leaving whole forks out."""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F

from scripts import audit_olmo31_last_ffn_branch_states as native
from scripts import eval_olmo31_fusion_branch_transport as trial
from scripts import fit_olmo31_native_branch_map as previous
from scripts.ifeval_run import sha, verify, write_json

REPORT = native.REPORT / "leave_one_fork"
LOCK, RESULT = REPORT / "protocol.json", REPORT / "result.json"
read = trial.previous.read


def freeze():
    if LOCK.exists():
        plan = read(LOCK)
        for filename, checksum in plan["files"].items():
            verify(Path(filename), checksum)
        return plan
    native.freeze()
    files = (Path(__file__), Path(native.__file__), native.LOCK, trial.LOCK, Path(previous.__file__))
    result = {
        "files": {str(path): sha(path) for path in files}, "ridge": 0.02, "goal_gap": 0.125,
        "relative_down_cap": 0.01, "splits": list(native.SPLITS),
        "design": "Reuse the exact original last-layer SwiGLU keys, down outputs, and pre-output RMS inputs. "
                  "Exclude each entire causal fork at fitting time. Project out the earlier positions and unrelated "
                  "successful-code trajectories. Match the other desired responses in a small Gram solve. Compare "
                  "a fixed cyclic reassignment of those responses. Predict the omitted original-prefix logits by "
                  "reevaluating both RMS transforms and the existing physical BF16 output head. "
                  "No weights are exported, no unseen results or math labels are used to choose settings.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, result)
    return result


def support(rules, device):
    fixed = native.freeze()
    selected, guards, sources = [], [], {}
    for split in rules["splits"]:
        path = native.REPORT / f"{split}.json"
        part = read(path)
        verify(native.LOCK, part["protocol_sha256"])
        archive = Path(part["activation_file"])
        verify(archive, part["activation_sha256"])
        sources[split] = {"receipt": sha(path), "states": part["activation_sha256"],
                          "replayed": part["native_rows_exact"], "positions": part["positions"]}
        with safe_open(archive, framework="pt", device="cpu") as content:
            for row in fixed["schedule"][split]:
                tag = f"{row['id']}.{row['position']}"
                if "target" not in row:
                    guards.append(content.get_tensor(f"{tag}.key"))
                else:
                    fields = {name: content.get_tensor(f"{tag}.{name}")
                              for name in ("key", "down", "before_final", "head", "logits")}
                    selected.append(row | fields)
    if len({row["id"] for row in selected}) != len(selected):
        raise ValueError("An omitted prompt has another training fork")
    inputs = {name: torch.stack([row[name] for row in selected]).to(device)
              for name in ("key", "down", "before_final", "head", "logits")}
    return selected, inputs, torch.stack(guards).to(device), sources


def rms(vector, gain, eps):
    return vector * torch.rsqrt(vector.square().mean(dim=-1, keepdim=True) + eps) * gain


def pullback(cotangent, vector, gain, eps):
    scaled = cotangent * gain
    inv = torch.rsqrt(vector.square().mean(dim=-1, keepdim=True) + eps)
    return inv * scaled - vector * (scaled * vector).mean(dim=-1, keepdim=True) * inv.pow(3)


def protect(keys, guards):
    u = F.normalize(guards.double(), dim=1)
    gram = u @ u.T
    spectrum, basis = torch.linalg.eigh(gram)
    keep = spectrum > spectrum[-1] * 1e-8
    row_basis = (basis[:, keep].T @ u) / spectrum[keep].sqrt()[:, None]
    k = keys.double()
    return (k - (k @ row_basis.T) @ row_basis).float(), int(keep.sum())


def left_out(keys, responses, i, ridge, shuffled=False):
    training = torch.arange(len(keys), device=keys.device) != i
    x, y = keys[training], responses[training]
    if shuffled:
        y = y.roll(1, dims=0)
    kernel = x @ x.T
    reg = ridge * kernel.diag().mean()
    b = torch.linalg.solve(kernel + reg * torch.eye(len(x), device=x.device), y)
    return (keys[i] @ x.T) @ b


@torch.inference_mode()
def run(device):
    rules, plan = freeze(), trial.checked()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    rows, old, guards, sources = support(rules, device)
    spec = trial.spec(plan, "fusion")
    weights = Path(spec["path"]) / "model.safetensors"
    verify(weights, spec["shards"][weights.name])
    with safe_open(weights, framework="pt", device="cpu") as handle:
        output = handle.get_tensor("lm_head.weight").to(device)
        last = read(Path(spec["path"]) / "config.json")
        config_eps = last["rms_norm_eps"]
        ff_gain = handle.get_tensor(f"model.layers.{last['num_hidden_layers'] - 1}.post_feedforward_layernorm.weight").to(device)
        final_gain = handle.get_tensor("model.norm.weight").to(device)
    if not torch.equal(previous.restore_logits(old["head"], output, plan["batch"]), old["logits"]):
        raise ValueError("Archived raw head states do not reproduce exactly")
    ix = torch.arange(len(rows), device=device)
    target = ix.new_tensor([row["target"] for row in rows])
    before = ix.new_tensor([row["old"] for row in rows])
    gaps = old["logits"].float()[ix, before] - old["logits"].float()[ix, target]
    pair = output[target].float() - output[before].float()
    further = pullback(pair, old["before_final"].float(), final_gain.float(), config_eps)
    gradient = pullback(further, old["down"].float(), ff_gain.float(), config_eps)
    corrections = gradient * ((gaps + rules["goal_gap"]) / gradient.square().sum(-1).clamp_min(1e-20))[:, None]
    cap = rules["relative_down_cap"] * old["down"].float().norm(dim=1)
    corrections *= (cap / corrections.norm(dim=1).clamp_min(1e-20)).clamp_max(1)[:, None]
    design, guard_rank = protect(old["key"].float(), guards.float())
    effect = {}
    for variant in ("transfer", "shuffled"):
        shifted = torch.stack([left_out(design, corrections, i, rules["ridge"], shuffled=variant == "shuffled")
                               for i in range(len(rows))])
        old_down, old_final = (old[name].float() for name in ("down", "before_final"))
        true_move = rms(old_down + shifted, ff_gain.float(), config_eps) - rms(old_down, ff_gain.float(), config_eps)
        change = (rms(old_final + true_move, final_gain.float(), config_eps)
                  - rms(old_final, final_gain.float(), config_eps))
        post = previous.restore_logits((old["head"].float() + change).bfloat16(), output, plan["batch"]).float()
        new_gap = post[ix, before] - post[ix, target]
        effect[variant] = {
            "target_top1": int((post.argmax(dim=1) == target).sum()), "pair_crossings": int((new_gap < 0).sum()),
            "target_pair_gain": (gaps - new_gap).tolist(), "new_gap": new_gap.tolist(),
            "mean_pair_gain": float((gaps - new_gap).mean()), "median_relative_down": float(
                (shifted.norm(dim=1) / old_down.norm(dim=1)).median()
            ),
        }
    disclosure = {
        "protocol_sha256": sha(LOCK), "sources": sources, "cases": len(rows),
        "original_bf16_head_elements_recomputed": old["logits"].numel(),
        "code_guards": len(guards), "guard_rank": guard_rank,
        "projected_key_energy_fraction": (
            design.square().sum(dim=1) / old["key"].float().square().sum(dim=1)
        ).tolist(),
        "rows": [{"id": row["id"], "target": row["target"], "family": row["family"],
                  "original_gap": float(gaps[i])} for i, row in enumerate(rows)],
        "effect": effect,
    }
    write_json(RESULT, disclosure)
    print(disclosure, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("freeze")
    actions.add_parser("run").add_argument("device")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run(args.device)
