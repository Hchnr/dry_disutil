"""Weight-only transfer of the fixed math anchor into the Think coordinates."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from tokenizers import Tokenizer

from scripts import audit_olmo3_think_full_geometry as geometry
from scripts import eval_olmo3_think_closed_code_prompt as closed
from scripts import eval_olmo3_think_complementarity as panel
from scripts import eval_olmo3_think_panel_students as reference

io, trial, native = reference.io, reference.trial, reference.native
REPORT = panel.REPORT / "weight_only_row_transport"
WORK = panel.WORK / "weight_only_row_transport"
LOCK = REPORT / "protocol.json"
INTERPOLATE = {"interpolate_25": 0.25, "interpolate_50": 0.50, "interpolate_75": 0.75}
ROLES = (*INTERPOLATE, "add_anchor_delta", "rotate_anchor_rows")
CHUNK = 512
MIN_NORM = 1e-6
SCALE_BOUNDS = (0.5, 2.0)


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    fixed = reference.freeze()
    official = trial.read(geometry.REPORT / "verified_shards.json")["files"]
    locations = {"anchor": fixed["roles"]["anchor"]}
    for role in ("base", "think"):
        paths = {name: q["sha256"] for name, q in official.items() if q["role"] == role}
        locations[role] = {"path": str(geometry.CHECKPOINTS[role]), "shards": {Path(k).name: v for k, v in paths.items()}}
    roots = [Path(r["path"]) for r in locations.values()]
    pins = [Path(__file__), reference.LOCK, panel.LOCK, closed.LOCK, geometry.REPORT / "verified_shards.json"]
    pins.extend(p for root in roots for p in (root / "config.json", root / "tokenizer.json", root / "model.safetensors.index.json") if p.exists())
    axes = geometry.CONFIG_AXES
    config = trial.read(roots[0] / "config.json")
    for root in roots[1:]:
        other = trial.read(root / "config.json")
        if any(other.get(k) != config.get(k) for k in axes):
            raise ValueError(f"Mismatch in native model coordinate system: {root}")
    primary = panel.freeze()
    secondary = closed.freeze(primary)
    jobs = {"math": primary["rows"]["math"], "code": secondary["rows"]}
    for root in roots:
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        for row in (q for domain in jobs.values() for q in domain):
            if tokenizer.encode(row["prompt"], add_special_tokens=False).ids != row["input_ids"]:
                raise ValueError(f"Incompatible prompt coordinates in {root}/{row['id']}")
    proposal = {"pins": {str(f): io.sha(f) for f in pins}, "sources": locations,
                "alphas": INTERPOLATE, "scale_bounds": SCALE_BOUNDS, "parameter_count": primary["params"],
                "definitions": {"interpolate": "(1-alpha) anchor + alpha Think, for every coordinate",
                  "add_anchor_delta": "Think + (anchor - original_base) for every coordinate",
                  "rotate_anchor_rows": "For every affine weight row, take the shortest rotation taking the "
                  "base row unit vector to the Think row unit vector, apply it to the anchor-minus-base "
                  "weight delta, scale by the clipped Think/base row norm ratio, then add to Think. "
                  "Every one-dimensional norm weight uses the clamped absolute ratio with its original "
                  "sign convention. Degenerate zero rows use additive transfer; near-parallel uses identity. "
                  "All arrays round once to physical BF16."},
                "scope": "No activation, teacher generation or answers enter the weight construction. "
                "Score the already exposed 16 math/16 closed-code tasks under the exact complete-teacher interface. "
                "Require strict math >=14/16 and strict closed code >=11/16 to claim full panel endpoint retention. "
                "The newly reserved independent panel is not read or used here."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, proposal)
    return proposal


class Checkpoint:
    def __init__(self, stack, spec):
        root = Path(spec["path"])
        self.files = {}
        for shard, digest in spec["shards"].items():
            io.verify(root / shard, digest)
            self.files[shard] = stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
        self.index = {key: shard for shard, handle in self.files.items() for key in handle.keys()}
        declared = root / "model.safetensors.index.json"
        if declared.exists() and self.index != trial.read(declared)["weight_map"]:
            raise ValueError(f"Physical and declared indexes differ at {root}")

    def tensor(self, key):
        item = self.files[self.index[key]].get_tensor(key)
        if item.dtype != torch.bfloat16:
            raise ValueError(f"The stored tensor is not BF16: {key}")
        return item


def row_transport(base, think, anchor):
    delta = anchor - base
    if base.ndim == 1:
        scale = (think.abs() / base.abs().clamp_min(MIN_NORM)).clamp(*SCALE_BOUNDS)
        scale = torch.where(base.abs() > MIN_NORM, scale * torch.sign(think) * torch.sign(base), 1.0)
        return think + delta * scale, 0
    nb = base.norm(dim=1, keepdim=True)
    nt = think.norm(dim=1, keepdim=True)
    u = base / nb.clamp_min(MIN_NORM)
    t = think / nt.clamp_min(MIN_NORM)
    cosine = (u * t).sum(dim=1, keepdim=True).clamp(-1, 1)
    normal = t - cosine * u
    sine = normal.norm(dim=1, keepdim=True)
    v = normal / sine.clamp_min(MIN_NORM)
    a, b = ((delta * direction).sum(dim=1, keepdim=True) for direction in (u, v))
    correction = u * ((cosine - 1) * a - sine * b) + v * (sine * a + (cosine - 1) * b)
    degenerate = (sine <= MIN_NORM) | (nb <= MIN_NORM) | (nt <= MIN_NORM)
    adjusted = delta + torch.where(degenerate, 0, correction)
    scale = (nt / nb.clamp_min(MIN_NORM)).clamp(*SCALE_BOUNDS)
    scale = torch.where((nb <= MIN_NORM) | (nt <= MIN_NORM), 1.0, scale)
    return think + scale * adjusted, int(degenerate.sum())


@torch.inference_mode()
def construct(plan, device, roles):
    outputs = {role: WORK / role for role in roles}
    config_source = Path(plan["sources"]["anchor"]["path"])
    for target in outputs.values():
        target.mkdir(parents=True, exist_ok=True)
        for path in config_source.iterdir():
            if path.is_file() and path.suffix not in (".safetensors", ".bin") and not path.name.endswith(".index.json"):
                shutil.copy2(path, target / path.name)
    shards_by_role = {role: {} for role in roles}
    distance, anchor_norm, count, degenerate = {r: 0.0 for r in roles}, 0.0, 0, 0
    with ExitStack() as stack:
        weights = {r: Checkpoint(stack, p) for r, p in plan["sources"].items()}
        index = weights["think"].index
        if any(set(model.index) != set(index) for model in weights.values()):
            raise ValueError("The native checkpoint key sets differ")
        for shard in sorted(weights["think"].files):
            output_tensors = {role: {} for role in roles}
            for key in sorted(k for k, name in index.items() if name == shard):
                original, think, anchor = (weights[r].tensor(key) for r in ("base", "think", "anchor"))
                if original.shape != think.shape or original.shape != anchor.shape:
                    raise ValueError(f"Rank mismatch for {key}")
                count += original.numel()
                out = {role: torch.empty_like(anchor) for role in roles}
                sums = torch.zeros((len(roles) + 1,), dtype=torch.float64, device=device)
                for start in range(0, original.shape[0], CHUNK):
                    end = min(start + CHUNK, original.shape[0])
                    b, t, a = [x[start:end].to(device=device, dtype=torch.float32) for x in (original, think, anchor)]
                    sums[-1] += (a - b).square().sum(dtype=torch.float64)
                    for i, role in enumerate(roles):
                        if role in INTERPOLATE:
                            merged = torch.lerp(a, t, INTERPOLATE[role])
                        elif role == "add_anchor_delta":
                            merged = t + (a - b)
                        else:
                            merged, near_zero = row_transport(b, t, a)
                            degenerate += near_zero
                        physical = merged.bfloat16()
                        sums[i] += (physical.float() - t).square().sum(dtype=torch.float64)
                        out[role][start:end].copy_(physical.cpu())
                values = sums.tolist()
                anchor_norm += values[-1]
                for role, value in zip(roles, values[:-1], strict=True):
                    distance[role] += value
                    output_tensors[role][key] = out[role]
            for role, tensors in output_tensors.items():
                path = outputs[role] / shard
                temporary = path.with_suffix(".creating")
                save_file(tensors, str(temporary), metadata={"format": "pt"})
                temporary.replace(path)
                shards_by_role[role][shard] = io.sha(path)
                print("physical BF16 shard", role, shard, path.stat().st_size, flush=True)
        if count != plan["parameter_count"]:
            raise ValueError("The number of physical coordinates changed")
        for role, dest in outputs.items():
            byte_count = sum((dest / shard).stat().st_size for shard in shards_by_role[role])
            io.write_json(dest / "model.safetensors.index.json", {"metadata": {"total_size": 2 * count}, "weight_map": index})
            note = {"protocol_sha256": io.sha(LOCK), "parameters": count, "tensors": len(index), "safetensors_bytes": byte_count,
                    "model": {"path": str(dest), "shards": shards_by_role[role]},
                    "base_to_anchor_l2": anchor_norm ** 0.5, "think_to_merged_l2": distance[role] ** 0.5,
                    "degenerate_rows_for_rotation": degenerate if role == "rotate_anchor_rows" else None}
            io.write_json(REPORT / f"{role}.json", note)
            print("complete reusable BF16 entity", role, note, flush=True)


@torch.inference_mode()
def evaluate(plan, role, device):
    p = panel.freeze()
    prompt = closed.freeze(p)
    model_info = trial.read(REPORT / f"{role}.json")
    io.verify(LOCK, model_info["protocol_sha256"])
    model, _ = native.load_model(model_info["model"], device)
    tok = Tokenizer.from_file(str(Path(model_info["model"]["path"]) / "tokenizer.json"))
    setups = {"code": p | {"rows": {"code": prompt["rows"]}, "caps": {"code": prompt["cap"]}}, "math": p}
    counts = {}
    for domain, setup in setups.items():
        data = panel.generate(model, tok, setup, role, domain, "shared")
        raw = WORK / f"{role}_{domain}.json"
        io.write_json(raw, {"protocol_sha256": io.sha(LOCK), "rows": data})
        counts[domain] = {"strict": sum(r["strict"] for r in data), "correct": sum(r["correct"] for r in data),
                          "eos": sum(r["finish"] == "eos" for r in data), "n": len(data), "raw_sha256": io.sha(raw)}
        print(role, domain, counts[domain], flush=True)
    io.write_json(REPORT / f"{role}_scores.json", {"protocol_sha256": io.sha(LOCK), "scores": counts})
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "construct", "evaluate"))
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=ROLES)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    print("frozen weight-only map", io.sha(LOCK), flush=True)
    if args.operation != "freeze":
        with (panel.WORK.parent / f"cuda{args.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.operation == "construct":
                construct(plan, device, args.roles)
            else:
                for r in args.roles:
                    evaluate(plan, r, device)
