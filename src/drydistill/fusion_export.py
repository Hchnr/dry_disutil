"""Build Hugging Face checkpoints for M1-F, M2-F and conditional M3.

Each invocation runs entirely without examples. Layers are mapped and saved
incrementally. The presence of fusion.json marks a complete export.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from dataclasses import asdict

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .fusion import FFN, align_by_weight, allocate, double_width, materialize, plan_summary, score_pairs
from .fusion_baselines import CHUNK, merge_tensor, trim_plan
from .single import compress

CONTROLS = {"task", "ties", "tsv", "actmat"}
ASSIGN = {"pair", "allocate", "random", "small_joint", "small_after"}
METHODS = (
    CONTROLS | ASSIGN | {"mean", "math_ffn", "code_ffn", "double", "small_math", "small_code", "aligned"}
)
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


class Weights:
    """Read sharded or single-file safetensors checkpoints on demand."""

    def __init__(self, path):
        self.path = Path(path)
        self.cfg = json.loads((self.path / "config.json").read_text())
        index = self.path / "model.safetensors.index.json"
        if index.is_file():
            self.mapping = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.path / "model.safetensors", framework="pt") as f:
                self.mapping = {k: "model.safetensors" for k in f.keys()}
        self.keys = sorted(self.mapping)
        self.source = {
            "path": str(self.path),
            "config_sha256": sha256(self.path / "config.json"),
            "tokenizer_sha256": sha256(self.path / "tokenizer.json"),
        }
        info = self.path / "source.json"
        if info.exists():
            manifest = json.loads(info.read_text())
            self.source.update(repo=manifest["repo"], revision=manifest["revision"])
            self.source["weights"] = {
                e["path"]: e["lfs"]["oid"]
                for e in manifest["entries"]
                if e["path"].endswith(".safetensors") and e.get("lfs")
            }

    def provenance(self):
        if "weights" not in self.source:
            self.source["weights"] = {
                fname: sha256(self.path / fname) for fname in sorted(set(self.mapping.values()))
            }
        return self.source

    def tensor(self, key: str, device):
        with safe_open(self.path / self.mapping[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(device)

    def ffn(self, layer, device) -> FFN:
        return FFN(*(self.tensor(k, device) for k in ffn_keys(layer)))


def ffn_keys(layer):
    return [f"model.layers.{layer}.mlp.{name}.weight" for name in PROJECTIONS]


def base_reserved_tokens(expert, base):
    """The RL-Zero experts give names to reserved rows in the base vocabulary."""
    if expert.source["tokenizer_sha256"] == base.source["tokenizer_sha256"]:
        return {}
    if sha256(expert.path / "merges.txt") != sha256(base.path / "merges.txt"):
        raise ValueError("base and expert BPE merges differ")

    def inverse(model):
        vocab = json.loads((model.path / "vocab.json").read_text())
        table = {i: token for token, i in vocab.items()}
        if len(table) != len(vocab) or len(table) != model.cfg["vocab_size"]:
            raise ValueError("invalid vocabulary size or duplicate IDs")
        return table

    a, b = inverse(expert), inverse(base)
    if set(a) != set(b):
        raise ValueError("base and expert vocabulary ID sets differ")
    changes = {}
    for idx in a:
        if a[idx] != b[idx]:
            if re.fullmatch(r"<\|extra_id_[0-9]+\|>", b[idx]) is None:
                raise ValueError(f"non-reserved base token differs at ID {idx}")
            changes[str(idx)] = {"base": b[idx], "expert": a[idx]}
    return changes


def check_sources(a, b, base):
    for other in (b, base):
        if other is None:
            continue
        if a.keys != other.keys:
            raise ValueError(f"weight keys differ at {other.path}")
        for key in (
            "model_type",
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "tie_word_embeddings",
            "hidden_act",
            "layer_types",
            "attention_bias",
            "max_position_embeddings",
            "rope_theta",
            "rope_scaling",
            "rope_parameters",
            "rms_norm_eps",
            "sliding_window",
        ):
            if a.cfg.get(key) != other.cfg.get(key):
                raise ValueError(f"{other.path} incompatible field: {key}")
    if a.cfg["model_type"] != "olmo3" or a.cfg["hidden_act"] != "silu":
        raise ValueError("this exporter expects Olmo3 SiLU experts")
    if a.source["tokenizer_sha256"] != b.source["tokenizer_sha256"]:
        raise ValueError("expert tokenizer.json files differ")
    if base is not None:
        base.source["renamed_reserved_tokens"] = base_reserved_tokens(a, base)
    for i in range(a.cfg["num_hidden_layers"]):
        if not set(ffn_keys(i)).issubset(a.mapping):
            raise ValueError(f"missing FFN at layer {i}")


def groups(source):
    # Canonical traversal is used for TIES' exact top-k tie breaks.
    layers = source.cfg["num_hidden_layers"]
    rest = list(range(layers))
    other = {i: [] for i in rest}
    for key in source.keys:
        match = re.match(r"model\.layers\.(\d+)\.", key)
        if not match:
            yield (None, False, [key])
        else:
            layer = int(match[1])
            if key not in ffn_keys(layer):
                other[layer].append(key)
    for layer in rest:
        yield (layer, False, other[layer])
        yield (layer, True, ffn_keys(layer))


def _trim(base, expert, device, keep):
    def delta_chunks():
        for _, _, keys in groups(base):
            for name in keys:
                v = expert.tensor(name, device).view(-1)
                u = base.tensor(name, device).view(-1)
                for i in range(0, len(u), CHUNK):
                    yield v[i : i + CHUNK].float() - u[i : i + CHUNK].float()

    return trim_plan(delta_chunks, keep)


def export_ffn(kind, a, b, layer, cfg, scores, maps: Path):
    """Map one pair of FFNs, save exact selected slots/indices for replay."""
    if kind == "math_ffn":
        return a, {}
    if kind == "code_ffn":
        return b, {}
    if kind == "double":
        return double_width(a, b), {}
    if kind == "aligned":
        b, permutation = align_by_weight(a, b)
        scores = score_pairs(a, b, cfg["quadrature_order"], cfg["eps"])
    seed = cfg["seed"] + layer
    target = cfg["joint_width"]
    path = maps / f"layer_{layer:02d}.npz"
    if kind in ("small_math", "small_code"):
        student = a if kind == "small_math" else b
        report = {}
        trace = {}
    else:
        if kind == "pair":
            slots = torch.ones_like(scores.one, dtype=torch.int8)
        else:
            width = target if kind == "small_joint" else None
            slots = allocate(scores, width, random_seed=seed if kind == "random" else None)
        student = materialize(a, b, scores, slots)
        report = plan_summary(scores, slots)
        trace = {key: x.cpu().numpy() for key, x in vars(scores).items()}
        trace["slots"] = slots.cpu().numpy()
        if kind == "aligned":
            trace["permutation"] = permutation.cpu().numpy()
            report["matched_original_index"] = int(
                np.sum(trace["permutation"] == np.arange(len(permutation)))
            )
    if kind in ("small_after", "small_math", "small_code"):
        # small_after intentionally rounds to the same dtype as an M2 export.
        gate, up, down, mapping = compress(*student, target, gain=None, seed=seed)
        student = FFN(gate, up, down)
        trace.update({k: np.asarray(v) for k, v in mapping.items()})
        report["compressed_width"] = len(gate)
    np.savez_compressed(path, **trace)
    report["mapping"] = str(path)
    return student, report


def _start_paths(cfg, kind):
    logical = Path(cfg["output"]) / kind
    if cfg.get("scratch") and kind != "allocate":
        target = Path(cfg["scratch"]).resolve() / kind
        logical.parent.mkdir(parents=True, exist_ok=True)
        target.mkdir(parents=True, exist_ok=True)
        if not logical.is_symlink() and not logical.exists():
            logical.symlink_to(target, target_is_directory=True)
        if logical.resolve() != target:
            raise ValueError(f"{logical} points to an unexpected output location")
    logical.mkdir(parents=True, exist_ok=True)
    maps = Path(cfg["results"]) / kind
    maps.mkdir(parents=True, exist_ok=True)
    return logical, maps


def _serialize(out, name, weights, record, shared=None):
    """Optional local hard links save disk across controls, not deployed parameters."""
    path = out / name
    tmp = path.with_suffix(".pending")
    tmp.unlink(missing_ok=True)
    if shared and out.stat().st_dev == shared[0].stat().st_dev:
        os.link(shared[0], tmp)
        checksum = shared[1]
    else:
        cpu = {k: v.cpu().contiguous() for k, v in weights.items()}
        if any(not torch.isfinite(t).all() for t in cpu.values()):
            raise ValueError(f"non-finite weight in {path}")
        save_file(cpu, str(tmp), metadata={"format": "pt"})
        checksum = sha256(tmp)
    tmp.replace(path)
    record["shards"][name] = checksum
    for k, v in weights.items():
        record["index"]["weight_map"][k] = name
        meta = record["index"]["metadata"]
        meta["total_size"] += v.numel() * v.element_size()
        meta["total_parameters"] += v.numel()
    return path, checksum


def finalize(kind, source, folder, cfg, record):
    index = record.pop("index")
    if set(index["weight_map"]) != set(source.mapping):
        raise RuntimeError("incomplete export")
    model_cfg = source.cfg.copy()
    width = model_cfg["intermediate_size"]
    if kind == "double":
        model_cfg["intermediate_size"] = 2 * width
    elif kind.startswith("small_"):
        model_cfg["intermediate_size"] = cfg["joint_width"]
    record["intermediate_size"] = model_cfg["intermediate_size"]
    record.update(index["metadata"])
    for name in [
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "generation_config.json",
    ]:
        if (source.path / name).is_file():
            shutil.copyfile(source.path / name, folder / name)
    write_json(folder / "config.json", model_cfg)
    write_json(folder / "model.safetensors.index.json", index)
    record["extra_files"] = {
        p.name: sha256(p)
        for p in sorted(folder.iterdir())
        if p.suffix in {".json", ".txt", ".jinja"} and p.name != "fusion.json"
    }
    write_json(Path(cfg["results"]) / (kind + ".json"), record)
    write_json(folder / "fusion.json", record)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _weight_delta_norms(base, a, b, device):
    """Per-layer norms of task vectors for all parameters, including non-FFN."""
    result = {}
    for layer, ffn, keys in groups(base):
        key = ("global-" + keys[0]) if layer is None else f'{layer}.{"ffn" if ffn else "other"}'
        sums = torch.zeros(3, dtype=torch.float64, device=device)
        for name in keys:
            x, y, w = [m.tensor(name, device).view(-1) for m in (a, b, base)]
            for j in range(0, len(x), CHUNK):
                dx = x[j : j + CHUNK].float() - w[j : j + CHUNK].float()
                dy = y[j : j + CHUNK].float() - w[j : j + CHUNK].float()
                sums += torch.stack(
                    [
                        (dx * dx).sum(dtype=torch.float64),
                        (dy * dy).sum(dtype=torch.float64),
                        (dx * dy).sum(dtype=torch.float64),
                    ]
                )
        result[key] = {
            "math_norm": sums[0].sqrt().item(),
            "code_norm": sums[1].sqrt().item(),
            "cosine": (sums[2] / (sums[0] * sums[1]).sqrt().clamp_min(1e-30)).item(),
        }
    return result


@torch.no_grad()
def build(cfg: dict, methods: list[str], device: torch.device):
    if not methods or set(methods) - METHODS:
        raise ValueError(f"unknown or empty methods: {methods}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    a, b = Weights(cfg["math"]), Weights(cfg["code"])
    base = Weights(cfg["base"]) if CONTROLS.intersection(methods) else None
    check_sources(a, b, base)
    methods = list(dict.fromkeys(methods))
    paths = {name: _start_paths(cfg, name) for name in methods}
    sources = {"math": a.provenance(), "code": b.provenance()}
    if base is not None:
        sources["base"] = base.provenance()
    ablations = set(methods).intersection(ASSIGN)
    records = {}
    for name in methods:
        folder, _ = paths[name]
        signature = {k: cfg[k] for k in ("seed", "quadrature_order", "eps", "ties_keep", "joint_width")}
        used_sources = {k: v for k, v in sources.items() if k != "base" or name in CONTROLS}
        if (folder / "fusion.json").exists():
            prior = json.loads((folder / "fusion.json").read_text())
            if prior["settings"] != signature or prior["sources"] != used_sources:
                raise ValueError(f"refusing to overwrite a different experiment at {folder}")
            if not all((folder / filename).is_file() for filename in prior["shards"]):
                raise FileNotFoundError(f"completed checkpoint {folder} is missing a shard")
            print("already exported", name, flush=True)
            continue
        records[name] = {
            "method": name,
            "sources": used_sources,
            "settings": signature,
            "sample_tokens": 0,
            "sample_forward_passes": 0,
            "gradient_steps": 0,
            "argv": sys.argv,
            "torch_version": torch.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
            "shards": {},
            "layers": [],
            "mapping_and_write_seconds": 0.0,
        }
    if not records:
        return
    if base and not (Path(cfg["results"]) / "delta_norms.json").exists():
        write_json(Path(cfg["results"]) / "delta_norms.json", _weight_delta_norms(base, a, b, device))
    trim = None
    if "ties" in records:
        tic = time.perf_counter()
        trim = tuple(_trim(base, teacher, device, cfg["ties_keep"]) for teacher in (a, b))
        records["ties"]["global_cutoffs"] = [asdict(v) for v in trim]
        records["ties"]["threshold_seconds"] = time.perf_counter() - tic
        print("TIES exact global thresholds", trim, flush=True)
    grouping = list(groups(a))
    common_kernel = 0.0
    for gi, (layer, ffn, keys) in enumerate(grouping):
        file_name = f"model-{gi+1:05d}-of-{len(grouping):05d}.safetensors"
        x = {k: a.tensor(k, device) for k in keys}
        y = {k: b.tensor(k, device) for k in keys}
        w0 = {k: base.tensor(k, device) for k in keys} if base else {}
        scores = shared = None
        if ffn:
            A, B = FFN(*x.values()), FFN(*y.values())
            if ablations.intersection(records):
                _sync(device)
                tic = time.perf_counter()
                scores = score_pairs(A, B, cfg["quadrature_order"], cfg["eps"])
                _sync(device)
                common_kernel += time.perf_counter() - tic
        for name, rec in records.items():
            folder, maps = paths[name]
            shareable = not ffn and name not in CONTROLS and name not in ("small_math", "small_code")
            tic = time.perf_counter()
            if name in CONTROLS:
                out = {k: merge_tensor(name, k, x[k], y[k], w0[k], trim) for k in keys}
            elif ffn and name != "mean":
                result, report = export_ffn(name, A, B, layer, cfg, scores, maps)
                rec["layers"].append(dict(layer=layer, **report))
                out = dict(zip(keys, result))
                del result
            elif name in ("small_math", "small_code"):
                out = x if name == "small_math" else y
            else:
                out = {k: merge_tensor("mean", k, x[k], y[k]) for k in keys}
            written = _serialize(
                folder, file_name, out, rec, shared if shareable and name != "allocate" else None
            )
            if shareable and (shared is None or name != "allocate"):
                shared = written
            rec["mapping_and_write_seconds"] += time.perf_counter() - tic
            del out
        if ffn:
            print(
                "completed FFN",
                layer,
                "of",
                a.cfg["num_hidden_layers"],
                "elapsed",
                round(time.perf_counter() - started, 2),
                "seconds",
                flush=True,
            )
            del A, B
        del x, y, w0, scores
    elapsed = time.perf_counter() - started
    for name, rec in records.items():
        if name == "ties":
            n = rec["index"]["metadata"]["total_parameters"]
            if any(t.ties or t.selected != max(1, int(n * cfg["ties_keep"])) for t in trim):
                raise RuntimeError("TIES mask cardinality mismatch")
            rec["selected"] = [t.selected for t in trim]
        rec["batch_methods"] = list(records)
        rec["batch_seconds"] = elapsed
        rec["batch_peak_gpu_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        rec["shared_pair_scoring_seconds"] = common_kernel if name in ASSIGN else 0.0
        finalize(name, a, paths[name][0], cfg, rec)
        print("READY", name, rec["total_parameters"], "parameters", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/fusion.json"))
    parser.add_argument("--methods", nargs="+", help="Methods or stages m1, m2, m3", default=["m1"])
    parser.add_argument("--device", default="cuda:2" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--local", action="store_true", help="Put every checkpoint under output")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.local:
        cfg["scratch"] = None
    torch.set_num_threads(args.threads)
    methods = []
    for m in args.methods:
        methods.extend(cfg[m] if m in ("m1", "m2", "m3") else [m])
    build(cfg, methods, torch.device(args.device))


if __name__ == "__main__":
    main()
