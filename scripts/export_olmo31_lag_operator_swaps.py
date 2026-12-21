"""Export matched exact-budget RoPE swaps using dense attention operator loss."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Olmo3Config
from transformers.models.olmo3.modeling_olmo3 import Olmo3RotaryEmbedding

from drydistill.olmo_rope import olmo_sliding_rotary_config
from drydistill.query_compact import read_weights
from drydistill.width_search import load_variable
from scripts import calibrate_olmo31_qk_plane_exchange as prior
from scripts import eval_olmo31_body_head_factorial as factorial
from scripts import export_olmo31_tail5098_delta_planes as physical
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = prior.REPORT / "lag_operator_swaps", prior.WORK / "lag_operator_swaps"
LOCK, MASK, RECEIPT = (REPORT / f"{name}.json" for name in ("protocol", "swaps", "checkpoints"))
HIGH, CONTROL = "lag_high_band_swap_5098", "lag_lower_band_swap_5098"
ROLES = (HIGH, CONTROL)
DOSE = 512
SIDES = {"q": "compact_query", "k": "compact_key"}
OLD = "tail_qk_action_exchange"
MODEL = "model.safetensors"
READ, WRITE = prior.READ, factorial.write_once
HEAD = "lm_head.weight"
SHORT, LONG = (0, 32), (48, 160)


def freeze():
    base, old_mask, receipt = (
        prior.REPORT / f"{name}.json" for name in ("checkpoints", "exchanges", "selection_protocol")
    )
    receipt_data = READ(base)
    verify(prior.LOCK, receipt_data["protocol_sha256"])
    verify(old_mask, receipt_data["exchanges_sha256"])
    verify(receipt, receipt_data["selection_protocol_sha256"])
    dense = READ(prior.LOCK)["dense"]
    source = receipt_data["models"][OLD]
    settings = {
        "pins": {str(p): sha(p) for p in (
            Path(__file__), Path(physical.__file__), prior.LOCK, base, old_mask, receipt,
            Path("src/drydistill/olmo_rope.py"), Path("src/drydistill/query_compact.py"),
        )},
        "source_compact": source, "dense": dense, "old_mask": str(old_mask),
        "rms_seed": READ(prior.parent.LOCK)["compensation_seed"],
        "roles": list(ROLES), "max_swaps_per_arm": DOSE, "min_positive_heads": 128,
        "parameters": source["parameters"],
        "short_offsets_closed": list(SHORT), "long_offsets_closed": list(LONG),
        "lag_score_weights": [0.25, 0.75],
        "construction_tokens": 0, "forward_calls": 0, "backward_calls": 0,
        "scope": "Rank exact changes in the squared Frobenius norm of the omitted dense Q/K bilinear "
                 "operator averaged over fixed relative offsets. Use real layer rotary tables and BF16 "
                 "row gains. Sum over all omitted cross-terms, even partially retained planes. Omit "
                 "sample-dependent RMS denominators from this weight-only surrogate; normalize both offset "
                 "regimes by the dense layer's raw weight energy product. Both arms add one wholly missing "
                 "plane and delete the exact same live plane per selected layer/head. Keep all originally "
                 "restored planes. Within a head, maximize each arm's score conditional on the eviction. "
                 "Choose the shared eviction and up to 512 positive heads by the smaller of the two scores. "
                 "Resolve ties by layer, head, and plane index. Preserve every physical tensor shape, "
                 "original ranks, shared tokenizer and full output head.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    WRITE(LOCK, settings)
    return settings


def inverse_frequencies(model_dir, device):
    cfg = Olmo3Config.from_pretrained(model_dir, local_files_only=True)
    values = {}
    for name, config in (
        ("sliding_attention", olmo_sliding_rotary_config(cfg)), ("full_attention", cfg),
    ):
        if config is None:
            raise ValueError("Expected distinct OLMo 3 default and YaRN rotary policies")
        table = Olmo3RotaryEmbedding(config, device=device)
        values[name] = (table.inv_freq.to(device=device, dtype=torch.float64), table.attention_scaling)
    return values


def term_axes(planes, device):
    p = torch.arange(planes, device=device)[:, None]
    return (p + p.new_tensor([0, 0, planes, planes])).flatten(), (
        p + p.new_tensor([0, planes, 0, planes])
    ).flatten()


def phase_gram(frequencies, amplitude, limits):
    low, high = limits
    lags = torch.arange(low, high + 1, device=frequencies.device, dtype=frequencies.dtype)
    phase = lags[:, None] * frequencies
    cosine, sine = phase.cos(), phase.sin()
    terms = torch.stack((cosine, sine, -sine, cosine), dim=-1).flatten(1) * amplitude**2
    return terms.T @ terms / len(lags)


def swap_gains(row_gram, gram, missing):
    heads, _, terms = row_gram.shape
    pair_gram = row_gram * gram
    align = (pair_gram @ missing.to(pair_gram.dtype).unsqueeze(-1)).reshape(heads, -1, 4).sum(-1)
    plane_gram = pair_gram.reshape(heads, terms // 4, 4, terms // 4, 4).sum((2, 4))
    energy = plane_gram.diagonal(dim1=-2, dim2=-1)
    return (
        2 * (align[:, :, None] - align[:, None, :])
        - energy[:, :, None] - energy[:, None, :] + 2 * plane_gram
    )


def masks(entries, heads, width, layer, device):
    live = []
    for key in SIDES.values():
        flat = torch.zeros(heads * width, dtype=torch.bool, device=device)
        flat[entries[key][layer]["keep"]] = True
        live.append(flat.reshape(heads, width))
    return live


@torch.inference_mode()
def select(plan, cfg, dense, device):
    heads = cfg["num_attention_heads"]
    width = cfg["hidden_size"] // heads
    planes = width // 2
    if (heads, width, cfg["num_key_value_heads"]) != (32, 128, 32):
        raise ValueError("Expected the locked OLMo same-index and full-width Q/K geometry")
    old = READ(plan["old_mask"])["exchanges"][OLD]
    available = torch.arange(planes, device=device) < planes // 4
    axes_q, axes_k = term_axes(planes, device)
    phases = {
        name: [phase_gram(f, a, limits) for limits in (SHORT, LONG)]
        for name, (f, a) in inverse_frequencies(plan["dense"]["path"], device).items()
    }
    ranked = []
    for layer, kind in enumerate(cfg["layer_types"]):
        rotated = []
        scale = 1.0
        for side, axes in (("q", axes_q), ("k", axes_k)):
            stem = f"model.layers.{layer}.self_attn.{side}"
            w, g = [dense[stem + suffix].to(device, torch.float64)
                    for suffix in ("_proj.weight", "_norm.weight")]
            scale *= float(w.square().sum())
            weighted = (w * g[:, None]).reshape(heads, width, -1)
            small = weighted @ weighted.mT
            rotated.append(small[:, axes[:, None], axes])
        row_gram = rotated[0] * rotated[1]
        q, k = masks(cfg, heads, width, layer, device)
        missing = ~(q[:, axes_q] & k[:, axes_k])
        all_rows = torch.stack((q[:, :planes], q[:, planes:], k[:, :planes], k[:, planes:]))
        add, drop = ~all_rows.any(dim=0), all_rows.all(dim=0)
        for item in old:
            if item["layer"] == layer:
                if not drop[item["head"], item["restore"]]:
                    raise ValueError("Previous action plane is no longer fully present")
                drop[item["head"], item["restore"]] = False
        near, far = [swap_gains(row_gram, gram, missing) / scale for gram in phases[kind]]
        final = .25 * near + .75 * far
        first, second = [
            final.masked_fill(~((add & band)[..., None] & drop[:, None, :]), -torch.inf).max(dim=1)
            for band in (available, ~available)
        ]
        common = torch.minimum(first.values, second.values)
        best, evict = common.max(dim=1)
        for h, (score, d) in enumerate(zip(best.tolist(), evict.tolist(), strict=True)):
            if not torch.isfinite(best[h]):
                continue
            if score <= 0:
                continue
            row = {"layer": layer, "head": h, "evict": d, "matched_score": score}
            for role, choice in zip(ROLES, (first, second), strict=True):
                a = int(choice.indices[h, d])
                row[role] = {"restore": a, "short": float(near[h, a, d]), "long": float(far[h, a, d]),
                             "weighted": float(choice.values[h, d])}
            ranked.append(row)
    ranked.sort(key=lambda x: (-x["matched_score"], x["layer"], x["head"]))
    if len(ranked) < plan["min_positive_heads"]:
        raise ValueError(f"Only {len(ranked)} positive shared layer/head candidates")
    picked = ranked[:DOSE]
    result = {"protocol_sha256": sha(LOCK), "eligible_positive_heads": len(ranked), "swaps": picked}
    WRITE(MASK, result)
    print("selected", len(picked), "of", len(ranked), "shared heads", sha(MASK), flush=True)
    return picked


def move_planes(cfg, picked, role):
    new = cfg.copy()
    width = cfg["hidden_size"] // cfg["num_attention_heads"]
    for key in SIDES.values():
        new[key] = [row.copy() for row in cfg[key]]
        for row in picked:
            shift = row["head"] * width
            restore, evict = shift + row[role]["restore"], shift + row["evict"]
            add, drop = {restore, restore + width // 2}, {evict, evict + width // 2}
            entry = new[key][row["layer"]]
            live = set(entry["keep"])
            if add & live or not drop <= live:
                raise ValueError("Joint plane swap must preserve head, side and layer width")
            entry["keep"] = sorted(live - drop | add)
    return new


def materialize(plan, role, cfg, picked, gpu, dense, original, model_root):
    new = move_planes(cfg, picked, role)
    values, changed, geometry = physical.reconstruct(plan | {"gpu": gpu}, cfg, new, dense, original)
    root = WORK / role
    if root.exists():
        raise ValueError("Physical candidate already exists without a complete registration")
    head_sha = physical.original.head_sha(original[HEAD])
    with TemporaryDirectory(prefix=".build-", dir=WORK) as scratch:
        stage = Path(scratch) / role
        stage.mkdir(mode=0o700)
        for f in model_root.iterdir():
            if f.name not in ("config.json", "mapping.json", MODEL):
                shutil.copyfile(f, stage / f.name)
        target = stage / MODEL
        save_file(values, target, metadata={"format": "pt"})
        model_sha = sha(target)
        write_json(stage / "config.json", new)
        write_json(stage / "mapping.json", READ(model_root / "mapping.json") | {
            "checkpoint": ".", "model_sha256": model_sha,
            "lag_operator_protocol_sha256": sha(LOCK), "lag_operator_mask_sha256": sha(MASK),
            "role": role,
        })
        net = load_variable(stage, "cpu")
        count = sum(x.numel() for x in net.parameters())
        if count != plan["parameters"] or physical.original.head_sha(net.lm_head.weight) != head_sha:
            raise ValueError("Cold round-trip changed the exact parameter count or BF16 output head")
        del net
        with safe_open(target, framework="pt", device="cpu") as reader:
            if set(reader.keys()) != set(original) or any(
                not reader.get_tensor(name).equal(val) for name, val in values.items()
            ):
                raise ValueError("Cold storage changed a Q/K reconstruction or protected tensor")
        spec = prior.native.model_record({"path": stage, "parameters": count, "shards": {MODEL: model_sha}})
        stage.rename(root)
    return spec | {"path": str(root), "full_head_sha256": head_sha, "native_cpu_reload": True,
                   "unchanged_tensors": len(original) - len(changed), "changed_tensors": changed,
                   "per_layer_geometry": geometry}


def export(gpu):
    started = monotonic()
    plan = freeze()
    if RECEIPT.exists():
        verify(MASK, READ(RECEIPT)["mask_sha256"])
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(plan["source_compact"]["path"])
    dense_root = Path(plan["dense"]["path"])
    cfg = READ(root / "config.json")
    checks = [(Path(spec["path"]) / name, digest) for spec in (plan["source_compact"], plan["dense"])
              for name, digest in (spec["shards"] | spec["metadata"]).items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: verify(*item), checks))
    dense, original = read_weights(dense_root), read_weights(root)
    if MASK.exists():
        mask = READ(MASK)
        verify(LOCK, mask["protocol_sha256"])
        picked = mask["swaps"]
    else:
        lease = prior.native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
        with lease.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            picked = select(plan, cfg, dense, torch.device(f"cuda:{gpu}"))
    models = {}
    for role in ROLES:
        models[role] = materialize(plan, role, cfg, picked, gpu, dense, original, root)
        print(role, models[role]["parameters"], models[role]["shards"], flush=True)
    WRITE(RECEIPT, {"protocol_sha256": sha(LOCK), "mask_sha256": sha(MASK), "models": models,
                    "export_seconds": round(monotonic() - started, 2)})
    print(RECEIPT, sha(RECEIPT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    args = parser.parse_args()
    export(args.gpu)
