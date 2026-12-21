"""Fit one per-head matched plane-swap checkpoint against actual attention output."""

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from compression_nll import load_checkpoint
from safetensors import safe_open
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.query_compact import query_weights, read_weights
from scripts import audit_olmo31_protected_qk_denominator as oracle
from scripts import eval_olmo_paired_parent_real_attention as real
from scripts.ifeval_run import sha, verify, write_json

REPORT = oracle.protected.REPORT / "output_swap"
LOCK, FIT, RECEIPT, SCORES = (
    REPORT / f for f in ("protocol.json", "fit.json", "checkpoint.json", "scores.json")
)
ART = oracle.protected.ART.parent / "uniform_reciprocal_protected_qk_output_swap"
OPTIONS, MAX_SWAPS, QUERIES = 4, 64, 16
KINDS = ("q", "k")
read = oracle.read


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for path, digest in p["sources"].items():
            verify(Path(path), digest)
        return p
    if any(path.exists() for path in (ART, FIT, SCORES)):
        raise ValueError("Must freeze rules before selection, export, and verification")
    data = oracle.freeze()
    design = read(oracle.protected.DESIGN)
    files = (
        Path(__file__),
        oracle.LOCK,
        Path(oracle.__file__),
        Path(real.__file__),
        oracle.REPORT / "scores.json",
        oracle.RAW,
        oracle.protected.DESIGN,
        oracle.protected.BUILD,
        Path("src/drydistill/query_compact.py"),
        Path("src/drydistill/olmo_rope.py"),
        Path("scripts/compression_nll.py"),
    )
    p = {
        "sources": {str(f): sha(f) for f in files},
        "input_scope": "Fixed 2,048 official train input tokens from oracle "
        "lock, verification 1,024 disjoint tokens from same lock. Verification consumed once for this selection; "
        "these examples have previously measured the distinct exact denominator intervention and were not used to score swaps.",
        "weights": data["source_weights"],
        "locked_parameters": design["parameters"],
        "reference_layers": 32,
        "protected_planes": design["protected_plane_count"],
        "max_swaps": MAX_SWAPS,
        "choices_each_direction_per_head": OPTIONS,
        "query_positions_per_example": QUERIES,
        "gate": {
            "each_domain_teacher_kl_relative_decrease_min": 0.05,
            "code_nll_relative_to_baseline_max_delta_nat": 0.01,
        },
        "rule": "At most four weak fully kept planes paired with four strong fully deleted planes in the same "
        "layer/head by summed squared actual gain-weighted Q and K row energy product. Exclude all "
        "protected planes. Use evenly spaced 16 reference queries from each frozen fit sequence. "
        "Hold current compact hidden states, pre-mask denominator scales, V and O fixed. Replay softmax "
        "for a single-head exact score change. Measure change in square error relative to dense attention O "
        "on identical hidden states, divided by dense O energy per query. Keep one per head where both "
        "domain changes are < -1e-6, rank by worse-domain improvement, cap 64. Clone parent weights for newly "
        "retained coordinates; refit existing 8+1 RMS compensation only for changed projections.",
        "formal_scope": "Original public and specialty outputs cannot select the mask or choose the implementation. "
        "No new formal inference unless both predeclared relative verification bounds pass.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("swaps rule frozen", sha(LOCK), flush=True)
    return p


def masks(design, device):
    full, protected = [], []
    for layer in range(32):
        mask = torch.zeros((2, 4096), dtype=torch.bool, device=device)
        for p, key in enumerate(("compact_query", "compact_key")):
            mask[p, design["config"][key][layer]["keep"]] = True
        guard = torch.zeros((32, 64), dtype=torch.bool, device=device)
        for h, i in design["protected_layers"][layer]["protected_planes"]:
            guard[h, i] = True
        full.append(mask.view(2, 32, 2, 64))
        protected.append(guard)
    return torch.stack(full), torch.stack(protected)


def candidates(source, compact_masks, protected, options):
    out = []
    for layer, block in enumerate(source.model.layers):
        a = block.self_attn
        q, k = (getattr(a, f"{kind}_proj").weight.float() for kind in KINDS)
        qg, kg = (getattr(a, f"{kind}_norm").weight.float() for kind in KINDS)
        energies = [(w.square().sum(-1) * g.square()).view(32, 2, 64).sum(1) for w, g in ((q, qg), (k, kg))]
        prior = energies[0] * energies[1]
        support = compact_masks[layer]
        kept = support.all(0).all(1) & ~protected[layer]
        absent = ~support.any(0).any(1) & ~protected[layer]
        drop = prior.masked_fill(~kept, torch.inf).argsort(dim=-1, stable=True)[:, :options]
        restore = prior.masked_fill(~absent, -torch.inf).argsort(dim=-1, descending=True, stable=True)[
            :, :options
        ]
        valid = kept.gather(1, drop)[:, :, None] & absent.gather(1, restore)[:, None, :]
        out.append((drop, restore, valid))
    return out


def shape(x):
    return x.view(1, x.shape[1], 32, 128).transpose(1, 2)


def projection(dense, compact, hidden, role):
    source = getattr(dense, f"{role}_proj")(hidden)
    active = getattr(compact, f"{role}_proj")(hidden)
    a = getattr(dense, f"{role}_norm")
    b = getattr(compact, f"{role}_norm")
    common = (active.float().square().mean(-1, keepdim=True) + b.variance_epsilon).rsqrt()
    filled = (a.weight * (source.float() * common)).to(source.dtype)
    return shape(a(source)), shape(b(active)), shape(filled)


def replay_layer(dense, compact, hidden, rotary, positions, choice):
    """Exact softmax for each pair, one changed head at a time, at frozen scales."""
    q, k = (projection(dense, compact, hidden, role) for role in KINDS)
    q_true, k_true = apply_rotary_pos_emb(q[0], k[0], *rotary)
    q_base, k_base = apply_rotary_pos_emb(q[1], k[1], *rotary)
    q_all, k_all = apply_rotary_pos_emb(q[2], k[2], *rotary)
    value = shape(compact.v_proj(hidden))[0].float()
    q_true, q_base, q_all = (x[0, :, positions].float() for x in (q_true, q_base, q_all))
    k_true, k_base, k_all = (x[0].float() for x in (k_true, k_base, k_all))
    allowed = torch.arange(hidden.shape[1], device=hidden.device)[None, :] <= positions[:, None]
    logits = lambda a, b: (a @ b.mT) * dense.scaling
    base = logits(q_base, k_base).masked_fill(~allowed, -torch.inf)
    full = logits(q_true, k_true).masked_fill(~allowed, -torch.inf)
    base_v = base.softmax(-1) @ value
    full_v = full.softmax(-1) @ value
    o = dense.o_proj.weight.float()
    o_blocks = o.view(o.shape[0], 32, 128).permute(1, 0, 2).contiguous()
    normalized = F.linear(full_v.transpose(0, 1).flatten(1), o).square().sum(-1).clamp_min(1e-8)
    residual = F.linear((base_v - full_v).transpose(0, 1).flatten(1), o)
    pullback = torch.einsum("qo,hov->hqv", residual, o_blocks)
    gram = o_blocks.mT @ o_blocks
    drop, restore, valid = choice
    reshape = lambda z: z.reshape(32, z.shape[1], 2, 64)
    drop_q, drop_k = real.gathered_halves(reshape(q_base), drop), real.gathered_halves(reshape(k_base), drop)
    restore_q, restore_k = (
        real.gathered_halves(reshape(q_all), restore),
        real.gathered_halves(reshape(k_all), restore),
    )
    lost = logits(drop_q, drop_k)
    gained = logits(restore_q, restore_k)
    alternative = base[:, None, None] + gained[:, None] - lost[:, :, None]
    diff = alternative.softmax(-1) @ value[:, None, None] - base_v[:, None, None]
    direct = ((diff.reshape(32, -1, 128) @ gram).reshape_as(diff) * diff).sum(-1)
    cross = 2 * (diff * pullback[:, None, None]).sum(-1)
    score = ((direct + cross) / normalized).mean(-1).masked_fill(~valid, torch.nan)
    return score.cpu()


def capture(student, teacher, options, case, query_count):
    ids = torch.tensor([case["ids"]], device=student.device)
    positions = (
        torch.linspace(case["prompt_tokens"] - 1, ids.shape[1] - 2, query_count, device=student.device)
        .round()
        .long()
    )
    outputs = {}
    handles = []

    def pair(layer, a, b):
        def hook(_, args, kwargs):
            outputs[layer] = replay_layer(
                a, b, kwargs["hidden_states"], kwargs["position_embeddings"], positions, options[layer]
            )

        return hook

    with olmo_layer_rope(student):
        try:
            for i, (a, b) in enumerate(zip(teacher.model.layers, student.model.layers, strict=True)):
                handles.append(
                    b.self_attn.register_forward_pre_hook(pair(i, a.self_attn, b.self_attn), with_kwargs=True)
                )
            student.model(input_ids=ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
    if len(outputs) != 32:
        raise ValueError("Expected a measurement for every layer")
    return torch.stack([outputs[i] for i in range(32)])


def select(scores, options, domains, limit):
    means = torch.stack([torch.stack(scores[d]).mean(0) for d in domains])
    both = (means < -1e-6).all(0)
    priority = (-means).amin(0).masked_fill(~both, -torch.inf)
    candidates = []
    for i, h in both.any(dim=(-1, -2)).nonzero().tolist():
        x, y = divmod(int(priority[i, h].argmax()), priority.shape[-1])
        drop, restore, _ = options[i]
        candidates.append(
            {
                "layer_zero_based": i,
                "head": h,
                "remove_plane": int(drop[h, x]),
                "restore_plane": int(restore[h, y]),
                "math_code_delta": means[:, i, h, x, y].tolist(),
                "worse_domain_gain": float(priority[i, h, x, y]),
            }
        )
    candidates.sort(key=lambda r: (-r["worse_domain_gain"], r["layer_zero_based"], r["head"]))
    return candidates[:limit], len(candidates)


def load(name, p, device):
    spec = p["weights"][name]
    folder = Path(spec["path"])
    verify(folder / "model.safetensors", spec["sha256"])
    net = load_checkpoint(folder, device)
    if sum(w.numel() for w in net.parameters()) != spec["parameters"]:
        raise ValueError("Loaded wrong artifact")
    return net


@torch.inference_mode()
def fit(device):
    p = freeze()
    if FIT.exists():
        verify(LOCK, read(FIT)["protocol_sha256"])
        return
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    begin = monotonic()
    dense = load("dense", p, device)
    student = load("compact", p, device)
    mask, guard = masks(read(oracle.protected.DESIGN), device)
    options = candidates(dense, mask, guard, p["choices_each_direction_per_head"])
    domains = oracle.freeze()["cohorts"]["calibration"]
    raw = {}
    for domain, cases in domains.items():
        raw[domain] = []
        for case in cases:
            raw[domain].append(capture(student, dense, options, case, p["query_positions_per_example"]))
            print(domain, case["id"], round(monotonic() - begin, 2), flush=True)
    chosen, eligible = select(raw, options, tuple(domains), p["max_swaps"])
    write_json(
        FIT,
        {
            "protocol_sha256": sha(LOCK),
            "fit_tokens": sum(len(c["ids"]) for x in domains.values() for c in x),
            "candidate_pairs": sum(int(valid.sum()) for _, _, valid in options),
            "heads_passing": eligible,
            "rows": chosen,
            "wall_seconds_including_load": monotonic() - begin,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        },
    )
    print("sealed fit", sha(FIT), len(chosen), "of", eligible, "heads", flush=True)


@torch.inference_mode()
def build(device):
    p = freeze()
    chosen = read(FIT)
    verify(LOCK, chosen["protocol_sha256"])
    if not chosen["rows"]:
        raise ValueError("No exchanges qualified on both domains")
    if RECEIPT.exists():
        verify(FIT, read(RECEIPT)["fit_sha256"])
        verify(ART / "model.safetensors", read(RECEIPT)["weights_sha256"])
        return
    torch.cuda.set_device(device)
    design = read(oracle.protected.DESIGN)
    original, guard = masks(design, "cpu")
    new = original.clone()
    for r in chosen["rows"]:
        l, h, remove, restore = (r[k] for k in ("layer_zero_based", "head", "remove_plane", "restore_plane"))
        if (
            guard[l, h, [remove, restore]].any()
            or not new[l, :, h, :, remove].all()
            or new[l, :, h, :, restore].any()
        ):
            raise ValueError("An exchange violates the protected mask or counterpart state")
        new[l, :, h, :, remove] = False
        new[l, :, h, :, restore] = True
    if not torch.equal(new.sum(dim=(3, 4)), original.sum(dim=(3, 4))) or int(
        (new != original).sum()
    ) != 8 * len(chosen["rows"]):
        raise ValueError("The new mask changed per-head Q/K counts or repeated an exchange")
    dense, compact = (Path(p["weights"][k]["path"]) for k in ("dense", "compact"))
    for folder, key in ((dense, "dense"), (compact, "compact")):
        verify(folder / "model.safetensors", p["weights"][key]["sha256"])
    weights = read_weights(compact)
    config = read(compact / "config.json")
    changed = set()
    with safe_open(dense / "model.safetensors", framework="pt", device="cpu") as src:
        for l in range(32):
            for j, (role, key) in enumerate(zip(KINDS, ("compact_query", "compact_key"), strict=True)):
                keep = new[l, j].flatten()
                if torch.equal(keep, original[l, j].flatten()):
                    continue
                prefix = f"model.layers.{l}.self_attn.{role}"
                w, g = f"{prefix}_proj.weight", f"{prefix}_norm.weight"
                dense_w, dense_g = (src.get_tensor(k).to(device) for k in (w, g))
                packed, gain, ids = query_weights(
                    dense_w, dense_g, (~keep).to(device), 9, design["seed"] + l, True
                )
                selected = keep.nonzero().flatten().tolist()
                if ids.tolist() != selected or not torch.equal(packed[:-9], dense_w[ids]):
                    raise ValueError("Rebuilt incorrect retained weights")
                weights[w], weights[g] = packed.cpu().contiguous(), gain.cpu().contiguous()
                config[key][l]["keep"] = selected
                changed.update((w, g))
    if sum(w.numel() for w in weights.values()) != p["locked_parameters"]:
        raise ValueError("Artifact physical count changed")
    digest = oracle.protected.write_student(weights, config, compact, ART)
    copyfile(compact / "chat_template.jinja", ART / "chat_template.jinja")
    with (
        safe_open(ART / "model.safetensors", framework="pt", device="cpu") as child,
        safe_open(compact / "model.safetensors", framework="pt", device="cpu") as parent,
    ):
        equal = 0
        saved_keys = child.keys()
        for key in saved_keys:
            actual = child.get_tensor(key).view(torch.int16)
            expected = (weights[key] if key in changed else parent.get_tensor(key)).view(torch.int16)
            if not torch.equal(actual, expected):
                raise ValueError(f"Readback mismatch in {key}")
            equal += int(key not in changed)
    verify(ART / "tokenizer.json", sha(compact / "tokenizer.json"))
    write_json(
        RECEIPT,
        {
            "protocol_sha256": sha(LOCK),
            "fit_sha256": sha(FIT),
            "path": str(ART),
            "weights_sha256": digest,
            "config_sha256": sha(ART / "config.json"),
            "tokenizer_sha256": sha(ART / "tokenizer.json"),
            "parameters": p["locked_parameters"],
            "protected_planes": int(guard.sum()),
            "per_head_qk_counts_preserved": True,
            "bitwise_unchanged_tensors": equal,
            "swaps": len(chosen["rows"]),
        },
    )
    print("sealed physical", digest, len(chosen["rows"]), flush=True)


@torch.inference_mode()
def verify_candidate(device):
    p = freeze()
    if SCORES.exists():
        verify(LOCK, read(SCORES)["protocol_sha256"])
        return
    receipt = read(RECEIPT)
    verify(LOCK, receipt["protocol_sha256"])
    verify(FIT, receipt["fit_sha256"])
    verify(ART / "model.safetensors", receipt["weights_sha256"])
    torch.cuda.set_device(device)
    dense = load("dense", p, device)
    student = load_checkpoint(ART, device)
    if sum(w.numel() for w in student.parameters()) != p["locked_parameters"]:
        raise ValueError("Candidate physical count changed through normal load")
    prior = read(oracle.RAW)
    verify(oracle.LOCK, prior["protocol_sha256"])
    cohorts = oracle.freeze()["cohorts"]["verification"]
    result = {}
    for domain, cases in cohorts.items():
        (old,) = [b for b in prior["rows"] if b["split"] == "verification" and b["domain"] == domain]
        if old["cases"] != [c["id"] for c in cases] or old["position_counts"] != [
            c["reference_tokens"] for c in cases
        ]:
            raise ValueError("Verification comparison must reuse identical cases and target mask")
        ids = torch.tensor([c["ids"] for c in cases], device=device)
        pos = torch.arange(ids.shape[1], device=device)[None, :].expand_as(ids)
        prompt = torch.tensor([c["prompt_tokens"] for c in cases], device=device)[:, None]
        target = (pos >= prompt - 1) & (pos < ids.shape[1] - 1)
        selected = ids[:, 1:][target[:, :-1]]
        with olmo_layer_rope(dense):
            full = dense(ids, use_cache=False).logits[target]
        with olmo_layer_rope(student):
            new = student(ids, use_cache=False).logits[target]
        observed = oracle.token_metrics(full, new, selected)
        baseline = old["method"]["native"]
        if not np.allclose(observed["reference_nll"], baseline["reference_nll"], rtol=0, atol=1e-6):
            raise ValueError("Recomputed original dense logits do not match frozen reference")
        a, b = ({k: float(np.mean(v)) for k, v in arr.items()} for arr in (baseline, observed))
        result[domain] = {
            "baseline": a,
            "candidate": b,
            "target_tokens": len(selected),
            "kl_relative_change": b["kl"] / a["kl"] - 1,
            "nll_delta": b["nll"] - a["nll"],
            "candidate_tokens": observed,
        }
    g = p["gate"]
    passed = all(
        -r["kl_relative_change"] >= g["each_domain_teacher_kl_relative_decrease_min"] for r in result.values()
    )
    passed = passed and result["code"]["nll_delta"] <= g["code_nll_relative_to_baseline_max_delta_nat"]
    write_json(
        SCORES,
        {
            "protocol_sha256": sha(LOCK),
            "checkpoint_receipt_sha256": sha(RECEIPT),
            "baseline_raw_sha256": sha(oracle.RAW),
            "gate_passed": passed,
            "verification": result,
        },
    )
    print(
        "one candidate",
        sha(SCORES),
        passed,
        {k: (v["kl_relative_change"], v["nll_delta"]) for k, v in result.items()},
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "build", "verify"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        {"fit": fit, "build": build, "verify": verify_candidate}[args.stage](args.device)
