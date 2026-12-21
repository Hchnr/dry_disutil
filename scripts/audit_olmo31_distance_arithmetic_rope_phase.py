"""Test the phase of restored dense Q/K planes with fixed coefficients and denominator."""

import argparse
import fcntl
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn

from drydistill.query_compact import PROJECTION_CONFIGS
from drydistill.width_search import load_variable
from scripts import audit_olmo31_distance_arithmetic_full_qk as all_qk
from scripts import audit_olmo31_rope_quartile_weight_energy as static
from scripts.ifeval_run import sha, verify

fresh = all_qk.fresh
READ, WRITE = all_qk.READ, all_qk.WRITE
REPORT = fresh.REPORT / "rope_phase_diagnostic"
WORK = fresh.WORK / REPORT.name
LOCK, MATCHES = REPORT / "protocol.json", REPORT / "plane_matches.json"
HIGH, LOWER, RMS_ONLY = "original_high_phase", "same_rows_lower_phase", "dense_rms_action_gains"
ROLES = (HIGH, LOWER, RMS_ONLY)
SIDES = tuple(PROJECTION_CONFIGS)
METRICS = ("strict", "correct", "raw_correct", "natural_eos")


def choose_pairs(plan):
    action, dense = plan["action"], plan["dense_original_math31"]
    root = Path(dense["path"])
    cfg = READ(Path(action["path"]) / "config.json")
    head_count, heads_width = cfg["num_attention_heads"], cfg["hidden_size"]
    if head_count != cfg["num_key_value_heads"] or heads_width // head_count != 128:
        raise ValueError("Phase swap requires the canonical dense paired-half RoPE layout")
    index = READ(root / "model.safetensors.index.json")["weight_map"]
    choices, quartiles = [], Counter()
    energy, available_high_energy = 0.0, 0.0
    with ExitStack() as context:
        handles = {s: context.enter_context(safe_open(root / s, framework="pt", device="cpu"))
                   for s in dense["shards"]}
        for layer, layer_type in enumerate(cfg["layer_types"]):
            kept, row_energy = {}, {}
            for side, key in PROJECTION_CONFIGS.items():
                mask = torch.zeros(heads_width, dtype=torch.bool)
                mask[cfg[key][layer]["keep"]] = True
                kept[side] = mask.reshape(head_count, 2, 64)
                stem = f"model.layers.{layer}.self_attn.{side}"
                w, gain = (handles[index[k]].get_tensor(k) for k in (stem + "_proj.weight", stem + "_norm.weight"))
                row_energy[side] = (w.float().square().sum(-1) * gain.float().square()).double().reshape(
                    head_count, 2, 64
                ).sum(1)
            absent = ~(kept["q"] | kept["k"]).any(1)
            all_energy = row_energy["q"] + row_energy["k"]
            for head in range(head_count):
                high = [j for j in range(16) if absent[head, j]]
                low = [j for j in reversed(range(16, 64)) if absent[head, j]]
                high.sort(key=lambda j: (-float(all_energy[head, j]), j))
                available_high_energy += sum(float(all_energy[head, j]) for j in high)
                for source, target in zip(high[:len(low)], low[:len(high)], strict=True):
                    quartiles[f"{layer_type}/{target // 16}"] += 1
                    energy += float(all_energy[head, source])
                    choices.append({"layer": layer, "head": head, "high_plane": source, "lower_plane": target})
    if not choices or len(choices) != len({tuple(p.values()) for p in choices}):
        raise ValueError("At least one deterministically paired, unique complete plane is required")
    return {"matches": choices, "destination_quartile_by_layer_type": dict(quartiles),
            "matched_planes": len(choices), "matched_original_projected_rows": 4 * len(choices),
            "selected_qk_gain_weighted_energy": energy,
            "all_fully_absent_high_qk_gain_weighted_energy": available_high_energy,
            "matched_fraction_of_fully_absent_high_energy": energy / available_high_energy}


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for p, digest in plan["pins"].items():
            verify(p, digest)
        verify(MATCHES, plan["plane_matches_sha256"])
        return plan
    parent = all_qk.freeze()
    shape = parent["geometry"]
    if shape["batch"] != 8 or list(parent["view"].values()) != ["near", "far"]:
        raise ValueError("Preserve both original B8 groups and their original order")
    pins = {str(p): sha(p) for p in (Path(__file__), all_qk.LOCK, static.RECEIPT,
                                     all_qk.REPORT / "comparison.json")}
    for spec in (parent["action"], parent["dense_original_math31"]):
        root = Path(spec["path"])
        for name, digest in (spec["metadata"] | spec["shards"]).items():
            verify(root / name, digest)
            pins[str(root / name)] = digest
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (WORK / "freeze.lease").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if LOCK.exists():
            return freeze()
        matches = choose_pairs(parent)
        WRITE(MATCHES, matches)
        plan = {"pins": pins, "parent": parent, "plane_matches_sha256": sha(MATCHES),
                "roles": list(ROLES), "reference_roles": [fresh.ACTION, all_qk.RESTORED],
                "primary_comparison": [HIGH, LOWER],
                "mechanism": "The same full dense Math3.1 BF16 Q/K projections feed the stock RMSNorm in all "
                             "three roles with original 5.098% action FFN, V/O and output head held fixed. "
                             "The original phase and the relocation arm use identical physical dense weights, "
                             "RMS gains, support sizes and added high-plane BF16 activations, with a unit "
                             "permutation of both real/imaginary axes of Q and K within individual heads "
                             "after RMS and before RoPE. Destinations are wholly omitted in the action mask. "
                             "The dense-RMS control uses only the original action gain mask and identity "
                             "permutation. This intervention runs at a near-dense parameter count.",
                "selection": "In each layer/head, pair every possible wholly omitted high (index 0–15) "
                             "and lower (16–63) plane. Within that quota choose the high planes in descending "
                             "dense gain-weighted row squared energy, summing all four Q/K rows. Break ties "
                             "by ascending source index, choose destinations by descending lower index. "
                             "The mask uses only frozen weights and geometry.",
                "evaluation": "Previously released 48 arithmetic pairs. Whole original fixed B8 packets, "
                              "free generation throughout, original prompt/scorer/cap, paired task bootstrap. "
                              "Primary endpoint strict far, secondary near and far-minus-near interaction."}
        WRITE(LOCK, plan)
        print("frozen", sha(LOCK), matches["matched_planes"],
              matches["matched_fraction_of_fully_absent_high_energy"],
              matches["destination_quartile_by_layer_type"], flush=True)
    return plan


class PostNormPermutation(nn.Module):
    def __init__(self, normalization, permutation):
        super().__init__()
        self.normalization = normalization
        self.register_buffer("permutation", permutation, persistent=False)

    def forward(self, hidden):
        return self.normalization(hidden).index_select(-1, self.permutation)


def original_gain_state(model, dense):
    gains = {}
    for (layer, side), (_, all_gain) in dense.items():
        attention = model.model.layers[layer].self_attn
        projection = getattr(attention, side + "_proj")
        gain = getattr(attention, side + "_norm").weight
        keep = projection.keep
        inactive = torch.ones_like(gain, dtype=torch.bool)
        inactive[keep] = False
        if gain[inactive].count_nonzero() or not gain[keep].equal(all_gain[keep]):
            raise ValueError("Action gains disagree with verified dense originals on retained coordinates")
        gains[layer, side] = gain.detach().clone(), inactive
    return gains


def permutations(matches, devices):
    sources, targets = {i: [] for i in range(32)}, {i: [] for i in range(32)}
    for match in matches["matches"]:
        layer, head, p, q = (match[x] for x in ("layer", "head", "high_plane", "lower_plane"))
        if not 0 <= p < 16 <= q < 64:
            raise ValueError("High and lower RoPE frequencies overlap")
        sources[layer].extend((head * 128 + p, head * 128 + p + 64))
        targets[layer].extend((head * 128 + q, head * 128 + q + 64))
    return {l: (torch.tensor(sources[l], device=devices, dtype=torch.long),
                torch.tensor(targets[l], device=devices, dtype=torch.long)) for l in sources}


@contextmanager
def change_phase(model, dense, baseline, matches, role, device):
    order = torch.arange(4096, device=device)
    lookup = permutations(matches, device)
    new = {}
    for (layer, side), (project, original_gain) in dense.items():
        action_gain, absent = baseline[layer, side]
        source, target = lookup[layer]
        if not absent[source].all() or not absent[target].all():
            raise ValueError("Cannot add or relocate a plane through retained coordinates")
        gain = action_gain.clone()
        if role != RMS_ONLY:
            gain[source] = original_gain[source]
        new[layer, side] = project, nn.Parameter(gain, requires_grad=False)
    with all_qk.restoration.restore(model, new, range(32)):
        originals = {}
        try:
            for layer in range(32):
                source, target = lookup[layer]
                perm = order.clone()
                if role == LOWER:
                    perm[target], perm[source] = source, target
                    if not perm.sort().values.equal(order):
                        raise ValueError("Relocation must be bijective")
                for side in SIDES:
                    attention = model.model.layers[layer].self_attn
                    key = side + "_norm"
                    norm = getattr(attention, key)
                    originals[layer, side] = norm
                    setattr(attention, key, PostNormPermutation(norm, perm))
            yield
        finally:
            for (layer, side), norm in originals.items():
                setattr(model.model.layers[layer].self_attn, side + "_norm", norm)


def packet_paths(role, group, start):
    name = f"{group}_{start:02d}.json"
    return REPORT / role / name, WORK / role / name


def read_packet(role, group, start, ids):
    public, private = packet_paths(role, group, start)
    evidence = READ(public)
    verify(LOCK, evidence["protocol_sha256"])
    if (str(private) != evidence["private_output"] or private.stat().st_mode & 0o777 != 0o600
            or evidence["role"] != role or evidence["group"] != group or evidence["packet_start"] != start):
        raise ValueError("Changed provenance or packet role")
    verify(private, evidence["raw_sha256"])
    by_id = {r["id"]: r for r in READ(private)}
    if set(by_id) != set(ids) or len(ids) != 8:
        raise ValueError("Changed frozen B8 roster")
    return [by_id[i] for i in ids], evidence


@torch.inference_mode()
def run(plan, group, gpu, roles):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    parent = plan["parent"]
    cases, shape = READ(fresh.ROWS)[group], parent["geometry"]
    spec = parent["action"]
    root = Path(spec["path"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in cases):
        raise ValueError("An original prompt input sequence changed")
    cuda_lease = all_qk.NATIVE.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with cuda_lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = load_variable(root, device)
        untouched = all_qk.non_qk(model)
        if sum(x.numel() for x in model.parameters()) != spec["parameters"]:
            raise ValueError("Expected authentic 5.098% action host")
        dense = all_qk.restoration.full_pairs(parent["dense_original_math31"], device)
        baseline = original_gain_state(model, dense)
        matches = READ(MATCHES)
        for role in roles:
            with change_phase(model, dense, baseline, matches, role, device):
                if all_qk.non_qk(model) != untouched:
                    raise ValueError("Changed non-Q/K trainable parameters")
                restored_size = sum(p.numel() for p in model.parameters())
                if restored_size != 7_291_719_680:
                    raise ValueError("Every role must use the same complete projection size")
                print(role, group, "ready", restored_size, flush=True)
                for start in parent["packet_starts"]:
                    path, private = packet_paths(role, group, start)
                    batch = cases[start:start + shape["batch"]]
                    if path.exists():
                        read_packet(role, group, start, [q["id"] for q in batch])
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    private.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    timer = monotonic()
                    outputs = all_qk.NATIVE.packet(model, tok, batch, shape, group)
                    if any(r["finish"] not in ("eos", "length") or len(r["tokens"]) > 2048
                           or (r["finish"] == "length" and len(r["tokens"]) != 2048) for r in outputs):
                        raise ValueError("Observed a changed original token cap or finish policy")
                    fresh.native.PRIVATE_WRITE(private, outputs)
                    wall = monotonic() - timer
                    WRITE(path, {"protocol_sha256": sha(LOCK), "role": role, "group": group,
                                 "packet_start": start, "private_output": str(private),
                                 "raw_sha256": sha(private), "wall_seconds": wall, "gpu": gpu,
                                 "physical_host_parameters": spec["parameters"],
                                 "intervened_parameters": restored_size})
                    print(role, group, start + 8, "/48", round(wall, 2), flush=True)
                torch.cuda.empty_cache()


def paired(values, by, geometry, role, other):
    endpoints = []
    for selected in (role, other):
        endpoints.append(np.array([[r["strict"] for r in values[selected][g]] for g in geometry["groups"]],
                                  dtype=np.int8))
    d = (endpoints[0] - endpoints[1]).astype(np.float64) * 100
    avg, interaction = d.mean(0), d[1] - d[0]
    def row(x):
        return {"delta_pp": float(np.mean(x)),
                "ci95_pp": np.quantile(x[by].mean(axis=1), [.025, .975]).tolist()}
    return {"overall": row(avg), "far_minus_near": row(interaction),
            **{fresh.VIEWS[g]: row(d[i]) | {"gains": int((d[i] > 0).sum()), "losses": int((d[i] < 0).sum()),
                                            "same_tokens_and_finish": sum(
                                                (a["tokens"], a["finish"]) == (b["tokens"], b["finish"])
                                                for a, b in zip(values[role][g], values[other][g], strict=True)
                                            )}
               for i, g in enumerate(geometry["groups"])}}


def compare(plan):
    parent = plan["parent"]
    cases, geo = READ(fresh.ROWS), parent["geometry"]
    roles = (*ROLES, fresh.ACTION, all_qk.RESTORED)
    values = {r: {g: [] for g in geo["groups"]} for r in roles}
    evidence = {}
    registered = fresh.native.model_for(READ(fresh.LOCK), fresh.ACTION)[1]
    full_evidence = READ(all_qk.REPORT / "comparison.json")["restored_packets"]
    with patch.multiple(fresh.native, REPORT=fresh.REPORT, WORK=fresh.WORK, LOCK=fresh.LOCK, ROWS=fresh.ROWS):
        for group in geo["groups"]:
            for start in parent["packet_starts"]:
                batch = cases[group][start:start + geo["batch"]]
                ids = [r["id"] for r in batch]
                for role in roles:
                    if role in ROLES:
                        path, _ = packet_paths(role, group, start)
                        rows, _ = read_packet(role, group, start, ids)
                    elif role == fresh.ACTION:
                        path, _ = fresh.native.packet_paths(role, group, start)
                        verify(path, parent["comparison_packet_pins"][str(path)])
                        out = fresh.native.read_result(role, group, start, registered, ids)
                        ordered = {r["id"]: r for r in out}
                        rows = [ordered[x] for x in ids]
                    else:
                        path, _ = all_qk.packet_paths(group, start)
                        verify(path, full_evidence[str(path)])
                        rows, _ = all_qk.read_restored(group, start, batch)
                    values[role][group].extend(rows)
                    evidence[str(path)] = sha(path)
    counts = {r: {fresh.VIEWS[g]: {m: sum(x[m] if m != "natural_eos" else x["finish"] == "eos" for x in rows)
                                   for m in METRICS} for g, rows in v.items()} for r, v in values.items()}
    draw = np.random.default_rng(geo["seed"]).integers(48, size=(geo["draws"], 48))
    pairs = [(HIGH, LOWER), (HIGH, RMS_ONLY), (LOWER, RMS_ONLY), (RMS_ONLY, fresh.ACTION),
             (HIGH, fresh.ACTION), (LOWER, fresh.ACTION), (all_qk.RESTORED, HIGH)]
    contrasts = {f"{a}_minus_{b}": paired(values, draw, geo, a, b) for a, b in pairs}
    out = {"protocol_sha256": sha(LOCK), "packets": evidence, "counts": counts, "paired_strict": contrasts}
    path = REPORT / "comparison.json"
    WRITE(path, out)
    print(path, sha(path), counts, contrasts, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "run", "compare"))
    cli.add_argument("--group", choices=tuple(fresh.VIEWS))
    cli.add_argument("--gpu", type=int, choices=(0, 1))
    cli.add_argument("--roles", nargs="+", choices=ROLES, default=ROLES)
    opts = cli.parse_args()
    if opts.mode == "run" and (opts.group is None or opts.gpu is None):
        cli.error("run requires --group and --gpu")
    torch.set_num_threads(4)
    plan = freeze()
    if opts.mode == "run":
        run(plan, opts.group, opts.gpu, opts.roles)
    elif opts.mode == "compare":
        compare(plan)


if __name__ == "__main__":
    main()
