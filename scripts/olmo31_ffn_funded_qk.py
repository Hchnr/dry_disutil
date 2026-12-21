"""Restore high-frequency OLMo Q/K planes by trading existing FFN channels."""

import argparse
import fcntl
import gc
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from drydistill.query_compact import PROJECTION_CONFIGS, query_weights
from drydistill.weight_moments import quadrature
from drydistill.width_search import load_variable
from scripts import audit_olmo31_distance_arithmetic_full_qk as full
from scripts import calibrate_olmo31_qk_plane_exchange as plane
from scripts import eval_olmo31_distance_arithmetic_holdout as distance
from scripts.ifeval_run import sha, verify
from scripts.olmo2_ffn_diagonal_propagation import (
    attention_marginals,
    embedding_marginals,
    ffn_marginals,
    swiglu_marginals,
)
from scripts.olmo3_ffn_position_marginals import moment_rank
from scripts.query_layered_frontier import write_student

ROLE = "ffn_funded_high_quartile"
REPORT = distance.REPORT / "ffn_funded_qk"
WORK = distance.WORK / "ffn_funded_qk"
LOCK = REPORT / "protocol.json"
CHECKPOINT = REPORT / "checkpoint.json"
READ, WRITE, NATIVE = distance.READ, full.WRITE, distance.native


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for name, digest in plan["pins"].items():
            verify(name, digest)
        return plan
    reference = full.freeze()
    action, dense = reference["action"], reference["dense_original_math31"]
    cfg = READ(Path(action["path"]) / "config.json")
    if (cfg["num_hidden_layers"], cfg["hidden_size"], cfg["num_attention_heads"],
            cfg["num_key_value_heads"]) != (32, 4096, 32, 32):
        raise ValueError("The fixed transfer expects 32 layers of paired OLMo 7B heads")
    inputs = (Path(__file__), full.LOCK, distance.LOCK, distance.ROWS,
              distance.REPORT / "comparison.json", Path(plane.__file__), plane.parent.LOCK,
              Path("scripts/olmo2_ffn_diagonal_propagation.py"),
              Path("scripts/olmo3_ffn_position_marginals.py"),
              Path("src/drydistill/query_compact.py"), Path("scripts/query_layered_frontier.py"))
    plan = {
        "pins": {str(p): sha(p) for p in inputs}, "action": action, "dense": dense,
        "planes_per_layer": 48, "ffn_channels_per_layer": 64, "plane_interval": [0, 16],
        "rms_seed": READ(plane.parent.LOCK)["compensation_seed"],
        "ffn_prior": {"quadrature_order": 24, "body_self_mass": 0.25, "body_neighbors": 8},
        "decision": "In each layer rank entirely absent planes from the top RoPE frequency quartile "
                    "by sqrt(Q energy times K energy) with dense BF16 gains and row square norms. "
                    "Retain every original live action coordinate and retain original RMS sketch rank. "
                    "Pay for 4 new native rows per plane by removing 3 rows or columns per FFN channel, "
                    "balanced independently within each layer. Rank FFN importance by the maximum "
                    "of the body moment score and the layer-sum matched "
                    "first-position moment score, both propagated solely from the existing action weights. "
                    "Measure one fixed export, with no calibration examples, model forwards or gate selection.",
        "evaluation": "Run original paired B8/2048 near and far arithmetic with exact number and EOS. "
                      "Compare to the action, same-width pristine, and 1.612%-smaller references. "
                      "These old released results are diagnosis only. Holdout replication is separate.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    WRITE(LOCK, plan)
    return plan


def ffn_choices(model, prior, count, device):
    rules = quadrature(device, order=prior["quadrature_order"])
    body = first = embedding_marginals(model.model.embed_tokens.weight, chunk=8192)
    choices = []
    for block in model.model.layers:
        gate, up, down = (p.weight.float() for p in
                          (block.mlp.gate_proj, block.mlp.up_proj, block.mlp.down_proj))
        scores, updated = [], []
        for current, mass in ((body, prior["body_self_mass"]), (first, 1)):
            inputs = attention_marginals(current, block, mass, prior["body_neighbors"])
            moments = swiglu_marginals(gate, up, inputs, *rules)
            metric, nxt = ffn_marginals(inputs, gate, up, down, moments, block.post_feedforward_layernorm)
            scores.append((moments.second * metric).clamp_min(0))
            updated.append(nxt)
        body, first = updated
        if not all(torch.isfinite(x).all() for x in scores):
            raise FloatingPointError("Nonfinite channel moment energy")
        score, _ = moment_rank(scores[1], scores[0])
        cut = score.argsort(stable=True)[:count].cpu().sort().values
        choices.append((cut, [float(x[cut.to(device)].sum() / x.sum().clamp_min(1e-30)) for x in scores]))
    return choices


def restore_candidates(dense, remove, n, interval):
    energies = torch.stack([(w.float().square().sum(-1) * g.float().square()).reshape(32, 2, 64).sum(1)
                            for w, g in zip(dense[::2], dense[1::2], strict=True)])
    fully_absent = remove.reshape(2, 32, 2, 64).all(0).all(1)
    low, high = interval
    eligible = fully_absent[:, low:high]
    if int(eligible.sum()) < n:
        raise ValueError("Not enough fully absent high-frequency coupled Q/K planes")
    rank = (energies[0] * energies[1]).sqrt()[:, low:high].masked_fill(~eligible, -torch.inf)
    indices = rank.flatten().argsort(descending=True, stable=True)[:n]
    head = indices // (high - low)
    frequency = indices % (high - low) + low
    coordinates = head * 128 + frequency
    rows = torch.cat((coordinates, coordinates + 64))
    old = remove.clone()
    remove[:, rows] = False
    return head, frequency, old[:, rows]


@torch.inference_mode()
def export(plan, gpu):
    if CHECKPOINT.exists():
        verify(LOCK, READ(CHECKPOINT)["protocol_sha256"])
        return READ(CHECKPOINT)
    root = Path(plan["action"]["path"])
    shard, = plan["action"]["shards"]
    verify(root / shard, plan["action"]["shards"][shard])
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    action = load_variable(root, device).requires_grad_(False)
    cuts = ffn_choices(action, plan["ffn_prior"], plan["ffn_channels_per_layer"], device)
    del action
    gc.collect()
    torch.cuda.empty_cache()

    source = load_file(str(root / shard))
    state, cfg = source.copy(), READ(root / "config.json")
    dense_qk = plane.dense_qk(plan, device)
    layers, changed, total_add, total_cut = [], set(), 0, 0
    for layer, ((cut, shares), dense) in enumerate(zip(cuts, dense_qk, strict=True)):
        mask = torch.ones((2, cfg["hidden_size"]), dtype=torch.bool, device=device)
        for j, field in enumerate(PROJECTION_CONFIGS.values()):
            mask[j, cfg[field][layer]["keep"]] = False
        head, frequency, checked = restore_candidates(dense, mask, plan["planes_per_layer"],
                                                      plan["plane_interval"])
        if not checked.all():
            raise ValueError("An already-retained action coordinate cannot count as a restoration")
        report = {"layer": layer, "restored_head_plane": list(zip(head.tolist(), frequency.tolist())),
                  "removed_current_ffn_channels": cut.tolist(), "ffn_prior_removed_mass_body_first": shares}
        qk_count = 0
        for j, (side, field) in enumerate(PROJECTION_CONFIGS.items()):
            entry = cfg[field][layer]
            proj, norm, keep = query_weights(*dense[2*j:2*j+2], mask[j], entry["rank"],
                                             plan["rms_seed"] + layer, entry["diagonal"])
            if not (proj[:len(keep)].equal(dense[2*j][keep])
                    and norm[keep].equal(dense[2*j+1][keep]) and not norm[mask[j]].count_nonzero()):
                raise ValueError("The restored Q/K rows and associated RMS gains must remain original BF16")
            old_count = len(entry["keep"])
            if not set(entry["keep"]) < set(keep.tolist()):
                raise ValueError("The transfer must preserve every previously active action row")
            entry["keep"] = keep.tolist()
            qk_count += len(keep) - old_count
            for suffix, value in (("proj", proj), ("norm", norm)):
                key = f"model.layers.{layer}.self_attn.{side}_{suffix}.weight"
                state[key] = value.cpu().contiguous()
                changed.add(key)
        width = cfg["intermediate_sizes"][layer]
        keep_ffn = torch.ones(width, dtype=torch.bool)
        keep_ffn[cut] = False
        cfg["intermediate_sizes"][layer] -= len(cut)
        for part, axis in (("gate", 0), ("up", 0), ("down", 1)):
            key = f"model.layers.{layer}.mlp.{part}_proj.weight"
            state[key] = source[key].index_select(axis, keep_ffn.nonzero().flatten()).contiguous()
            changed.add(key)
        if qk_count != 4 * plan["planes_per_layer"] or qk_count != 3 * len(cut):
            raise ValueError("Per-layer Q/K row count must exactly equal FFN-equivalent rows")
        layers.append(report)
        total_add += qk_count
        total_cut += len(cut)
        print("prepared", layer + 1, "/32", flush=True)
    physical = sum(x.numel() for x in state.values())
    if physical != plan["action"]["parameters"]:
        raise ValueError("The target budget did not match before export")
    target = WORK / ROLE
    digest = write_student(state, cfg, root, target)
    record = NATIVE.model_record({"path": target, "shards": {"model.safetensors": digest}, "parameters": physical})
    with safe_open(target / "model.safetensors", framework="pt", device="cpu") as reopened:
        if set(reopened.keys()) != source.keys() or any(
            not reopened.get_tensor(k).view(torch.uint8).equal(source[k].view(torch.uint8))
            for k in source.keys() - changed
        ):
            raise ValueError("The exported model touched a protected action tensor")
    del state, source, dense_qk
    gc.collect()
    loaded = load_variable(target, "cpu")
    if sum(x.numel() for x in loaded.parameters()) != physical or loaded.lm_head.weight.dtype != torch.bfloat16:
        raise ValueError("The standalone BF16 cold load failed the parameter audit")
    if record["metadata"]["tokenizer.json"] != plan["action"]["metadata"]["tokenizer.json"]:
        raise ValueError("The transfer changed the tokenizer")
    receipt = {"protocol_sha256": sha(LOCK), "models": {ROLE: record}, "layers": layers,
               "restored_projection_rows": total_add, "removed_ffn_channels": total_cut,
               "reallocated_parameters": total_add * cfg["hidden_size"], "construction_tokens": 0,
               "construction_model_forwards": 0, "construction_backwards": 0,
               "exact_unmodified_original_tensor_bytes": True, "changed_tensor_names": sorted(changed),
               "cold_standalone_bf16_load": True}
    WRITE(CHECKPOINT, receipt)
    print(CHECKPOINT, sha(CHECKPOINT), physical, total_add, total_cut, flush=True)
    return receipt


def gather(role, geometry, bank, candidate):
    report, work, lock = (REPORT, WORK, LOCK) if role == ROLE else (distance.REPORT, distance.WORK, distance.LOCK)
    packets, results = {}, {}
    with patch.multiple(NATIVE, REPORT=report, WORK=work, LOCK=lock, ROWS=distance.ROWS):
        _, model_sha = NATIVE.model_for(geometry if role == ROLE else READ(distance.LOCK), role)
        for group in geometry["groups"]:
            items = bank[group]
            results[group] = []
            for start in range(0, len(items), geometry["batch"]):
                ids = [row["id"] for row in items[start:start+geometry["batch"]]]
                path, _ = NATIVE.packet_paths(role, group, start)
                current = sha(path)
                if role != ROLE and current != candidate[str(path)]:
                    raise ValueError("A previously frozen baseline packet changed")
                rows = {row["id"]: row for row in NATIVE.read_result(role, group, start, model_sha, ids)}
                results[group].extend(rows[key] for key in ids)
                packets[str(path)] = current
    return results, packets


def compare(geometry):
    bank = READ(distance.ROWS)
    by_role, packets = {}, {}
    prior = READ(distance.REPORT / "comparison.json")["packets"]
    for role in (ROLE, *distance.REFERENCES):
        by_role[role], proofs = gather(role, geometry, bank, prior)
        packets.update(proofs)
    draws = np.random.default_rng(geometry["seed"]).integers(48, size=(geometry["draws"], 48))
    counts, labels = {}, {}
    for role, groups in by_role.items():
        counts[role], strict = {}, []
        for group in geometry["groups"]:
            rows = groups[group]
            counts[role][distance.VIEWS[group]] = {
                **{key: sum(row[key] for row in rows) for key in ("strict", "correct", "raw_correct")},
                "eos": sum(row["finish"] == "eos" for row in rows),
            }
            strict.append([row["strict"] for row in rows])
        labels[role] = np.array(strict, dtype=int)
    effects = {}
    for baseline in distance.REFERENCES:
        delta = labels[ROLE] - labels[baseline]
        contrasts = dict(zip(("near", "far", "pooled", "far_minus_near"),
                             (delta[0], delta[1], delta.mean(0), delta[1]-delta[0]), strict=True))
        effects[baseline] = {name: {"delta_pp": 100 * float(d.mean()),
                                     "ci95_pp": (100 * np.quantile(d[draws].mean(1), [.025, .975])).tolist()}
                             for name, d in contrasts.items()}
    result = {"protocol_sha256": sha(LOCK), "n_underlying_tasks": 48, "comparisons": effects,
              "counts": counts, "packets": packets, "checkpoint_sha256": sha(CHECKPOINT)}
    WRITE(REPORT / "comparison.json", result)
    print(counts, effects, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "export", "run", "compare"))
    parser.add_argument("--gpu", type=int, choices=(6, 7), default=6)
    parser.add_argument("--group", choices=tuple(distance.VIEWS))
    args = parser.parse_args()
    plan = freeze()
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
    if args.mode in ("export", "run"):
        with lease.open("a") as slot:
            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == "export":
                export(plan, args.gpu)
                return
            if args.group is None:
                parser.error("run requires --group")
            geometry = READ(distance.LOCK)
            receipt = READ(CHECKPOINT)
            verify(LOCK, receipt["protocol_sha256"])
            geometry["models"][ROLE] = receipt["models"][ROLE]
            torch.set_num_threads(4)
            with patch.multiple(NATIVE, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ROWS=distance.ROWS):
                NATIVE.run(geometry, ROLE, args.group, args.gpu)
    elif args.mode == "compare":
        geometry = READ(distance.LOCK)
        receipt = READ(CHECKPOINT)
        verify(LOCK, receipt["protocol_sha256"])
        geometry["models"][ROLE] = receipt["models"][ROLE]
        compare(geometry)
    else:
        print(LOCK, sha(LOCK), flush=True)


if __name__ == "__main__":
    main()
