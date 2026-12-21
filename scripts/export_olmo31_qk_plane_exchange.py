"""Select and materialize matched 256-head Q/K exchange controls."""

import argparse
import fcntl
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from drydistill.query_compact import PROJECTION_CONFIGS, query_weights
from drydistill.width_search import load_variable
from scripts import calibrate_olmo31_qk_plane_exchange as c
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = c.REPORT, c.WORK
SELECTION_LOCK = REPORT / "selection_protocol.json"
RECEIPT = REPORT / "checkpoints.json"


def freeze(plan):
    recorded = {}
    for domain in c.DOMAINS:
        path = REPORT / f"{domain}_capture.json"
        result = c.READ(path)
        verify(c.LOCK, result["protocol_sha256"])
        if len(result["rows"]) != plan["fit_per_domain"]:
            raise ValueError("Not all archived fit trajectories were captured")
        for row in result["rows"]:
            verify(row["path"], row["sha256"])
        recorded[domain] = result["rows"]
    inputs = (Path(__file__), c.LOCK, *(REPORT / f"{d}_capture.json" for d in c.DOMAINS),
              Path("src/drydistill/query_compact.py"), c.parent.LOCK)
    settings = {"pins": {str(p): sha(p) for p in inputs}, "records": recorded,
                "scope": "Rank the previously frozen development probes only. Choose one complete Q/K RoPE "
                         "plane swap in each of 256 shared heads. Capture and mask selection use identical quotas; "
                         "only the candidate ranking objective differs. Recompute both original-rank RMS tails "
                         "only in changed projections, with the original seeds. No extra params or output rows."}
    if SELECTION_LOCK.exists() and c.READ(SELECTION_LOCK) != settings:
        raise ValueError("A frozen physical comparison changed")
    if not SELECTION_LOCK.exists():
        write_json(SELECTION_LOCK, settings)
    return settings


def legal_planes(config):
    heads = config["num_attention_heads"]
    dims = config["hidden_size"] // heads
    masks = []
    for side in PROJECTION_CONFIGS.values():
        active = torch.zeros((32, heads * dims), dtype=torch.bool)
        for idx, entry in enumerate(config[side]):
            active[idx, entry["keep"]] = True
        masks.append(active.reshape(32, heads, 2, dims // 2))
    joint = torch.stack(masks)
    return (~joint.any(dim=(0, 3))), joint.all(dim=(0, 3))


def balance(x):
    return .5 * (x.mean(0) + x.amin(0))


def find_shortlist(plan, settings, config):
    add, drop = legal_planes(config)
    eligible = add.any(-1) & drop.any(-1)
    energy, slopes, normalizers = [], [], {}
    for domain, records in settings["records"].items():
        by_trace, errors = [], []
        for descriptor in records:
            with safe_open(descriptor["path"], framework="pt", device="cpu") as tape:
                if tape.metadata() != {"protocol_sha256": sha(c.LOCK), "domain": domain}:
                    raise ValueError("Capture tape belongs to the wrong development protocol")
                v = tape.get_tensor("linear")
                errors.append(tape.get_tensor("baseline_kl"))
            group = v.permute(1, 0, 2, 3, 4)
            relevant = torch.cat((group[:, :, 0][:, add], group[:, :, 1][:, drop]), dim=1)
            scale = torch.quantile(relevant.abs(), .90, dim=1).clamp_min(1e-14)
            normalizers[domain, descriptor["slot"]] = scale
            by_trace.append(v / scale[None, :, None, None, None])
        energy.append(torch.stack(errors).mean(0))
        slopes.append(torch.stack(by_trace).mean(0))
    rank = torch.stack(energy).mean(0).masked_fill(~eligible, -torch.inf)
    quota = rank.flatten().argsort(descending=True, stable=True)[:plan["swaps"]].tolist()
    if len(quota) != plan["swaps"] or not torch.isfinite(rank.flatten()[quota]).all():
        raise ValueError("Not enough exact evict/restore pairs to fill the shared head quotas")
    coarse = balance(torch.stack(slopes))
    shortlist = {}
    k = plan["shortlist_each_side"]
    for index in quota:
        layer, head = divmod(index, config["num_attention_heads"])
        union = set()
        for mode in range(2):
            restore_order = coarse[layer, mode, 0, head].masked_fill(~add[layer, head], -torch.inf)
            remove_order = coarse[layer, mode, 1, head].masked_fill(~drop[layer, head], -torch.inf)
            a = restore_order.argsort(descending=True, stable=True)[:min(k, int(add[layer, head].sum()))].tolist()
            b = remove_order.argsort(descending=True, stable=True)[:min(k, int(drop[layer, head].sum()))].tolist()
            union.update((x, y) for x in a for y in b)
        shortlist.setdefault(layer, {})[head] = sorted(union)
    return shortlist, normalizers


def plane_matrices(q, k, planes):
    indices = torch.stack((planes, planes + q.shape[-1]//2), dim=1)
    return q[:, indices].permute(1, 0, 2) @ k[:, indices].permute(1, 2, 0)


def exact_softmax_swaps(z, current, teacher, benefit, scale, head, pairs):
    options = torch.tensor(pairs, device=current.device)
    plus = plane_matrices(z["restoreq"][head], z["restorek"][head], options[:, 0])
    minus = plane_matrices(z["q"][head], z["k"][head], options[:, 1])
    change = scale * (plus - minus)
    baseline = current[head]
    advanced = baseline[None] + change
    diff = advanced.softmax(-1) - baseline.softmax(-1)[None]
    action = (benefit[head] * diff).sum((1, 2))
    kl = ((teacher[head] * change).sum(-1) - advanced.logsumexp(-1) + baseline.logsumexp(-1)).mean(-1)
    return torch.stack((action, kl), dim=1).double().cpu()


@torch.no_grad()
def select(plan, settings, cfg, device):
    shortlist, norm = find_shortlist(plan, settings, cfg)
    totals = [{(l, h): torch.zeros((len(pairs), 2), dtype=torch.float64)
               for l, heads in shortlist.items() for h, pairs in heads.items()} for _ in c.DOMAINS]
    for j, domain in enumerate(c.DOMAINS):
        for descriptor in settings["records"][domain]:
            with safe_open(descriptor["path"], framework="pt", device="cpu") as tape:
                q = tape.get_tensor("queries")
                for layer, heads in shortlist.items():
                    names = ("q", "k", "restoreq", "restorek", "denseq", "densek", "v", "reverse", "geometry")
                    current_tape = {k: tape.get_tensor(f"{layer}/{k}") for k in names}
                    z, current, target, value, _, scale = c.distribution(current_tape, q, device)
                    for head, pairs in heads.items():
                        x = exact_softmax_swaps(z, current, target, value, scale, head, pairs)
                        totals[j][layer, head] += x / norm[domain, descriptor["slot"]] / plan["fit_per_domain"]
                print("exact softmax shortlist", domain, descriptor["slot"], flush=True)
    chosen = {key: [] for key in c.SOURCE_ROLES}
    for layer, heads in sorted(shortlist.items()):
        for head, pairs in sorted(heads.items()):
            exact = torch.stack([v[layer, head] for v in totals])
            same = balance(exact)
            for m, role in enumerate(c.SOURCE_ROLES):
                j = int(same[:, m].argmax())
                a, b = pairs[j]
                chosen[role].append({"layer": layer, "head": head, "restore": a, "evict": b,
                                     "domain_action_benefits": exact[:, j, 0].tolist(),
                                     "domain_kl_benefits": exact[:, j, 1].tolist()})
    if any(len(x) != plan["swaps"] for x in chosen.values()):
        raise ValueError("Selection failed to fill the physical exchange budget")
    write_json(c.MASKS, {"selection_protocol_sha256": sha(SELECTION_LOCK), "domains": list(c.DOMAINS),
                         "exact_softmax_scored_options": sum(len(p) for x in shortlist.values() for p in x.values()),
                         "same_head_quota": True, "exchanges": chosen})
    return chosen


def new_mask(cfg, exchanges):
    add, drop = legal_planes(cfg)
    changed = {}
    d = cfg["hidden_size"] // cfg["num_attention_heads"]
    heads = set()
    for change in exchanges:
        i, h, a, b = (change[k] for k in ("layer", "head", "restore", "evict"))
        if (i, h) in heads or not add[i, h, a] or not drop[i, h, b]:
            raise ValueError("A saved exchange does not preserve complete Q/K RoPE pairs and head quotas")
        heads.add((i, h))
        changed.setdefault(i, []).append((h*d+a, h*d+a+d//2, h*d+b, h*d+b+d//2))
    return changed


@torch.inference_mode()
def export(plan, cfg, maps, gpu):
    device = torch.device(f"cuda:{gpu}")
    source = Path(plan["source"]["path"])
    shard, = plan["source"]["shards"]
    verify(source / shard, plan["source"]["shards"][shard])
    tensors = load_file(source / shard)
    dense = c.dense_qk(plan, device)
    seed = c.READ(c.parent.LOCK)["compensation_seed"]
    models = {}
    for role in c.SOURCE_ROLES:
        state = tensors.copy()
        new = c.READ(source / "config.json")
        changed = new_mask(cfg, maps[role])
        projected = set()
        for i, swaps in changed.items():
            for j, (side, key) in enumerate(PROJECTION_CONFIGS.items()):
                entry = new[key][i]
                former = set(entry["keep"])
                live = former.copy()
                for a, aa, b, bb in swaps:
                    live.update((a, aa))
                    live.difference_update((b, bb))
                remove = torch.ones(cfg["hidden_size"], dtype=torch.bool, device=device)
                remove[sorted(live)] = False
                original, gains = dense[i][2*j:2*j+2]
                weights, newgain, order = query_weights(original, gains, remove, entry["rank"], seed + i,
                                                        entry["diagonal"])
                if (len(former) != len(live) or order.tolist() != sorted(live)
                        or not weights[:len(live)].equal(original[order]) or newgain[remove].count_nonzero()):
                    raise ValueError("Export changed an exact parameter or native row-preservation invariant")
                entry["keep"] = order.tolist()
                for part, value in (("proj", weights), ("norm", newgain)):
                    name = f"model.layers.{i}.self_attn.{side}_{part}.weight"
                    if tensors[name].shape != value.shape:
                        raise ValueError("Plane exchange cannot change buffer sizes or rank")
                    state[name] = value.cpu().contiguous()
                    projected.add(name)
        root = WORK / role
        root.mkdir(exist_ok=True, mode=0o700)
        for path in source.iterdir():
            if path.is_file() and path.suffix != ".safetensors" and path.name != "config.json":
                shutil.copyfile(path, root / path.name)
        write_json(root / "config.json", new)
        path = root / "model.safetensors"
        save_file(state, str(path), metadata={"format": "pt"})
        with safe_open(path, framework="pt", device="cpu") as roundtrip:
            if set(roundtrip.keys()) != set(tensors) or any(not roundtrip.get_tensor(k).equal(tensors[k])
                                                            for k in tensors.keys()-projected):
                raise ValueError("A frozen non-exchanged tensor differs after cold readback")
        checked = load_variable(root, "cpu")
        n = sum(p.numel() for p in checked.parameters())
        del checked
        if n != plan["source"]["parameters"]:
            raise ValueError("Standalone native load changed the recorded parameter count")
        spec = c.native.model_record({"path": root, "shards": {path.name: sha(path)}, "parameters": n})
        if spec["metadata"]["tokenizer.json"] != plan["source"]["metadata"]["tokenizer.json"]:
            raise ValueError("The independent export changed the tokenizer")
        models[role] = spec | {"changed_qk_tensors": sorted(projected), "native_cpu_reload": True}
        print(role, n, spec["shards"], flush=True)
    receipt = {"protocol_sha256": sha(c.LOCK), "selection_protocol_sha256": sha(SELECTION_LOCK),
               "exchanges_sha256": sha(c.MASKS), "models": models, "same_parameter_count": True,
               "complete_output_head_unchanged": True, "same_layer_head_quota": True}
    write_json(RECEIPT, receipt)
    print(RECEIPT, sha(RECEIPT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    plan = c.freeze()
    torch.set_num_threads(4)
    torch.cuda.set_device(args.gpu)
    torch.backends.cuda.matmul.allow_tf32 = False
    lease_path = c.native.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
    with (WORK / "export.lease").open("a") as guard, lease_path.open("a") as lease:
        fcntl.flock(guard, fcntl.LOCK_EX)
        fcntl.flock(lease, fcntl.LOCK_EX)
        settings = freeze(plan)
        cfg = c.READ(Path(plan["source"]["path"]) / "config.json")
        if c.MASKS.exists():
            proof = c.READ(c.MASKS)
            verify(SELECTION_LOCK, proof["selection_protocol_sha256"])
            chosen = proof["exchanges"]
        else:
            chosen = select(plan, settings, cfg, torch.device(f"cuda:{args.gpu}"))
        if RECEIPT.exists():
            verify(c.MASKS, c.READ(RECEIPT)["exchanges_sha256"])
        else:
            export(plan, cfg, chosen, args.gpu)
