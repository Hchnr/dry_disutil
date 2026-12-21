"""Fit BF16 Q/K rotations to actual teacher attention probability mixtures."""

import argparse
import math
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.olmo_decode import Decoder, apply_rotary_pos_emb, decoder_layer_rope
from scripts import eval_olmo3_think_complementarity as base
from scripts import olmo3_head_orthogonal_qk_fusion as geometric
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_coupled_ov_fusion import Checkpoint, read

REPORT = geometric.REPORT.parent.parent / "masked_probability_qk"
WORK = geometric.WORK.parent.parent / "masked_probability_qk"
LOCK = REPORT / "protocol.json"
ROLES = ("native", "reverse")
BRANCHES = ("q", "k")
STEPS = 10
CONTEXT = 128

PROMPTS = {
    "calibration": {
        "math": (
            "A small bakery has trays of six rolls. Four trays reach the counter and five rolls are sold. Organize the information by distinguishing complete trays, the number of rolls brought out, and the number remaining.",
            "On a bus route the first stop is at the library and the last stop is at the park. The clock readings at the two stops are 9:17 and 9:52. A student is making a time line to explain how to compare the readings across a partly completed hour.",
            "Draw an imaginary rectangular picture with four labelled sides. A frame adds the same two-centimeter border on each side. Explain how the outer dimensions relate to the original dimensions before doing any calculation about area.",
            "A set of marbles is grouped by color. The green group is twice as large as the blue group and the yellow group is one smaller than the blue group. Write a clear relationship between the three group sizes and their combined size.",
            "A classroom attendance chart has one row for each day and a column for each table. Monday has entries 4, 5, and 6, and Tuesday has entries 7, 3, and 8. Think about the difference between comparing whole days and comparing a single table.",
            "Suppose a rope is marked into seven equal lengths. A marker is placed after the second piece and another marker after the fifth piece. Explain how to express the distance between the markers as a fraction of the whole rope.",
        ),
        "code": (
            "In a community cookbook each recipe has a title and a sequence of ingredient labels. Describe a short Python routine that records the first place a label occurs while continuing to scan the rest of the recipes. Consider what its return values look like for repeated labels.",
            "A warehouse keeps an ordered list of incoming box masses. A Python function will return a new list where each entry is the difference between consecutive input values. Outline how empty and one-entry inputs should be represented, and how ordinary equal masses are handled.",
            "Write down the structure of a Python loop that visits the rows and columns of a rectangular chart. The task is to tally marked cells per row and report those tallies from top to bottom. Explain which counters belong inside and outside the two loops.",
            "A music playlist stores song lengths in integer seconds. Think about writing a Python function which walks the list until a running total first reaches a chosen time. It should report the position, including if there are no songs or the input ends before the time is reached.",
            "A text editor maintains several lines of an ordinary poem. Describe Python steps for keeping only lines that have a given opening string, retaining their order, and determining the total number of characters in the retained lines.",
            "A train schedule is a list of records with station names and arrival times. Consider how Python should keep the earliest record for each station before producing a list ordered by name. Explain which dictionary entries would be replaced as the list is scanned.",
        ),
    },
    "monitor": {
        "math": (
            "A small choir stands in three rows. The middle row has two fewer singers than the back row, and the front row has one fewer than the middle row. Represent the row sizes in terms of one quantity and relate them to the size of the choir.",
            "Imagine a simple map where equal spaces on a square grid represent equal distances. Two children walk between the same buildings, one taking horizontal steps first and the other taking vertical steps first. Describe how to compare their path lengths.",
            "A four-sided spinner has three blue regions of equal size and one white region of that same size. A class wants to compare spinning once with spinning twice. Distinguish the possible single-spin results from the ordered pairs of results.",
            "A mural is divided into several congruent triangular pieces. Five pieces receive yellow paint and three receive purple paint. Explain why equal triangle area matters when expressing the painted sections as fractions of the mural.",
            "A jar is filled by pouring from two cups that hold different amounts of water. The first cup is filled three times and the second is filled twice. Set up an addition expression in terms of the capacity of each cup.",
            "An apprentice records the temperature in a garden in the morning, at noon, and at night. The noon figure is higher than the morning figure and the evening figure lies in between. Describe a signed difference that compares two readings.",
        ),
        "code": (
            "Each sheet in a set of garden notes contains a list of flower names. Sketch how to report the names that appear in all sheets. Pay attention to repeated words on one sheet and decide how to represent an empty combined result.",
            "A Python task is to arrange workshop appointment intervals in increasing order of ending times. Describe what to do when two appointments end together, and how to determine whether a later appointment can begin exactly when an earlier one finishes.",
            "An array records levels on a series of shelves. Outline a function which marks each entry that is larger than its immediate neighbors. Define the treatment of endpoints and of adjacent entries with equal levels before writing the loop.",
            "A collector has two independently sorted lists of ordinary postcards by year. Think through a Python implementation for walking both lists once to build one sorted list, including what happens if one list has already been exhausted.",
            "A rectangular rug pattern is represented by nested Python lists. Describe a function to construct the transposed pattern as a new object. Explain how row and column indices in the result depend on the original height and width.",
            "A community directory stores team names alongside groups of participants. Discuss how a short Python function can list the teams with the second largest number of distinct participants, handling ties and handling fewer than two distinct sizes.",
        ),
    },
}


def freeze():
    if LOCK.is_file():
        record = read(LOCK)
        for path, digest in record["pins"].items():
            verify(path, digest)
        return record
    old = read(geometric.LOCK)
    geo_receipt = geometric.REPORT / "head_aligned_model_receipt.json"
    sources = old["sources"] | {"geometric": read(geo_receipt)["model"]}
    paths = [Path(__file__), geometric.LOCK, geo_receipt, Path("src/drydistill/olmo_decode.py"),
             Path(geometric.__file__), Path("src/drydistill/olmo_rope.py")]
    tokenizers = {}
    for role, model in sources.items():
        root = Path(model["path"])
        paths.extend((root / "config.json", root / "tokenizer.json"))
        tokenizers[role] = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = {}
    for cohort, domains in PROMPTS.items():
        rows[cohort] = []
        for domain, texts in domains.items():
            for text in texts:
                ids = tokenizers["mixed"].encode(text, add_special_tokens=False).ids
                if len(ids) > CONTEXT or any(t.encode(text, add_special_tokens=False).ids != ids for t in tokenizers.values()):
                    raise ValueError("Prompt coordinates disagree or exceed the native context")
                rows[cohort].append({"domain": domain, "prompt": text, "input_ids": ids})
    if len({tuple(q["input_ids"]) for r in rows.values() for q in r}) != sum(map(len, rows.values())):
        raise ValueError("Repeated calibration or monitor prefix")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    protocol = {"pins": {str(f): sha(f) for f in paths}, "models": sources, "rows": rows,
                "parameters": old["parameters"], "alpha": old["alpha"], "layers": old["layers"],
                "context": CONTEXT, "dose_bisection_steps": STEPS,
                "target": "At each native causal query, lerp actual full-softmax anchor and Think probabilities "
                          "at 0.75 Think. Each teacher runs its own BF16 residual stream on the same token IDs.",
                "fit": "A single full-head skew direction per Q/K projection minimizes local tokenwise mixture "
                       "cross entropy on calibration. Native gain, RoPE and mask are applied before the softmax. "
                       "Use the weight-Gram Sylvester metric and Cayley retraction. Match each branch/head's "
                       "physical squared dose to previous head-aligned weights; the opposite skew is independently "
                       "radius-matched to the same physical target. Both artifacts are ordinary nearest BF16.",
                "monitor": "Disjoint prefixes. Neither probabilities nor downstream scores enter key selection or radii. "
                           "Measure fixed-input student error and full-native own-stream error after weights are fixed."}
    write_json(LOCK, protocol)
    return protocol


def native_logprob(q, k, phase, scaling):
    q, k = apply_rotary_pos_emb(q, k, *phase, unsqueeze_dim=2)
    logits = (q.float().transpose(1, 2) @ k.float().transpose(1, 2).mT) * scaling
    mask = torch.ones(logits.shape[-2:], dtype=torch.bool, device=logits.device).tril()
    return logits.masked_fill(~mask, -torch.inf).log_softmax(dim=-1), mask


@torch.inference_mode()
def capture(role, device, monitor_only=False, receipt=None):
    protocol = freeze()
    if receipt:
        if role not in ROLES:
            raise ValueError("Extra artifact is not a fitted arm")
        model_spec = read(receipt)["model"]
    else:
        model_spec = protocol["models"][role]
    root = Path(model_spec["path"])
    for part, digest in model_spec["shards"].items():
        verify(root / part, digest)
    model = base.common.load_model(root, device)
    if sum(a.numel() for a in model.parameters()) != protocol["parameters"]:
        raise ValueError("Wrong physical model size")
    own = WORK / "captures" / role
    own.mkdir(exist_ok=True, parents=True)
    cohorts = ("monitor",) if monitor_only else tuple(protocol["rows"])
    data = {}
    with ExitStack() as stack, decoder_layer_rope():
        decoder = Decoder(model, batch=max(len(protocol["rows"][s]) for s in cohorts), context=CONTEXT, graph=False)
        scope = {}
        pending = {}
        for i, layer in enumerate(model.model.layers):
            att = layer.self_attn
            rotary = decoder.local_rope if decoder.local_rope is not None and att.attention_type == "sliding_attention" else decoder.rope
            phase = tuple(x.detach() for x in rotary)
            scaling = att.scaling

            def q_hook(_module, _args, out, index=i):
                pending[index] = out.view(*out.shape[:2], 32, 128)

            def k_hook(_module, _args, out, index=i, rope=phase, scale=scaling):
                q = pending.pop(index)
                n = q.shape[1]
                k = out.view_as(q)
                slice_rope = tuple(x[:, :n] for x in rope)
                logp, _ = native_logprob(q, k, slice_rope, scale)
                data[index][scope["split"] + "_probability"] = logp.exp().cpu()
                if role == "mixed":
                    data[index][scope["split"] + "_cos"] = slice_rope[0].cpu().contiguous()
                    data[index][scope["split"] + "_sin"] = slice_rope[1].cpu().contiguous()

            def x_hook(_module, args, index=i):
                data[index][scope["split"] + "_input"] = args[0].cpu().contiguous()

            stack.callback(att.q_norm.register_forward_hook(q_hook).remove)
            stack.callback(att.k_norm.register_forward_hook(k_hook).remove)
            if role == "mixed":
                stack.callback(att.q_proj.register_forward_pre_hook(x_hook).remove)
            data[i] = {}
        for split in cohorts:
            seq = [q["input_ids"] for q in protocol["rows"][split]]
            scope["split"] = split
            decoder.prefill(seq, list(range(len(seq))))
    for i, tensors in data.items():
        save_file(tensors, own / f"layer_{i:02d}.safetensors", metadata={"format": "pt"})
    write_json(own / "receipt.json", {"protocol_sha256": sha(LOCK), "model": model_spec, "cohorts": list(cohorts),
                                     "files": {f.name: sha(f) for f in sorted(own.glob("*.safetensors"))}})
    print("captured", role, cohorts, flush=True)


def dose(proposal, physical):
    return (proposal.float() - physical.float()).square().sum(dim=(-2, -1), dtype=torch.float64)


def metric_skew(weight, raw, gradient, radius):
    """Steepest descent for the actual weight-displacement metric."""
    cross = gradient.double().mT @ raw.double()
    skew_gradient = (cross - cross.mT) / 2
    gram = weight.double() @ weight.double().mT
    eig, basis = torch.linalg.eigh(gram)
    denom = (eig[:, :, None] + eig[:, None, :]).clamp_min(1e-12)
    direction = -basis @ ((basis.mT @ skew_gradient @ basis) / denom) @ basis.mT
    direction = (direction - direction.mT) / 2
    norm = (direction @ weight.double()).square().sum(dim=(-2, -1)).clamp_min(1e-30)
    return direction * (radius / norm).sqrt()[:, None, None]


def rotate_to_dose(weight, direction, radius):
    """Nearest-dose BF16 rotation, preserving the continuous projection form."""
    eye = torch.eye(weight.shape[-2], device=weight.device, dtype=torch.float64)
    plain = weight.bfloat16()
    selected = plain
    best = radius.clone()
    best_t = torch.zeros_like(radius)
    low = torch.zeros_like(radius)
    high = torch.full_like(radius, 4.)
    for _ in range(STEPS):
        factor = (low + high) / 2
        transform = geometric.cayley(direction, factor[:, None, None])
        physical = (transform.float() @ weight.float()).bfloat16()
        actual = dose(physical, plain)
        better = (actual - radius).abs() < best
        best = torch.where(better, (actual - radius).abs(), best)
        best_t = torch.where(better, factor, best_t)
        selected = torch.where(better[:, None, None], physical, selected)
        low = torch.where(actual < radius, factor, low)
        high = torch.where(actual >= radius, factor, high)
    accepted = geometric.cayley(direction, best_t[:, None, None])
    return selected, dose(selected, plain), float((accepted @ accepted.mT - eye).abs().max())


def projected_query(raw, gain, eps):
    scale = torch.rsqrt(raw.square().mean(dim=-1, keepdim=True) + eps)
    narrowed = (raw * scale * gain).bfloat16()
    return narrowed.view(*raw.shape[:2], 32, 128), scale[..., 0].reciprocal()


def kl_arrays(logp, mask, target, query):
    terms = target * (target.clamp_min(1e-30).log() - torch.where(mask, logp, 0.))
    return (terms.sum(dim=-1) * query[:, None, :]).sum(dim=(1, 2), dtype=torch.float64)


def queries(rows, width, device):
    length = torch.tensor([len(q["input_ids"]) for q in rows], device=device)
    return torch.arange(width, device=device)[None, :] < length[:, None]


def capture_layer(i, records, roles, device):
    loaded = {}
    for role in roles:
        home, receipt = records[role]
        file = home / f"layer_{i:02d}.safetensors"
        verify(file, receipt["files"][file.name])
        loaded[role] = load_file(file, device=str(device))
    return loaded


def capture_records(roles):
    records = {}
    for role in roles:
        home = WORK / "captures" / role
        receipt = read(home / "receipt.json")
        verify(LOCK, receipt["protocol_sha256"])
        records[role] = home, receipt
    return records


def target_probability(data, split, alpha):
    key = split + "_probability"
    return torch.lerp(data["anchor"][key], data["think"][key], alpha)


def fit_layer(layer, base_weights, geo_weights, gains, data, protocol, eps):
    x = data["mixed"]["calibration_input"]
    phase = tuple(data["mixed"][f"calibration_{f}"] for f in ("cos", "sin"))
    raw = [F.linear(x, w.reshape(4096, -1)).float().detach().requires_grad_(True) for w in base_weights]
    q, k = (projected_query(v, g, eps)[0] for v, g in zip(raw, gains, strict=True))
    logp, mask = native_logprob(q, k, phase, 1 / math.sqrt(128))
    target = target_probability(data, "calibration", protocol["alpha"])
    keep = queries(protocol["rows"]["calibration"], x.shape[1], x.device)
    loss = kl_arrays(logp, mask, target, keep).sum()
    gradients = torch.autograd.grad(loss, raw)
    directions = {}
    radii = {}
    for i, key in enumerate(BRANCHES):
        raw_head, grad_head = (a.detach().flatten(0, 1).reshape(-1, 32, 128).transpose(0, 1)
                               for a in (raw[i], gradients[i]))
        radii[key] = dose(geo_weights[i], base_weights[i])
        directions[key] = metric_skew(base_weights[i], raw_head, grad_head, radii[key])
    changes, doses, orthogonal = {}, {}, {}
    with torch.no_grad():
        for method, sign in (("native", 1), ("reverse", -1)):
            out = [rotate_to_dose(w, directions[k] * sign, radii[k]) for k, w in zip(BRANCHES, base_weights, strict=True)]
            changes[method] = tuple(o[0] for o in out)
            doses[method] = {k: v[1].tolist() for k, v in zip(BRANCHES, out, strict=True)}
            orthogonal[method] = max(o[2] for o in out)
    metrics = {"layer": layer, "fit_start_kl_sum": loss.item(), "dose_target": {k: v.tolist() for k, v in radii.items()},
               "physical_dose": doses, "max_continuous_orthogonality_error": orthogonal}
    return changes, metrics


@torch.inference_mode()
def measure_layer(weights, gains, data, protocol, eps, split):
    x = data["mixed"][split + "_input"]
    target = target_probability(data, split, protocol["alpha"])
    keep = queries(protocol["rows"][split], x.shape[1], x.device)
    phase = tuple(data["mixed"][f"{split}_{f}"] for f in ("cos", "sin"))
    outcomes, norms = {}, {}
    for role, matrices in weights.items():
        q, k = (projected_query(F.linear(x, w.reshape(4096, -1)).float(), gain, eps)
                for w, gain in zip(matrices, gains, strict=True))
        logp, mask = native_logprob(q[0], k[0], phase, 1 / math.sqrt(128))
        norms[role] = (q[1], k[1])
        outcomes[role] = {"per_prompt_kl_sum": kl_arrays(logp, mask, target, keep).tolist(),
                          "q_max_rms_drift": float((q[1] / norms["mixed"][0] - 1).abs()[keep].max()),
                          "k_max_rms_drift": float((k[1] / norms["mixed"][1] - 1).abs()[keep].max())}
    return outcomes


def write_models(parent, updates, protocol):
    roots = {role: WORK / role for role in ROLES}
    model_spec = protocol["models"]["mixed"]
    for root in roots.values():
        root.mkdir(exist_ok=True)
        for f in Path(model_spec["path"]).iterdir():
            if f.is_file() and f.suffix != ".safetensors":
                shutil.copy2(f, root / f.name)
    shards = {role: {} for role in ROLES}
    changed = {role: [] for role in ROLES}
    for part in sorted(parent.files):
        rows = {key: parent.tensor(key) for key, section in parent.index.items() if section == part}
        for r, path in roots.items():
            values = rows | {k: updates[r][k] for k in rows if k in updates[r]}
            dest = path / part
            temp = dest.with_suffix(".creating")
            save_file(values, str(temp), metadata={"format": "pt"})
            with safe_open(temp, framework="pt", device="cpu") as stored:
                if set(stored.keys()) != set(rows):
                    raise ValueError("Unexpected physical tensor inventory")
                for key, plain in rows.items():
                    a = stored.get_tensor(key)
                    if a.dtype != torch.bfloat16 or a.shape != plain.shape or not torch.equal(a, values[key]):
                        raise ValueError(f"Physical tensor did not match the prepared artifact: {r}/{key}")
                    if not torch.equal(a.view(torch.int16), plain.view(torch.int16)):
                        changed[r].append(key)
            temp.replace(dest)
            shards[r][part] = sha(dest)
    params = sum(parent.tensor(key).numel() for key in parent.index)
    if params != protocol["parameters"]:
        raise ValueError("Parameter count differs from the stock parent")
    for r, path in roots.items():
        if set(changed[r]) - set(updates[r]):
            raise ValueError("Non-QK weights changed")
        write_json(REPORT / f"{r}.json", {"protocol_sha256": sha(LOCK), "parameters": params,
                                         "model": {"path": str(path), "shards": shards[r]},
                                         "modified_keys": sorted(changed[r]),
                                         "exact_other_tensors": len(parent.index) - len(changed[r])})


def train(device):
    protocol = freeze()
    torch.set_float32_matmul_precision("highest")
    records = capture_records(("mixed", "anchor", "think"))
    eps = read(Path(protocol["models"]["mixed"]["path"]) / "config.json")["rms_norm_eps"]
    metrics = []
    updates = {role: {} for role in ROLES}
    with ExitStack() as stack:
        parent = Checkpoint(stack, protocol["models"]["mixed"])
        geo = Checkpoint(stack, protocol["models"]["geometric"])
        for i in protocol["layers"]:
            keys = geometric.plane.names(i)
            weights = {r: tuple(c.tensor(pair[0]).to(device).reshape(32, 128, 4096) for pair in keys)
                       for r, c in (("mixed", parent), ("geometric", geo))}
            gains = tuple(parent.tensor(pair[1]).to(device).float() for pair in keys)
            data = capture_layer(i, records, records, device)
            changes, record = fit_layer(i, weights["mixed"], weights["geometric"], gains, data, protocol, eps)
            for r in ROLES:
                updates[r].update({k[0]: t.reshape(4096, 4096).cpu().contiguous()
                                   for k, t in zip(keys, changes[r], strict=True)})
            metrics.append(record | {"calibration": measure_layer(weights | changes, gains, data, protocol, eps,
                                                                   "calibration")})
            print(i, {r: round(sum(v["per_prompt_kl_sum"]), 5) for r, v in metrics[-1]["calibration"].items()},
                  flush=True)
        write_models(parent, updates, protocol)
    write_json(REPORT / "fit_results.json", {"protocol_sha256": sha(LOCK), "layers": metrics})


def own_stream(device):
    protocol = freeze()
    roles = ("mixed", "geometric", *ROLES)
    records = capture_records(("anchor", "think", *roles))
    physical = protocol["models"] | {r: read(REPORT / f"{r}.json")["model"] for r in ROLES}
    eps = read(Path(physical["mixed"]["path"]) / "config.json")["rms_norm_eps"]
    outcomes, fixed = [], []
    with ExitStack() as stack:
        checkpoints = {r: Checkpoint(stack, physical[r]) for r in roles}
        for i in protocol["layers"]:
            data = capture_layer(i, records, records, device)
            target = target_probability(data, "monitor", protocol["alpha"])
            n = target.shape[-1]
            keep = queries(protocol["rows"]["monitor"], n, device)
            mask = torch.ones(n, n, dtype=torch.bool, device=device).tril()
            row = {r: kl_arrays(data[r]["monitor_probability"].clamp_min(1e-38).log(), mask, target, keep).tolist()
                   for r in roles}
            outcomes.append({"layer": i, "kl_sum_by_prompt": row})
            keys = geometric.plane.names(i)
            gains = tuple(checkpoints["mixed"].tensor(k[1]).to(device).float() for k in keys)
            weights = {r: tuple(m.tensor(k[0]).to(device) for k in keys) for r, m in checkpoints.items()}
            fixed.append({"layer": i, "monitor": measure_layer(weights, gains, data, protocol, eps, "monitor")})
    write_json(REPORT / "monitor_results.json", {"protocol_sha256": sha(LOCK), "own_stream": outcomes,
                                                 "fixed_input": fixed})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "capture", "train", "own-stream"))
    parser.add_argument("--role", choices=("mixed", "anchor", "think", "geometric", *ROLES))
    parser.add_argument("--monitor-only", action="store_true")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        print({s: len(q) for s, q in freeze()["rows"].items()}, sha(LOCK))
    elif args.action == "capture":
        capture(args.role, args.device, args.monitor_only, args.receipt)
    elif args.action == "train":
        train(args.device)
    else:
        own_stream(args.device)
