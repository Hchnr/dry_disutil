"""Build and compare a zero-data BF16 rounding rule for OLMo Q/K gain pairs."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill import rope_gain_merge as merge
from drydistill.fusion_export import Weights
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import eval_olmo3_causal_late_margin as panel
from scripts import olmo3_rope_rms_preserving_fusion as writer
from scripts import tf_opd_code31_reference as reference
from scripts.ifeval_run import sha, verify, write_json

REPORT = reference.REPORT.parent / "olmo31_joint_gain_rounding"
WORK = reference.CACHE.parent / "olmo31_joint_gain_rounding"
LOCK = REPORT / "protocol.json"
CALCULATION = REPORT / "construction.json"
MODELS = ("half", "joint", "shuffle", "code", "math31")
ROLES = ("joint", "shuffle")
INPUTS = ("code", "math31", "half")
READ = panel.probe.fit_read
RANDOM_SEED = 693413885


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    data = panel.get_panel()
    cases = READ(panel.CASES)
    teacher = reference.verified_plan()
    half = reference.role_folder("half")
    sources = {role: {"path": str(reference.TEACHERS[role]), "shards": teacher["weights"][role]}
               for role in ("code", "math31")}
    half_receipt = READ(reference.receipt("half"))
    sources["half"] = {"path": str(half), "shards": half_receipt["shards"]}
    layouts = [Weights(x["path"]) for x in sources.values()]
    invariant = ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads",
                 "num_key_value_heads", "head_dim", "layer_types", "rope_parameters", "rms_norm_eps")
    for setting in invariant:
        settings = [w.cfg.get(setting) for w in layouts]
        if any(s != settings[0] for s in settings):
            raise ValueError(f"Projection comparison needs a shared {setting}")
    if any(w.keys != layouts[0].keys for w in layouts):
        raise ValueError("Missing or different parameter coordinates")
    for role, source in sources.items():
        path = Path(source["path"])
        if set(source["shards"]) != set(Weights(path).mapping.values()):
            raise ValueError(f"{role} receipt does not cover all physical shards")
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"]
               for rows in cases.values() for q in rows):
            raise ValueError(f"{role} disagrees with the sealed ordinary prompt IDs")
        if any(tok.id_to_token(i) is None for i in data["stops"]):
            raise ValueError(f"{role} lacks one of the frozen EOS IDs")
    max_prompt = 64 * ((max(len(row["input_ids"]) for domain in cases.values() for row in domain) + 63) // 64)
    files = [
        Path(__file__), Path("src/drydistill/rope_gain_merge.py"), Path(writer.__file__),
        Path("src/drydistill/olmo_fixed_shape_decode.py"), Path(panel.__file__), panel.LOCK,
        panel.CASES, panel.REVIEW, reference.PLAN, reference.receipt("half"),
    ]
    for root in (Path(source["path"]) for source in sources.values()):
        files.extend(root / f for f in ("config.json", "tokenizer.json", "model.safetensors.index.json"))
    result = {
        "pins": {str(p): sha(p) for p in files}, "models": sources,
        "parameters": panel.BASE.PARAMETERS, "heads": layouts[0].cfg["num_attention_heads"],
        "layers": layouts[0].cfg["num_hidden_layers"],
        "fixed_shape": {"physical_batch": 8, "prompt_bucket": 64, "max_prompt": max_prompt},
        "batch": 8, "caps": data["caps"], "stops": data["stops"],
        "seed": RANDOM_SEED, "draws": data["draws"],
        "construction": "Keep the standard full BF16 parameter midpoint fixed except Q/K RMS gains. "
                        "At exact BF16 midpoint ties enforce equal scalar rounding error. Among all at most "
                        "16 combinations per rotary plane, minimize a zero-data Frobenius objective to "
                        "the mean full teacher Q/K phase operators. Use separate cosine and sine terms and "
                        "the RMS under unit input covariance as a fixed per-projection normalizer.",
        "control": "Within each layer and projection, shuffle selections by identical signed ULP step, "
                   "whether the Code-side gain is unique in its vector, and coordinate half. Every candidate "
                   "has the same scalar midpoint rounding errors and BF16 displacement from the midpoint.",
        "evaluation": "Reuse the already sealed collateral 60 arithmetic and ordinary program cases, "
                      "with no examples entering this weight-only map. All five physical arms are compared "
                      "under identical prompts and fixed numerical geometry. This is a secondary panel "
                      "with previously reported scores for a different model family pairing.",
    }
    if layouts[0].cfg["num_key_value_heads"] != result["heads"]:
        raise ValueError("The current operator derivation uses full matched Q/K heads")
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if LOCK.exists():
            if READ(LOCK) != result:
                raise ValueError("Workers constructed different experimental protocols")
        else:
            write_json(LOCK, result)
    return result


def rare_gains(values):
    _, inverse, counts = torch.unique(values.view(torch.int16), return_inverse=True, return_counts=True)
    return counts[inverse] == 1


def shuffle_equal_dose(midpoint, neighbor, selected, rare, rng):
    result = midpoint.clone()
    steps = (neighbor.double() - midpoint.double()).cpu().numpy()
    mask = selected.ne(midpoint).cpu().numpy()
    for position in range(midpoint.shape[1]):
        values = steps[:, position]
        flags = rare[:, position].cpu().numpy()
        for step in np.unique(values[mask[:, position]]):
            for rare_group in (False, True):
                pool = np.flatnonzero((values == step) & (flags == rare_group))
                count = int(mask[pool, position].sum())
                if count:
                    chosen = rng.choice(pool, count, replace=False)
                    result[chosen, position] = neighbor[chosen, position]
    return result


def solve_layer(checkpoints, layer, heads, device, rng):
    path = f"model.layers.{layer}.self_attn."
    gains = tuple(path + f"{branch}_norm.weight" for branch in ("q", "k"))
    weights = tuple(path + f"{branch}_proj.weight" for branch in ("q", "k"))
    teacher0, teacher1, half = [
        merge.paired_gains(*(m.tensor(key).to(device) for key in gains), heads)
        for m in checkpoints
    ]
    neighbor, tied = merge.tie_alternatives(teacher0, teacher1, half)
    rare = merge.paired_gains(*(rare_gains(checkpoints[0].tensor(key)).to(device) for key in gains), heads)
    selected = half.clone()
    active = tied.any(dim=1)
    values = {"half": 0., "joint": 0., "shuffle": 0.}
    if active.any():
        rows = [
            tuple(merge.paired_rows(source.tensor(key).to(device), heads)[active] for key in weights)
            for source in checkpoints
        ]
        metric, gradient, error = merge.objective(
            half[active], (teacher0[active], teacher1[active]), rows[2], tuple(rows[:2])
        )
        selected[active] = merge.select_ties(half[active], neighbor[active], metric, gradient)
    randomized = shuffle_equal_dose(half, neighbor, selected, rare, rng)
    if active.any():
        values["half"] = float(error.sum())
        for role, words in (("joint", selected), ("shuffle", randomized)):
            delta = merge.loss_change(words[active], half[active], metric, gradient)
            values[role] = float((error + delta).clamp_min(0).sum())
    counts = {}
    target = (teacher0.double() + teacher1.double()) * .5
    target_error = (half.double() - target).abs()
    for role, words in (("joint", selected), ("shuffle", randomized)):
        if not torch.equal((words.double() - target).abs(), target_error):
            raise ValueError(f"{role}: a moved BF16 gain was not equidistant")
        change = words.double() - half.double()
        counts[role] = {
            "coordinates": int(change.ne(0).sum()),
            "rare_coordinates": int((change.ne(0) & rare).sum()),
            "squared_displacement": float(change.square().sum()),
        }
    if (
        counts["joint"]["coordinates"] != counts["shuffle"]["coordinates"]
        or counts["joint"]["rare_coordinates"] != counts["shuffle"]["rare_coordinates"]
        or not np.isclose(counts["joint"]["squared_displacement"],
                          counts["shuffle"]["squared_displacement"], rtol=1e-12, atol=1e-30)
        or values["joint"] > values["half"] + 1e-12 * max(values["half"], 1)
    ):
        raise ValueError("The rounding objective or matched control failed")
    stats = {
        "layer": layer, "tied_coordinates": int(tied.sum()), "active_planes": int(active.sum()),
        "coordinate_overlap": int((selected.ne(half) & randomized.ne(half)).sum()),
        "phase_error_on_active_planes": values, "controls": counts,
    }
    physical = {role: dict(zip(gains, (t.contiguous().cpu() for t in merge.unpack_gains(words, heads)), strict=True))
                for role, words in (("joint", selected), ("shuffle", randomized))}
    return physical, stats


@torch.inference_mode()
def construct(plan, device):
    if CALCULATION.exists():
        verify(LOCK, READ(CALCULATION)["protocol_sha256"])
        return
    for source in plan["models"].values():
        for f, digest in source["shards"].items():
            verify(Path(source["path"]) / f, digest)
    records = []
    arrays = {role: {} for role in ROLES}
    rng = np.random.default_rng(RANDOM_SEED)
    with ExitStack() as stack:
        checkpoints = tuple(writer.source.reference.Checkpoint(stack, plan["models"][r]) for r in INPUTS)
        for layer in range(plan["layers"]):
            physical, layer_record = solve_layer(checkpoints, layer, plan["heads"], device, rng)
            records.append(layer_record)
            for role, selected in physical.items():
                arrays[role].update(selected)
            print("layer", layer, layer_record["active_planes"],
                  layer_record["phase_error_on_active_planes"], flush=True)
        root = Path(plan["models"]["half"]["path"])
        with patch.object(writer, "WORK", WORK):
            models = {r: writer.write_model(checkpoints[-1], arrays[r], root, r, plan["parameters"]) for r in ROLES}
    write_json(CALCULATION, {
        "protocol_sha256": sha(LOCK), "models": models, "layers": records,
        "phase_error_on_active_planes": {role: sum(x["phase_error_on_active_planes"][role] for x in records)
                                         for role in ("half", *ROLES)},
        "changed_coordinates": sum(x["controls"]["joint"]["coordinates"] for x in records),
        "overlap": sum(x["coordinate_overlap"] for x in records),
    })


def receipt_path(role, domain):
    return REPORT / f"{role}_{domain}_completion.json"


@torch.inference_mode()
def generate(plan, role, device):
    spec = plan["models"].get(role)
    if spec is None:
        built = READ(CALCULATION)
        verify(LOCK, built["protocol_sha256"])
        spec = built["models"][role]
    root = Path(spec["path"])
    for leaf, expected in spec["shards"].items():
        verify(root / leaf, expected)
    net = panel.BASE.common.load_model(root, device)
    if sum(t.numel() for t in net.parameters()) != plan["parameters"]:
        raise ValueError("Evaluation requires the same parameter count as the two full teachers")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    cases = READ(panel.CASES)
    route = partial(FixedShapeDecoder, **plan["fixed_shape"])
    for domain, questions in cases.items():
        receipt = receipt_path(role, domain)
        file = WORK / f"{role}_{domain}.json"
        if receipt.exists():
            p = READ(receipt)
            verify(LOCK, p["protocol_sha256"])
            verify(file, p["raw_sha256"])
            continue
        start = monotonic()
        with patch.object(panel.BASE, "Decoder", route):
            output = panel.BASE.generate(net, tokenizer, plan | {"rows": cases}, role, domain, "shared")
        if sorted(row["id"] for row in output) != sorted(row["id"] for row in questions):
            raise ValueError("Frozen evaluation case mismatch")
        panel.probe.safety.reserved.write_private(file, {"rows": output})
        write_json(receipt, {"protocol_sha256": sha(LOCK), "raw_path": str(file), "raw_sha256": sha(file),
                             "model": spec, "n": len(output), "wall_seconds": monotonic() - start})
        print(role, domain, sum(row["strict"] for row in output), sum(row["correct"] for row in output), flush=True)


def summarize(plan):
    cases = READ(panel.CASES)
    rng = np.random.default_rng(plan["seed"])
    point, samples, details = {}, {}, {}
    for d, questions in cases.items():
        ids = [q["id"] for q in questions]
        draws = rng.integers(0, len(ids), (plan["draws"], len(ids)))
        details[d] = {}
        for role in MODELS:
            p = READ(receipt_path(role, d))
            verify(LOCK, p["protocol_sha256"])
            verify(Path(p["raw_path"]), p["raw_sha256"])
            rows = {row["id"]: row for row in READ(p["raw_path"])["rows"]}
            if set(rows) != set(ids):
                raise ValueError("Non-identical paired item inventory")
            values = np.array([rows[k]["strict"] for k in ids], dtype=int)
            point[role] = point.get(role, 0.) + values.mean() / 2
            samples[role] = samples.get(role, 0.) + values[draws].mean(1) / 2
            details[d][role] = {"strict": int(values.sum()), "n": len(ids),
                                "raw": sum(row["correct"] for row in rows.values()),
                                "eos": sum(row["finish"] == "eos" for row in rows.values())}
    teacher = ("code", "math31")
    point["best_teacher"] = max(point[r] for r in teacher)
    samples["best_teacher"] = np.maximum(*(samples[r] for r in teacher))
    paired = {
        f"{arm}_minus_{ref}": {"point_pp": float(100 * (point[arm] - point[ref])),
                               "ci95_pp": (100 * np.quantile(samples[arm] - samples[ref], [.025, .975])).tolist()}
        for arm in (*ROLES, "half") for ref in ("half", "shuffle", "best_teacher") if arm != ref
    }
    result = {"protocol_sha256": sha(LOCK), "domains": details, "macro": point, "paired": paired}
    write_json(REPORT / "results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "stats", *MODELS))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    plan = freeze()
    if args.action == "stats":
        summarize(plan)
    elif args.action != "freeze":
        with (WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            if args.action == "construct":
                construct(plan, device)
            else:
                generate(plan, args.action, device)
