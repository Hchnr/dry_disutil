"""Measure matched BF16 midpoint choices in four OLMo3.1 FFN down projections."""

import argparse
import fcntl
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill import bf16_midpoint_rounding as rounding
from drydistill.olmo_decode import Decoder, decoder_layer_rope, olmo_layer_rope
from scripts import olmo31_joint_gain_rounding as controls
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

REPORT = controls.REPORT.parent / "olmo31_ffn_tie_rounding"
WORK = controls.WORK.parent / REPORT.name
LOCK = REPORT / "protocol.json"
BUILD = REPORT / "construction.json"
TRAIN = Path("data/eval/wiki_train.jsonl")
VALID = Path("data/eval/wiki_validation.jsonl")
READ = controls.READ
LAYERS = (7, 15, 23, 31)
WIDTH = 64
SEED = 73182003
SOURCES = ("half", "code", "math31")
CANDIDATES = ("coordinated", "matched_shuffle")


def stable(label):
    return hashlib.sha256(f"down-midpoint-neighbors-v1/{label}".encode()).digest()


def text_documents(path, tokenizer, count):
    with path.open() as handle:
        rows = sorted((json.loads(line) for line in handle), key=lambda row: stable(row["id"]))
    documents = []
    for row in rows:
        ids = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if len(ids) >= WIDTH:
            documents.append({"id": row["id"], "ids": ids[:WIDTH]})
        if len(documents) == count:
            return documents
    raise ValueError(f"Insufficient disjoint documents in {path}")


def freeze():
    base = controls.freeze()
    if LOCK.exists():
        plan = READ(LOCK)
        for path, digest in plan["pins"].items():
            verify(Path(path), digest)
        return plan
    tokenizer = Tokenizer.from_file(str(Path(base["models"]["half"]["path"]) / "tokenizer.json"))
    fit = text_documents(TRAIN, tokenizer, 24)
    wiki = text_documents(VALID, tokenizer, 12)
    held = {"wiki": wiki}
    for domain, rows in READ(controls.panel.CASES).items():
        selected = [row for row in sorted(rows, key=lambda row: stable(row["id"])) if len(row["input_ids"]) >= WIDTH]
        held[domain] = [{"id": row["id"], "ids": row["input_ids"][:WIDTH]} for row in selected[:12]]
        if len(held[domain]) != 12:
            raise ValueError(f"Missing held prompts in {domain}")
    if {tuple(row["ids"]) for row in fit} & {tuple(row["ids"]) for rows in held.values() for row in rows}:
        raise ValueError("A held prefix equals a calibration prefix")
    inputs = (Path(__file__), Path(rounding.__file__), TRAIN, VALID, controls.LOCK, controls.panel.CASES)
    plan = base | {
        "pins": {str(path): sha(path) for path in inputs}, "layers_changed": LAYERS, "seed": SEED,
        "fit": fit, "held": held, "width": WIDTH,
        "method": "In the four evenly spaced FFN down projections, toggle only exact BF16 midpoint ties. "
                  "From two disjoint halves of 12 unlabeled train documents each, replay midpoint SwiGLU "
                  "activations and normalize each input position to unit L2. Accept a coordinate only if "
                  "the signed move reduces exact linear midpoint response error on both halves. Two sweeps "
                  "with independently permuted groups of 128 columns, at most one change per group per row. "
                  "No teacher forward or generated targets enter the weight fit.",
        "control": "Shuffle moves among equally eligible ties with the same output row, signed step "
                   "and step magnitude. Both checkpoints have identical elementwise distance to the exact "
                   "weight midpoint, and identical per-row signed-step histograms relative to nearest even.",
        "test": "Measure held fixed-activation exact midpoint and real BF16 FFN responses; then run all "
                "checkpoints on paired full conditional output distributions and the already sealed 60-task "
                "panel. The 60 tasks appeared in prior related experiments; they are not new to the project.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    return plan


@torch.inference_mode()
def activations(model, documents):
    stored = {n: [] for n in LAYERS}
    ids = [row["ids"] for row in documents]
    if len(ids) % 12:
        raise ValueError("This audit uses the same physical batch and prefix width everywhere")
    with ExitStack() as stack:
        for n in LAYERS:
            def capture(_, args, index=n):
                stored[index].append(args[0].detach().clone())
            layer = model.model.layers[n]
            for module in (layer.mlp.gate_proj, layer.mlp.down_proj):
                stack.callback(module.register_forward_pre_hook(capture).remove)
        with decoder_layer_rope():
            runner = Decoder(model, batch=12, context=WIDTH, graph=False)
            for first in range(0, len(ids), 12):
                runner.prefill(ids[first:first + 12], list(range(12)))
    return {layer: (torch.cat(views[::2]), torch.cat(views[1::2])) for layer, views in stored.items()}


def weight_key(layer, leaf):
    return f"model.layers.{layer}.mlp.{leaf}_proj.weight"


def exact_sse(x, error):
    return (x.float() @ error.T).double().square().sum((-1, -2))


def source_stats(ideal, nearest, move, left, right, masks):
    error = (nearest.float() - ideal).square()
    separation = (left.float() - right.float()).square()
    eligible = move != 0
    # Match within each row so the largest rows do not set every column's threshold.
    cuts = ideal.abs().kthvalue(ideal.shape[1] - ideal.shape[1] // 10, dim=1).values
    tail = ideal.abs() > cuts[:, None]
    count = error.numel()
    return {
        "coordinates": count, "teacher_equal": int((left == right).sum()),
        "exact_ties": int(eligible.sum()), "weight_error_squared": float(error.sum(dtype=torch.float64)),
        "tie_error_squared": float(error[eligible].sum(dtype=torch.float64)),
        "teacher_difference_squared": float(separation.sum(dtype=torch.float64)),
        "abs_top_decile": {"coordinates": int(tail.sum()),
                           "ties": int((tail & eligible).sum()),
                           "weight_error_squared": float(error[tail].sum(dtype=torch.float64)),
                           "teacher_difference_squared": float(separation[tail].sum(dtype=torch.float64))},
        "changed": {role: int(mask.sum()) for role, mask in masks.items()},
        "shared_flips": int((masks[CANDIDATES[0]] & masks[CANDIDATES[1]]).sum()),
        "parent_norm_squared": float(nearest.float().square().sum(dtype=torch.float64)),
        "physical_shift_squared": {r: float(move[m].square().sum(dtype=torch.float64)) for r, m in masks.items()},
    }


@torch.inference_mode()
def construct(plan, device):
    if BUILD.exists():
        verify(LOCK, READ(BUILD)["protocol_sha256"])
        return
    with ExitStack() as stack:
        checkpoints = {role: Checkpoint(stack, plan["models"][role]) for role in SOURCES}
        root = Path(plan["models"]["half"]["path"])
        net = controls.panel.BASE.common.load_model(root, device)
        captured = activations(net, plan["fit"])
        changes, observations = {role: {} for role in CANDIDATES}, []
        for n in LAYERS:
            key = weight_key(n, "down")
            half, left, right = (checkpoints[role].tensor(key).to(device) for role in SOURCES)
            midpoint, move = rounding.midpoint_ties(left, right, half)
            error = half.float() - midpoint
            _, hidden = captured[n]
            partitions = tuple(x.flatten(0, 1) for x in hidden.chunk(2))
            coordinated = rounding.coordinated_flips(error, move, partitions, seed=SEED + n)
            sham = rounding.matched_shuffle(move, coordinated, seed=SEED - n)
            masks = dict(zip(CANDIDATES, (coordinated, sham), strict=True))
            weights = {r: (half.float() + mask * move).to(half.dtype) for r, mask in masks.items()}
            for role, value in weights.items():
                if not torch.equal((value.float() - midpoint).abs(), error.abs()):
                    raise ValueError(f"Weight precision boundary was violated by {role} in layer {n}")
                if not torch.equal(value.float() - half.float(), masks[role] * move):
                    raise ValueError(f"A physical BF16 move differs from its eligible proposal for {role}")
                changes[role][key] = value.cpu().contiguous()
            inputs = tuple(torch.nn.functional.normalize(x.float(), dim=-1)[None] for x in partitions)
            fit_losses = {role: [float(exact_sse(x, weight.float() - midpoint)) for x in inputs]
                          for role, weight in ({"half": half} | weights).items()}
            if any(a >= b for a, b in zip(fit_losses[CANDIDATES[0]], fit_losses["half"], strict=True)):
                raise ValueError("Physical update did not reduce both calibration errors")
            observations.append({"layer": n, "geometry": source_stats(midpoint, half, move, left, right, masks),
                                 "normalized_fit_sse_halves": fit_losses})
            print(n, fit_losses, flush=True)
        with patch.object(controls.writer, "WORK", WORK):
            artifacts = {r: controls.writer.write_model(checkpoints["half"], changes[r], root,
                                                       r, plan["parameters"]) for r in CANDIDATES}
    write_json(BUILD, {"protocol_sha256": sha(LOCK), "models": artifacts, "layers": observations,
                       "unlabeled_input_positions": len(plan["fit"]) * WIDTH})


def stored_models(plan):
    built = READ(BUILD)
    verify(LOCK, built["protocol_sha256"])
    return plan["models"] | built["models"]


def native_layer(index, layer, common, checkpoints):
    before_gate, hidden = common
    down = {r: source.tensor(weight_key(index, "down")).to(hidden.device) for r, source in checkpoints.items()}
    half = down["half"]
    midpoint, move = rounding.midpoint_ties(down["code"], down["math31"], half)
    teacher_raw, teacher_norm = [], []
    norm = layer.post_feedforward_layernorm
    norm_stem = f"model.layers.{index}.post_feedforward_layernorm.weight"
    for role in ("code", "math31"):
        w = checkpoints[role]
        g, u = (torch.nn.functional.linear(before_gate, w.tensor(weight_key(index, part)).to(hidden.device))
                for part in ("gate", "up"))
        raw = torch.nn.functional.linear(torch.nn.functional.silu(g) * u, down[role])
        teacher_raw.append(raw.float())
        gain = w.tensor(norm_stem).to(hidden.device)
        normalized = raw.float() * torch.rsqrt(raw.float().square().mean(-1, keepdim=True) + norm.variance_epsilon)
        teacher_norm.append((gain * normalized).to(torch.bfloat16).float())
    fixed_input_target = hidden.float() @ midpoint.T
    raw_target = (teacher_raw[0] + teacher_raw[1]) * .5
    norm_target = (teacher_norm[0] + teacher_norm[1]) * .5
    normalized_hidden = torch.nn.functional.normalize(hidden.float(), dim=-1)
    tie_error = (half.float() - midpoint) * (move != 0)
    discrepancy = {"tie_only_exact": exact_sse(normalized_hidden, tie_error).tolist(),
                   "non_tie_only_exact": exact_sse(normalized_hidden, half.float() - midpoint - tie_error).tolist()}
    for role in ("half", *CANDIDATES):
        weight = down[role]
        raw = torch.nn.functional.linear(hidden, weight)
        err = weight.float() - midpoint
        discrepancy[role] = {
            "linear_sse_unit_input": exact_sse(normalized_hidden, err).tolist(),
            "linear_sse_first": exact_sse(hidden[:, :1], err).tolist(),
            "linear_sse_rest": exact_sse(hidden[:, 1:], err).tolist(),
            "native_linear_sse": (raw.float() - fixed_input_target).double().square().sum((-1, -2)).tolist(),
            "teacher_branch_sse": (raw.float() - raw_target).double().square().sum((-1, -2)).tolist(),
            "teacher_postnorm_sse": (norm(raw).float() - norm_target).double().square().sum((-1, -2)).tolist(),
        }
    return discrepancy


@torch.inference_mode()
def native_audit(plan, device):
    path = REPORT / "native_response.json"
    if path.exists():
        verify(LOCK, READ(path)["protocol_sha256"])
        return
    models = stored_models(plan)
    output = {}
    with ExitStack() as stack:
        checkpoints = {r: Checkpoint(stack, models[r]) for r in (*SOURCES, *CANDIDATES)}
        net = controls.panel.BASE.common.load_model(Path(models["half"]["path"]), device)
        for domain, documents in plan["held"].items():
            states = activations(net, documents)
            output[domain] = {str(i): native_layer(i, net.model.layers[i], states[i], checkpoints) for i in LAYERS}
            print(domain, "native FFN audit complete", flush=True)
    write_json(path, {"protocol_sha256": sha(LOCK), "by_domain": output})


@torch.inference_mode()
def posterior_audit(plan, device):
    path = REPORT / "posterior.json"
    if path.exists():
        verify(LOCK, READ(path)["protocol_sha256"])
        return
    models = stored_models(plan)
    all_outputs = {}
    for role in (*SOURCES, *CANDIDATES):
        source = models[role]
        for name, digest in source["shards"].items():
            verify(Path(source["path"]) / name, digest)
        net = controls.panel.BASE.common.load_model(Path(source["path"]), device)
        if sum(w.numel() for w in net.parameters()) != plan["parameters"]:
            raise ValueError("A posterior comparison changed the full parameter budget")
        all_outputs[role] = {}
        with olmo_layer_rope(net, enabled=True):
            for domain, documents in plan["held"].items():
                inputs = torch.tensor([row["ids"] for row in documents], device=device)
                all_outputs[role][domain] = net(inputs, use_cache=False).logits.cpu()
        del net
        print(role, "full native posterior captured", flush=True)
    output = {}
    for domain, documents in plan["held"].items():
        rows = []
        for i, doc in enumerate(documents):
            logp = {r: values[domain][i, :-1].to(device, torch.float64).log_softmax(-1)
                    for r, values in all_outputs.items()}
            target = torch.logaddexp(logp["code"], logp["math31"]) - np.log(2.)
            ids = torch.tensor(doc["ids"][1:], device=device)
            position = torch.arange(len(ids), device=device)
            rows.append({"id": doc["id"], "positions": len(ids), "roles": {
                role: {"teacher_mixture_kl": float((target.exp() * (target - logp[role])).sum(-1).mean()),
                       "nll": float(-logp[role][position, ids].mean()),
                       "argmax_changed_vs_half": int((logp[role].argmax(-1) != logp["half"].argmax(-1)).sum())}
                for role in logp}})
        output[domain] = rows
    write_json(path, {"protocol_sha256": sha(LOCK), "by_domain": output})


def score(plan):
    cohort = READ(controls.panel.CASES)
    rng = np.random.default_rng(plan["seed"])
    points, samples, domain_stats = {}, {}, {}
    for domain, cases in cohort.items():
        ids = [case["id"] for case in cases]
        draws = rng.integers(0, len(ids), size=(plan["draws"], len(ids)))
        counts = domain_stats[domain] = {}
        for role in (*SOURCES, *CANDIDATES):
            root = REPORT if role in CANDIDATES else controls.REPORT
            receipt = READ(root / f"{role}_{domain}_completion.json")
            verify(LOCK if role in CANDIDATES else controls.LOCK, receipt["protocol_sha256"])
            verify(Path(receipt["raw_path"]), receipt["raw_sha256"])
            rows = {row["id"]: row for row in READ(receipt["raw_path"])["rows"]}
            if set(rows) != set(ids):
                raise ValueError("Actual generation did not use exactly the sealed cases")
            x = np.array([rows[i]["strict"] for i in ids])
            counts[role] = {"strict": int(x.sum()), "n": len(ids),
                            "eos": sum(row["finish"] == "eos" for row in rows.values()),
                            "raw": sum(row["correct"] for row in rows.values())}
            points[role] = points.get(role, 0.) + 50 * x.mean()
            samples[role] = samples.get(role, 0.) + 50 * x[draws].mean(1)
    points["best_teacher"] = max(points[r] for r in ("code", "math31"))
    samples["best_teacher"] = np.maximum(samples["code"], samples["math31"])
    pairs = {}
    for role in CANDIDATES:
        for ref in ("half", "matched_shuffle", "best_teacher"):
            if role == ref:
                continue
            pairs[f"{role}_minus_{ref}"] = {"point_pp": float(points[role] - points[ref]),
                                            "ci95_pp": np.quantile(samples[role] - samples[ref], [.025, .975]).tolist()}
    write_json(REPORT / "generation.json", {"protocol_sha256": sha(LOCK), "domain": domain_stats,
                                            "macro_pp": points, "paired": pairs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "construct", "native", "posterior", "score", *CANDIDATES))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    protocol = freeze()
    if args.action == "score":
        score(protocol)
    elif args.action != "freeze":
        with (WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            actions = {"construct": construct, "native": native_audit, "posterior": posterior_audit}
            if args.action in actions:
                actions[args.action](protocol, device)
            else:
                with patch.multiple(controls, REPORT=REPORT, LOCK=LOCK, WORK=WORK, CALCULATION=BUILD):
                    controls.generate(protocol, args.action, device)
