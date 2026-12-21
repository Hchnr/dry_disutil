"""Solve one whole-body static teacher mixture using blocked path sensitivities."""

import argparse
import fcntl
import hashlib
from contextlib import ExitStack
from pathlib import Path
from shutil import copy2
from time import monotonic

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.optimize import minimize
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

from drydistill.fusion_export import Weights
from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo31_fusion_independent_domains as sealed
from scripts.ifeval_run import sha, verify, write_json

REPORT = sealed.PARENT / "global_teacher_tangent"
TMP = Path("/tmp/dry_disutil_20261218")
WORK = TMP / "olmo31_global_teacher_tangent"
LOCK = REPORT / "protocol.json"
STEMS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
FAMILIES = ("qk", "vo", "ffn_input", "ffn_output")
FAMILY = dict(zip(STEMS, (0, 0, 1, 1, 2, 2, 3), strict=True))
LABELS = tuple(f"layers_{8 * i + 1}-{8 * (i + 1)}_{family}" for i in range(4) for family in FAMILIES)
ARMS = ("directed", "reversed")
SALT = "drydistill-global-teacher-tangent-20261220-v1"
read = sealed.read


def stable(value):
    return hashlib.sha256(f"{SALT}/{value}".encode()).digest()


def archive(protocol, path):
    data = read(path)
    verify(protocol, data["protocol_sha256"])
    items = {q["id"]: q for q in data["rows"]}
    if len(items) != len(data["rows"]):
        raise ValueError(f"Duplicate archive IDs: {path}")
    return items


def corpus(domain, prefix, protocol, cases, ref, expert, stops, excluded=()):
    by_id = {}
    for q in cases:
        if q["id"] in by_id and q["prompt"] != by_id[q["id"]]["prompt"]:
            raise ValueError(f"Inconsistent prior prompt {q['id']}")
        by_id[q["id"]] = q
    data, references = {}, {protocol, ref, expert}
    for role, path in (("receiver", ref), ("teacher", expert)):
        data[role] = archive(protocol, path)
    shared = (set(by_id) & set(data["receiver"]) & set(data["teacher"])) - set(excluded)

    def success(q):
        valid = q["strict"] if domain == "math" else q["verdict"] == "pass"
        return bool(valid and q["finish"] == "eos")

    def good(q):
        return (success(q) and 8 <= len(q["tokens"]) <= 1024
                and not set(q["tokens"]).intersection(stops))

    output = {}
    for category, donor in (("promotion", "teacher"), ("protection", "receiver")):
        bank = [i for i in shared if good(data[donor][i]) and (
            category == "protection" or not success(data["receiver"][i]))]
        output[category] = [
            {"id": i, "domain": domain, "archive": prefix, "kind": category, "donor": donor,
             "prompt": by_id[i]["prompt"], "tokens": data[donor][i]["tokens"]}
            for i in sorted(bank, key=lambda x: stable(f"{category}/{x}"))
        ]
    return output, references


def data_specs(plan):
    stops = plan["stops"]
    sources = []
    for name, folder in (("math-rational", "rational_branch_scout"),):
        lock = sealed.PARENT / folder / "protocol.json"
        raw = TMP / "olmo31_rational_branch_scout"
        sources.append(corpus("math", name, lock, read(lock)["cases"], raw / "fixed_masked.json",
                              raw / "math31.json", stops, ("math-train-algebra-0275",)))
    lock = sealed.PARENT / "premature_rate_train/blind128/protocol.json"
    raw = TMP / "olmo31_gsm_train_blind128"
    sources.append(corpus("math", "gsm-author", lock, read(lock)["cases"], raw / "fixed_masked.json",
                          raw / "math31.json", stops))
    old = sealed.PARENT / "branch_transport/protocol.json"
    sources_map = read(old)["cohort_sources"]
    raw = TMP / "olmo31_fusion_branch_transport"
    inventories = [Path(sources_map[k]) for k in ("seed", "fit", "blind")]
    categories = [read(f)["fit"] for f in inventories]
    extension = sealed.PARENT / "branch_transport_extension/protocol.json"
    extension_raw = TMP / "olmo31_fusion_branch_transport_extension"
    for label, lock, cases, a, b in (("seed", old, categories[0], raw/"seed_fusion.json", raw/"seed_code.json"),
                                     ("fit", old, categories[1], raw/"fit_fusion.json", raw/"fit_code.json"),
                                     ("extension", extension, categories[2], extension_raw/"fusion.json",
                                      extension_raw/"code.json")):
        sources.append(corpus("code", label, lock, cases, a, b, stops))
    apps = sealed.PARENT / "premature_rate_train/independent_apps_code/protocol.json"
    apps_raw = TMP / "olmo31_two_row_apps_gate"
    sources.append(corpus("code", "apps-author", apps, read(apps)["cases"], apps_raw / "fixed_masked.json",
                          apps_raw / "code31.json", stops))
    refs = set(inventories)
    available = {}
    for records, assets in sources:
        refs.update(assets)
        for kind, rows in records.items():
            for row in rows:
                available.setdefault((row["domain"], kind), {})[row["id"]] = row
    tok_paths = [Path(v["path"]) / "tokenizer.json" for v in plan["models"].values()]
    tok = [Tokenizer.from_file(str(p)) for p in tok_paths]
    refs.update(tok_paths)
    held = {tuple(x["input"]) for cases in plan["cohorts"].values() for x in cases}
    cases = []
    for (domain, category), bank in sorted(available.items()):
        ranked = sorted(bank.values(), key=lambda r: stable(f"choice/{category}/{r['id']}"))
        picked = ranked[:8]
        if len(picked) < (4 if category == "promotion" else 8):
            raise ValueError(f"Not enough native successes in {domain}/{category}: {len(picked)}")
        train = len(picked) - max(1, len(picked)//4)
        for i, row in enumerate(picked):
            encoded = [x.encode(row["prompt"], add_special_tokens=False).ids for x in tok]
            if any(z != encoded[0] for z in encoded) or tuple(encoded[0]) in held:
                raise ValueError(f"Tokenizer mismatch or held-prompt overlap: {row['id']}")
            cases.append({**row, "prompt_ids": encoded[0], "fold": "train" if i < train else "calibration"})
    return cases, refs


def freeze():
    if LOCK.is_file():
        old = read(LOCK)
        for filename, digest in old["pins"].items():
            verify(Path(filename), digest)
        return old
    initial = read(sealed.LOCK)
    cases, refs = data_specs(initial)
    refs.update((Path(__file__), sealed.LOCK, Path(sealed.__file__), Path("src/drydistill/olmo_rope.py")))
    refs.update(Path(spec["receipt"]) for spec in initial["models"].values())
    plan = {
        "pins": {str(p): sha(p) for p in sorted(refs)}, "models": initial["models"],
        "stops": initial["stops"], "cases": cases, "coordinates": list(LABELS),
        "parameters": sealed.PARAMETERS, "token_positions_per_case": 24, "body_nll_weight": .8,
        "stop_variants_weight": .2, "protect_ridge": 7., "trust_ridge": .4,
        "scope": "Teacher-minus-teacher directions in each of four depth bands and four projection "
                 "families. Compute the full receiver NLL Jacobian of the 16 simultaneous scalar "
                 "directions from archived true specialist-only and successful receiver trajectories. "
                 "Positive augmentations follow actual successful traces. The solution uses a "
                 "convex regularized first-order objective with one-sided protection penalties, "
                 "never the held outputs. Check real BF16 numbers and compare a dose-matched "
                 "reverse checkpoint, fixed fusion, and both complete source teachers."
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, plan)
    print("locked", sha(LOCK), {x: sum(c["domain"] == x for c in cases) for x in ("math","code")}, flush=True)
    return plan


def matrix_groups():
    return {f"model.layers.{layer}.{stem}.weight": (layer // 8) * len(FAMILIES) + FAMILY[stem]
            for layer in range(32) for stem in STEMS}


def load(spec, device):
    for shard, digest in spec["shards"].items():
        verify(Path(spec["path"]) / shard, digest)
    model, info = AutoModelForCausalLM.from_pretrained(
        spec["path"], dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": device}, local_files_only=True, output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Native checkpoint did not load exactly")
    if sum(t.numel() for t in model.parameters()) != sealed.PARAMETERS:
        raise ValueError("Physical parameter count changed")
    return model.eval().requires_grad_(False)


@torch.no_grad()
def directions(plan, device):
    donors = [Weights(plan["models"][r]["path"]) for r in ("math31", "code31")]
    for r in ("math31", "code31"):
        s = plan["models"][r]
        for name, mark in s["shards"].items():
            verify(Path(s["path"]) / name, mark)
    tensors = {}
    mass = torch.zeros(len(LABELS), dtype=torch.float64, device=device)
    rounding = torch.zeros_like(mass)
    for name, band in matrix_groups().items():
        a, b = [reader.tensor(name, device) for reader in donors]
        if a.shape != b.shape or a.dtype != torch.bfloat16 or b.dtype != a.dtype:
            raise ValueError(f"Donor mismatch at {name}")
        exact = a.float() - b.float()
        low = exact.bfloat16()
        mass[band] += exact.square().sum(dtype=torch.float64)
        rounding[band] += (low.float() - exact).square().sum(dtype=torch.float64)
        tensors[name] = low
    return tensors, mass.cpu().numpy(), rounding.cpu().numpy()


def positions(prompt, tokens, device, limit):
    paths = sorted(set(np.linspace(0, len(tokens)-1, min(len(tokens), limit), dtype=int).tolist())
                   | set(range(min(3, len(tokens)))) | {len(tokens)-1})
    left = torch.tensor([len(prompt) - 1 + j for j in paths] + [len(prompt) + len(tokens) - 1], device=device)
    true = torch.tensor([tokens[j] for j in paths], device=device)
    return left, true


def path_jacobians(model, plan, tangents, cuts):
    groups = matrix_groups()
    live = torch.zeros(len(LABELS), device=model.device, requires_grad=True)
    hooks = []

    def use(axis, tangent):
        def respond(_module, args, result):
            with torch.no_grad():
                jac = torch.nn.functional.linear(args[0].detach(), tangent).float()
            return (result.float() + live[axis] * jac).bfloat16()
        return respond

    def path(case):
        ids = torch.tensor([case["prompt_ids"] + case["tokens"]], device=model.device)
        where, true = positions(case["prompt_ids"], case["tokens"], model.device, plan["token_positions_per_case"])
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, where]
        logits = model.lm_head(hidden).float()
        logp = logits.log_softmax(-1)
        body = -logp[:-1].gather(1, true[:, None]).mean()
        ending = -torch.logsumexp(logp[-1, plan["stops"]], dim=0)
        loss = plan["body_nll_weight"] * body + plan["stop_variants_weight"] * ending
        return loss, body, ending, logits.argmax(-1)

    selected = [q for i,q in enumerate(plan["cases"]) if i % cuts[1] == cuts[0]]
    with olmo_layer_rope(model), ExitStack() as stack:
        with torch.no_grad():
            reference = path(selected[0])
        for name, d in groups.items():
            module = model.get_submodule(name.removesuffix(".weight"))
            verify_shape = module.weight.shape == tangents[name].shape
            if not verify_shape:
                raise ValueError(f"Receiver geometry mismatch at {name}")
            stack.callback(module.register_forward_hook(use(d, tangents[name])).remove)
        actual = path(selected[0])
        if any(not torch.equal(x.detach(), y) for x, y in zip(actual, reference, strict=True)):
            raise ValueError("Zero teacher tangent changed native source output")
        records = []
        for i, case in enumerate(selected):
            loss, body, ending, chosen = actual if i == 0 else path(case)
            j = torch.autograd.grad(loss, live)[0]
            if not j.isfinite().all() or not loss.isfinite():
                raise ValueError(f"Nonfinite calibration at {case['id']}")
            item = {k: case[k] for k in ("archive", "id", "domain", "kind", "fold", "donor")}
            item.update(gradient=j.tolist(), body_nll=float(body.detach()), eos_nll=float(ending.detach()),
                        loss=float(loss.detach()), scored_tokens=len(chosen)-1,
                        forward_tokens=len(case["prompt_ids"]) + len(case["tokens"]))
            records.append(item)
            print("trajectory", len(records), len(selected), item["id"], round(item["loss"], 3), flush=True)
    return records


def jacobian(rank, workers, gpu):
    plan = freeze()
    dest = REPORT / f"jacobian_part_{rank}.json"
    if dest.exists():
        return
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    model = load(plan["models"]["fixed_masked"], device)
    weights, mass, rounding = directions(plan, device)
    rows = path_jacobians(model, plan, weights, (rank, workers))
    write_json(dest, {"protocol_sha256": sha(LOCK), "rank": rank, "workers": workers,
                      "mass": mass.tolist(), "direction_rounding_sse": rounding.tolist(), "rows": rows})
    print("jacobian verified", rank, sha(dest), flush=True)


def solve(rows, mass, plan):
    """Fit only training folds. Penalize adverse receiver derivatives one-sidedly."""
    fit = [q for q in rows if q["fold"] == "train"]
    promote = np.array([np.mean([q["gradient"] for q in fit if q["kind"] == "promotion"
                                 and q["domain"] == domain], axis=0) for domain in ("math", "code")])
    protect = np.array([q["gradient"] for q in fit if q["kind"] == "protection"])
    force = promote.mean(0)
    ridge = plan["trust_ridge"] * np.linalg.norm(force) * mass / mass.mean()
    penalty = plan["protect_ridge"] / max(np.linalg.norm(force), 1e-9)

    def objective(z):
        risk = np.maximum(protect @ z, 0)
        return float(force@z + .5 * (ridge * z*z).sum() + .5 * penalty * (risk*risk).mean()), (
            force + ridge * z + penalty * (risk @ protect) / len(risk))

    bounds = [(-.5,.25 if label.endswith("ffn_output") and i >= 8 else .5) for i,label in enumerate(LABELS)]
    result = minimize(objective, np.zeros(len(LABELS)), method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"gtol": 1e-11, "ftol": 1e-13, "maxiter": 1000})
    if not result.success:
        raise ValueError(f"Teacher tangent solve did not converge: {result.message}")
    return result.x


@torch.no_grad()
def physical(model, tangents, step, take=False):
    head = model.state_dict()
    groups = matrix_groups()
    size = len(LABELS)
    sums = torch.zeros((3,size), dtype=torch.float64, device=model.device)
    changed = {}
    for key, band in groups.items():
        base, diff = head[key].float(), tangents[key].float()
        encoded = (base + step[band] * diff).bfloat16()
        effect = encoded.float() - base
        sums[0,band] += effect.square().sum(dtype=torch.float64)
        sums[1,band] += (effect * diff).sum(dtype=torch.float64)
        sums[2,band] += (effect != 0).sum(dtype=torch.float64)
        if take:
            changed[key] = encoded.cpu()
    return sums.cpu().numpy(), changed


def matched_reversal(model, tangents, step, energy):
    """Search a global nuisance scale using only realized BF16 displacement."""
    lower, upper = .8, 1.2
    best = None
    for _ in range(12):
        factor = (lower + upper)/2
        measured, _ = physical(model, tangents, -factor*step)
        dose = measured[0].sum()
        err = abs(dose/energy-1)
        if best is None or err < best[0]:
            best = err, factor
        if err <= .0005:
            break
        if dose < energy:
            lower = factor
        else:
            upper = factor
    if best is None or best[0] > .005:
        raise ValueError(f"Cannot match the actual BF16 Frobenius dose: {best}")
    return best


def materialize(role, model, paths, changed):
    # Copy the complete inventory once per arm; the receipt is written last.
    target = WORK / role
    target.mkdir(exist_ok=True)
    payload = {name: t.cpu() for name,t in model.state_dict().items() if name not in changed} | changed
    if len(payload) != 355 or sum(t.numel() for t in payload.values()) != sealed.PARAMETERS:
        raise ValueError("The exported inventory changed")
    for file in ("config.json", "tokenizer.json", "generation_config.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.json", "merges.txt"):
        source = Path(paths["path"])/file
        if source.is_file():
            copy2(source, target/file)
    temp = target/"pending.safetensors"
    save_file(payload, temp, metadata={"format": "pt"})
    final = target/"model.safetensors"
    temp.replace(final)
    with safe_open(final, framework="pt", device="cpu") as f:
        if set(f.keys()) != set(payload) or any(not torch.equal(f.get_tensor(n), payload[n]) for n in payload):
            raise ValueError("Incomplete physical teacher-tangent payload")
    return {"path": str(target), "shards": {final.name: sha(final)},
            "config_sha256": sha(target/"config.json"), "tokenizer_sha256": sha(target/"tokenizer.json"),
            "parameters": sealed.PARAMETERS, "tensors": len(payload), "altered_tensors": sorted(changed)}


def build(gpu, workers):
    plan = freeze()
    done = REPORT/"checkpoints.json"
    if done.exists():
        return read(done)
    captures = [REPORT / f"jacobian_part_{rank}.json" for rank in range(workers)]
    raw = [read(f) for f in captures]
    for rank, rec in enumerate(raw):
        verify(LOCK, rec["protocol_sha256"])
        if rec["rank"] != rank or rec["workers"] != workers or rec["mass"] != raw[0]["mass"]:
            raise ValueError("Jacobian captures disagree on scope or directions")
    rows = sum((part["rows"] for part in raw), [])
    by_id = {q["id"]: q for q in rows}
    if len(rows) != len(plan["cases"]) or set(by_id) != {q["id"] for q in plan["cases"]}:
        raise ValueError("Incomplete or repeated Jacobian inputs")
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    model = load(plan["models"]["fixed_masked"], device)
    weights, mass, _ = directions(plan, device)
    step = solve(rows, mass, plan)
    exact, output = physical(model, weights, step, take=True)
    error, factor = matched_reversal(model, weights, step, exact[0].sum())
    endpoints = {}
    for role, nominal in zip(ARMS, (step, -factor*step), strict=True):
        if role == "reversed":
            exact, output = physical(model, weights, nominal, take=True)
        directional = (exact[1] / mass).tolist()
        physical_changes = [
            {"coordinate": label, "nominal": float(nominal[i]), "realized_projection": directional[i],
             "squared_displacement": float(exact[0,i]), "changed": int(exact[2,i])}
            for i,label in enumerate(LABELS)
        ]
        geom = {}
        for f in ("train", "calibration"):
            geom[f] = {}
            for domain in ("math", "code"):
                geom[f][domain] = {}
                for kind in ("promotion", "protection"):
                    subgroup = [q for q in rows if q["fold"] == f and q["domain"] == domain and q["kind"] == kind]
                    geom[f][domain][kind] = float(np.mean([np.dot(q["gradient"], directional) for q in subgroup]))
        checkpoint = materialize(role, model, plan["models"]["fixed_masked"], output)
        endpoints[role] = {"model": checkpoint, "groups": physical_changes, "approx_nll_drift": geom,
                           "total_sse": float(exact[0].sum()), "changed": int(exact[2].sum())}
        print("physical", role, endpoints[role]["total_sse"], endpoints[role]["changed"], geom, flush=True)
    receipt = {"protocol_sha256": sha(LOCK), "captures": {str(f): sha(f) for f in captures},
               "model_specs": endpoints, "matching_global_relative_sse": error, "reverse_scale": factor,
               "receiver_input_positions": sum(x["forward_tokens"] for x in rows), "receiver_paths": len(rows)}
    write_json(done, receipt)
    return receipt


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","jacobian","build"))
    parser.add_argument("--gpu", type=int, choices=(2,3), default=2)
    parser.add_argument("--rank", type=int, choices=(0,1), default=0)
    parser.add_argument("--workers", type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze()
        return
    started = monotonic()
    with (TMP / f"cuda{args.gpu}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "jacobian":
            jacobian(args.rank, args.workers, args.gpu)
        else:
            build(args.gpu, args.workers)
    print("phase complete", args.phase, round(monotonic()-started,1), flush=True)


if __name__ == "__main__":
    cli()
