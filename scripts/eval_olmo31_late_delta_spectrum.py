"""Test leading versus orthogonal late-donor removal at equal layerwise BF16 dose."""

import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights
from drydistill.generation_report import bootstrap
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import audit_olmo31_native_history_excision as old
from scripts import audit_olmo31_rational_branch_scout as math
from scripts import eval_olmo31_fusion_branch_transport as code
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify

ROOT = math.independent.PARENT / "late_down_delta_spectrum"
LOCK, RESULT = ROOT / "protocol.json", ROOT / "summary.json"
REFERENCE = Path("reports/delta_geometry/olmo31_body_window_causal_gate/plan.json")
ROLES = ("fixed", "leading_removed", "leading_retained", "code31")
LAYERS = tuple(range(16, 32))
RANK, OVERSAMPLE, SEED, BATCH = 256, 32, 20261219, 8
MAX_REFERENCE_FRACTION, DOSE_TOLERANCE = .03, .005
read, seal = old.READ, old.seal


def choose(rows, count, namespace):
    ordered = sorted(rows, key=lambda q: sha256(f"late-spectrum-v1/{namespace}/{q['row']['id']}".encode()).digest())
    if len(ordered) < count:
        raise ValueError(f"Wrong archived source size for {namespace}")
    return ordered[:count]


def freeze():
    if LOCK.exists():
        p = read(LOCK)
        for filename, digest in p["sources"].items():
            verify(Path(filename), digest)
        return p
    ar = old.archive.freeze()
    mp = math.checked()
    cp = code.checked()
    source = math.independent.checkpoint_sources()
    fixed, code31 = source["fixed_masked"], source["code31"]
    if ar["models"]["fusion"]["shards"] != fixed["shards"] or cp["models"]["code"]["shards"] != code31["shards"]:
        raise ValueError("Archived task sources must match the physical teachers")
    tok_file = Path(fixed["path"]) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_file))
    math_cases = choose([{"row": c, "ids": c["input"], "cap": c["cap"], "family": "gsm"}
                         for c in ar["splits"]["fit"]], 12, "gsm")
    for topic in ("algebra", "number_theory"):
        math_cases.extend(choose([{"row": c, "ids": c["input_ids"], "cap": 1024, "family": topic}
                                  for c in mp["cases"] if c["subject"] == topic], 6, topic))
    code_log = code.log_path("fit", "fusion")
    q = read(code_log)
    verify(code.LOCK, q["protocol_sha256"])
    if q["shards"] != fixed["shards"]:
        raise ValueError("Program archive is not the same physical fixed model")
    labels = {x["id"]: x["verdict"] for x in q["rows"]}
    code_cases = [{"row": c, "ids": ids, "cap": cap, "family": "code"} for c, ids, cap in code.items(cp, "fit", tok)]
    code_cases = choose([c for c in code_cases if labels[c["row"]["id"]] == "pass"], 8, "code-pass") + choose(
        [c for c in code_cases if labels[c["row"]["id"]] != "pass"], 4, "code-fail")
    reserve = read(REFERENCE)["blind"]
    norm = old.previous.prior.blind.rate.diag.words
    if {norm(x["row"]["question"]) for x in math_cases + code_cases} & {norm(x["row"]["question"]) for x in reserve}:
        raise ValueError("Previously untouched reserve overlaps current discovery tasks")
    files = (Path(__file__), Path(old.__file__), Path(math.__file__), Path(code.__file__), old.archive.LOCK,
             math.LOCK, code.LOCK, code.split_lock("fit"), code_log, tok_file, REFERENCE,
             Path(fixed["receipt"]), Path(code31["receipt"]), Path(code.split_plan("fit")["source"]),
             Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/generation.py"),
             *math.AUTHOR_FILES)
    p = {"sources": {str(f): sha(f) for f in files}, "models": {"fixed": fixed, "code31": code31},
         "roles": ROLES, "layers_one_based": [l + 1 for l in LAYERS], "rank_before_rounding": RANK,
         "oversample": OVERSAMPLE, "seed": SEED, "batch": BATCH, "stops": ar["stops"],
         "cases": {"math": math_cases, "code": code_cases}, "reserve": reserve,
         "parameter_count": math.independent.PARAMETERS, "dose_max_fraction_of_reference_update": MAX_REFERENCE_FRACTION,
         "dose_relative_layer_tolerance": DOSE_TOLERANCE,
         "projection": "For each layer form Delta=BF16 fixed down minus BF16 original Code down in FP32. Approximate the "
                       "leading left singular rank-256 subspace with a fixed Gaussian oversampled range, two subspace power "
                       "iterations and an exact eigensystem in that range. The second rank-256 subspace comes from a new "
                       "fixed Gaussian seed stream in the orthogonal output complement. Remove a positive fraction of each "
                       "projected Delta from the SAME fixed tensor in two physical arms, only once rounding to BF16. The "
                       "target squared movement per layer is the smaller of three percent of the existing Delta squared "
                       "norm and 80 percent of the two arms' full realized removal energies. Use a fixed monotone bisection. "
                       "All other tensors and inference identical. Neither projector nor its amplitude uses examples or logits.",
         "gate": "The preregistered leading-retained candidate must win at least 3 net strict math vs leading-removed and "
                 "2 net strict math vs untouched fixed. No actual code pass by fixed can be lost. Only then evaluate "
                 "the already frozen reserve in the same arms. Discovery uses author-training tasks and the length-1024 "
                 "fixed cap for the sampled MATH cases; archived APPS pass labels are used only to ensure evaluation coverage."}
    ROOT.mkdir(parents=True, exist_ok=True)
    seal(LOCK, p)
    print("frozen late spectrum", sha(LOCK), {k: len(x) for k, x in p["cases"].items()}, flush=True)
    return read(LOCK)


def basis(delta, generator):
    n, m = delta.shape
    sample = torch.randn((m, RANK + OVERSAMPLE), device=delta.device, generator=generator)
    U = torch.linalg.qr(delta @ sample).Q
    for _ in range(2):
        Z = torch.linalg.qr(delta.T @ U).Q
        U = torch.linalg.qr(delta @ Z).Q
    rough = U.T @ delta
    _, eig = torch.linalg.eigh(rough @ rough.T)
    leading = U @ eig[:, -RANK:]
    alt = torch.randn((n, RANK), device=delta.device, generator=generator)
    complement = torch.linalg.qr(alt - leading @ (leading.T @ alt)).Q
    if float((leading.T @ complement).abs().max()) > 2e-5:
        raise ValueError("Leading and comparison output subspaces overlap")
    return leading, complement


def squared(delta):
    return float(delta.square().sum(dtype=torch.float64))


def rounded(start, projected, strength):
    return torch.add(start.float(), projected, alpha=-strength).bfloat16()


def match(start, projected, target):
    left, right = 0.0, 1.0
    best = None
    for _ in range(16):
        middle = (left + right) / 2
        proposal = rounded(start, projected, middle)
        dose = squared(proposal.float() - start.float())
        if best is None or abs(dose - target) < abs(best[1] - target):
            best = proposal, dose, middle
        if dose < target:
            left = middle
        else:
            right = middle
    return best


def prepare(p, model, code_path, device):
    code_weights = Weights(code_path)
    generator = torch.Generator(device=device).manual_seed(SEED)
    changes = {r: {} for r in ROLES[1:3]}
    stats = {}
    for layer in LAYERS:
        key = f"model.layers.{layer}.mlp.down_proj.weight"
        w = model.model.layers[layer].mlp.down_proj.weight.detach()
        delta = w.float() - code_weights.tensor(key, device).float()
        spaces = basis(delta, generator)
        projected = [q @ (q.T @ delta) for q in spaces]
        source_dose = squared(delta)
        full = [squared(rounded(w, carrier, 1.0).float() - w.float()) for carrier in projected]
        target = min(MAX_REFERENCE_FRACTION * source_dose, .8 * min(full))
        selected = [match(w, s, target) for s in projected]
        gap = abs(selected[0][1] - selected[1][1]) / target
        if max(abs(a[1] / target - 1) for a in selected) > DOSE_TOLERANCE / 2 or gap > DOSE_TOLERANCE:
            raise ValueError(f"Physical movement unmatched at layer {layer + 1}: {gap}")
        stats[str(layer + 1)] = {"fixed_vs_code_squared_norm": source_dose, "target": target,
                                 "relative_dose_mismatch": gap, "energy_fractions_before_rounding": [
                                     squared(x) / source_dose for x in projected],
                                 "max_abs_basis_overlap": float((spaces[0].T @ spaces[1]).abs().max())}
        for role, (tensor, dose, coefficient) in zip(ROLES[1:3], selected, strict=True):
            changes[role][layer] = tensor.cpu()
            stats[str(layer + 1)][role] = {"actual_squared_dose": dose, "strength": coefficient,
                                          "changed_entries": int((tensor.view(torch.int16) != w.view(torch.int16)).sum())}
        print(f"spectrum layer {layer + 1}: energy fractions {stats[str(layer+1)]['energy_fractions_before_rounding']} dose gap {gap:.3g}", flush=True)
    seal(ROOT / "spectrum.json", {"protocol_sha256": sha(LOCK), "layers": stats})
    return changes


def decode(p, model, token, role, cases, section):
    result = {}
    with decoder_layer_rope():
        for domain, rows in cases.items():
            context = ((max(len(q["ids"]) + q["cap"] for q in rows) + 63) // 64) * 64
            dec = Decoder(model, batch=BATCH, context=context)
            probe = dec.verify(rows[0]["ids"][:48])
            if not all(probe["top1"]):
                raise ValueError(f"Native decoder preflight failed for {role}/{domain}: {probe}")
            queue = [(q, q["ids"], q["cap"]) for q in rows]
            predictions = {}
            witness = old.archive.WitnessTokenizer(token)
            for start in range(0, len(queue), BATCH):
                for example, text, count, finish in dec.generate(queue[start:start + BATCH], p["stops"], witness, lambda *_: False):
                    row, ids = example["row"], list(witness.ids)
                    if len(ids) != count or text != token.decode(ids, skip_special_tokens=False) or set(ids) & set(p["stops"]):
                        raise ValueError(f"Incorrect native output tokens for {role}/{row['id']}")
                    if finish not in ("eos", "length") or (count == example["cap"]) != (finish == "length"):
                        raise ValueError(f"Incorrect native finish for {role}/{row['id']}")
                    if example["family"] in ("algebra", "number_theory"):
                        q = math.judge(row, token, ids, finish)
                        q["strict"] = q["strict"] and q["author_strict"]
                    else:
                        q = old.grade(row, token, ids, finish, domain)
                    predictions[row["id"]] = q | {"family": example["family"]}
                print(section, role, domain, len(predictions), "/", len(queue), flush=True)
            if set(predictions) != {q["row"]["id"] for q in rows}:
                raise ValueError("Exact fixed schedule coverage failed")
            seal(ROOT / f"{section}_{role}_{domain}.json", {"protocol_sha256": sha(LOCK), "preflight": probe, "rows": predictions})
            result[domain] = predictions
            del dec
    return result


def score(out, section):
    raw = {d: np.array([[out[r][d][i][key] for i in sorted(out["fixed"][d])] for r in ROLES])
           for d, key in (("math", "strict"), ("code", "executable"))}
    counts = {d: dict(zip(ROLES, v.sum(1).astype(int).tolist(), strict=True)) for d, v in raw.items()}
    means, draws = bootstrap(raw, 10000, SEED)
    comparisons = {}
    for d in raw:
        for j, ref in enumerate(ROLES):
            if ref == "leading_retained":
                continue
            diff = raw[d][2].astype(int) - raw[d][j].astype(int)
            comparisons[f"{d}:{ref}"] = {"delta_percentage_points": float(means[d][2] - means[d][j]),
                                         "ci95_points": np.quantile(draws[d][2] - draws[d][j], [.025, .975]).tolist(),
                                         "gained": int((diff == 1).sum()), "lost": int((diff == -1).sum())}
    passed = (counts["math"]["leading_retained"] >= counts["math"]["leading_removed"] + 3
              and counts["math"]["leading_retained"] >= counts["math"]["fixed"] + 2
              and comparisons["code:fixed"]["lost"] == 0)
    q = {"protocol_sha256": sha(LOCK), "section": section, "counts": counts, "comparisons": comparisons, "passed": passed,
         "generated_tokens": {r: sum(len(x["tokens"]) for g in out[r].values() for x in g.values()) for r in ROLES},
         "raw_sha256": {f"{r}:{d}": sha(ROOT / f"{section}_{r}_{d}.json") for r in ROLES for d in raw}}
    seal(RESULT if section == "discovery" else ROOT / "reserve_summary.json", q)
    print(section, counts, "promotion", passed, flush=True)
    return passed


@torch.inference_mode()
def run(index):
    p = freeze()
    start = monotonic()
    device = f"cuda:{index}"
    with Path(f"/tmp/dry_disutil_20261218/cuda{index}.lease").open("r+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(index)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        if torch.cuda.mem_get_info(index)[0] < 28 * 1024**3:
            raise ValueError("Need at least 28 GiB for stock BF16 inference")
        for source in p["models"].values():
            for name, digest in source["shards"].items():
                verify(Path(source["path"]) / name, digest)
        anchor, code_path = [Path(p["models"][r]["path"]) for r in ("fixed", "code31")]
        token = Tokenizer.from_file(str(anchor / "tokenizer.json"))
        def load(location):
            model = load_checkpoint(location, device)
            if sum(w.numel() for w in model.parameters()) != p["parameter_count"] or model.dtype != torch.bfloat16:
                raise ValueError("Expected the stock equal-size physical BF16 model")
            return model
        model = load(anchor)
        changes = prepare(p, model, code_path, device)
        def trial(section, cases, native):
            out = {}
            for role in ROLES:
                if role == "code31":
                    del native
                    torch.cuda.empty_cache()
                    native = load(code_path)
                elif role != "fixed":
                    for layer, values in changes[role].items():
                        target = native.model.layers[layer].mlp.down_proj.weight
                        target.copy_(values)
                        if not torch.equal(target.view(torch.int16).cpu(), values.view(torch.int16)):
                            raise ValueError("Physical BF16 writeback identity lost")
                out[role] = decode(p, native, token, role, cases, section)
            return score(out, section)
        del model
        torch.cuda.empty_cache()
        if trial("discovery", p["cases"], load(anchor)):
            reserve = {d: [] for d in ("math", "code")}
            for row in p["reserve"]:
                domain = "math" if row["row"]["task"] == "gsm_diag" else "code"
                reserve[domain].append({"row": row["row"], "ids": row["ids"], "cap": row["limit"],
                                        "family": "gsm" if domain == "math" else "code"})
            trial("reserve", reserve, load(anchor))
        print("late spectrum wall seconds", round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "run"))
    cli.add_argument("--gpu", type=int, default=5)
    args = cli.parse_args()
    freeze() if args.stage == "freeze" else run(args.gpu)
