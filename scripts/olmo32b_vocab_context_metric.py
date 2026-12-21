"""Refit a frozen input factorization with a small end-to-end predictive metric."""

import argparse
from contextlib import ExitStack
import fcntl
import gc
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_group_value_fisher_basis as sketch
import olmo32b_vocab_joint_anchors as joint
import olmo32b_vocab_multi_anchors as multi
import torch
from open_olmo32b_vocab_branch import MANIFEST
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

base, work, shared = joint.base, joint.work, joint.shared
REPORT = work.REPORT / "context_metric_refit"
OUT = work.OUT / "context_metric_refit"
PG = shared.REPORT / "pg19_training_context_fit_120" / "protocol.json"
GLOBAL = work.REPORT / "global_c4_anchor_confirmation"
ROLES = ("static_refit", "context_refit")
SEED, WINDOW, PROBES = 2026122015, 512, 2


def lock():
    target = REPORT / "protocol.json"
    previous_file = multi.REPORT / "protocol.json"
    previous = base.read(previous_file)
    base_file = shared.REPORT / "protocol.json"
    reference = base.read(base_file)
    books = base.read(PG)["training"]["books"]
    forbid = {str(book).rsplit("-", 1)[-1] for folder in ("pg19", "pg19_long")
              for manifest in base.read(Path("data") / folder / "manifest.json").values() for book in manifest["books"]}
    for book in books:
        if book["id"] in forbid or "/train/" not in book["source"] or len(book["ids"]) != 2048:
            raise ValueError("The archive book is not an original disjoint training book")
    wiki = reference["calibration"]["frozen_input_tokens"]
    if len(wiki) != 4 or any(len(row) != WINDOW for row in wiki):
        raise ValueError("Expected the four archived WikiText-2 train windows")
    train = {"pg19": [book["ids"][start:start + WINDOW] for book in books for start in range(0, 2048, WINDOW)],
             "wiki": wiki}
    corpus = GLOBAL / "protocol.json"
    assets = (Path(__file__), Path(sketch.__file__), Path(multi.__file__), PG, base_file, previous_file,
              multi.OUT / MANIFEST, multi.REPORT / "construction.json", work.PARENT / "standalone.json", corpus,
              GLOBAL / "teacher" / "fresh_c4.jsonl")
    plan = {"source_sha256": {str(p): shared.sha256(p) for p in assets}, "rank": previous["rank"],
            "parameters": previous["parameters"], "mask": previous["mask"], "vocab_size": previous["vocab_size"],
            "old_mask_calibration_tokens": previous["original_fit_tokens"], "fit": train, "seed": SEED,
            "fit_tokens": sum(len(row) for rows in train.values() for row in rows), "fresh": base.read(corpus)["fresh"],
            "net_bytes_saved_weights_and_indices": 0, "score_probes_per_window": PROBES,
            "metric": "Fix the four ancestor IDs and BF16 gains for each row. Static refit uses the previous first-"
                      "block metric. Context refit adds the equal-domain trace-normalized covariance of the end-to-end "
                      "input derivatives of signed predictive-softmax score sketches from the accepted 4.045% "
                      "model. Same shape, no gradients of weight parameters and no optimizer updates.",
            "gates": "Exact original PG-19 and C4 dev and 96 globally de-duplicated C4 all require +2% teacher-"
                     "paired 95% upper or less before the three independent original holdouts open."}
    if target.exists() and base.read(target) != plan:
        raise ValueError("The predictive input metric experiment is already frozen")
    if not target.exists():
        shared.save(target, plan)
    return plan


def capture(plan, devices):
    folder = REPORT / "training_input_metric.safetensors"
    receipt = REPORT / "training_input_metric.json"
    if folder.exists() and receipt.exists():
        stored = base.read(receipt)
        if stored["sha256"] != shared.sha256(folder) or stored["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("Cached input gradients belong to a different frozen protocol")
        return load_file(folder, device=str(devices[0]))
    device = devices[0]
    model = base.load_standalone(work.PARENT, list(map(str, devices)), 32).requires_grad_(False)
    generator = torch.Generator(device=device).manual_seed(plan["seed"])
    accumulators, diagnostics = {}, {}
    with shared.olmo_layer_rope(model), torch.enable_grad():
        for domain, contexts in plan["fit"].items():
            covariance = None
            for i, ids0 in enumerate(contexts):
                ids = torch.tensor([ids0], device=device)
                x = model.get_input_embeddings()(ids).detach().requires_grad_()
                logits = model(inputs_embeds=x, use_cache=False).logits[0].float()
                probabilities = logits.detach().softmax(dim=-1)
                for draw in range(plan["score_probes_per_window"]):
                    score = sketch.predictive_score(logits, probabilities, generator)
                    gradient, = torch.autograd.grad(score, x, retain_graph=draw + 1 < plan["score_probes_per_window"])
                    g = gradient[0].float()
                    block = g.T @ g
                    if covariance is None:
                        covariance = block
                    else:
                        covariance.add_(block)
                print("End-to-end predictive input derivative", domain, i + 1, len(ids0), flush=True)
                del logits, probabilities, x, score, gradient, g, block
            if covariance is None or not covariance.isfinite().all() or covariance.diagonal().sum() <= 0:
                raise ValueError("Missing input predictive metric data")
            rank_trace = float(covariance.diagonal().sum())
            effective = rank_trace**2 / float(covariance.square().sum())
            diagnostics[domain] = {"trace_unscaled": rank_trace, "effective_rank": effective,
                                   "native_forwards": len(contexts), "input_derivative_sweeps": PROBES * len(contexts)}
            accumulators[domain] = (covariance / covariance.diagonal().mean()).cpu()
            del covariance
    del model
    gc.collect()
    torch.cuda.empty_cache()
    save_file(accumulators, folder)
    shared.save(receipt, {"sha256": shared.sha256(folder), "protocol_sha256": shared.sha256(REPORT / "protocol.json"),
                          "domains": diagnostics})
    return {name: value.to(device) for name, value in accumulators.items()}


def refit(target, metric, rank):
    """Keep the dominant components in whitened coordinates and refit the stored BF16 basis."""
    l = torch.linalg.cholesky(metric)
    whitened = target @ l
    _, eig = torch.linalg.eigh(whitened.T @ whitened)
    directions = eig[:, -rank:].contiguous()
    basis = torch.linalg.solve_triangular(l.T, directions, upper=True).T.contiguous().to(torch.bfloat16)
    projected = basis.float() @ l
    chol = torch.linalg.cholesky(projected @ projected.T)
    coefficients = torch.cholesky_solve((whitened @ projected.T).T, chol).T.to(torch.bfloat16).contiguous()
    if not coefficients.isfinite().all():
        raise ValueError("Nonfinite BF16 context metric factor")
    return basis, coefficients


@torch.inference_mode()
def build(plan, capture_values, device):
    name = REPORT / "construction.json"
    if name.exists():
        previous = base.read(name)
        if previous["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
            raise ValueError("An existing factor bundle belongs to a different protocol")
        return
    start = monotonic()
    manifest = base.read(multi.OUT / MANIFEST)
    names = "embedding_common.safetensors", "embedding_indices.safetensors", "embedding_coefficients.safetensors"
    for name0 in names:
        if shared.sha256(multi.OUT / name0) != manifest["files"][name0]:
            raise ValueError("The frozen four-row representation changed")
    common, indices, factors = (load_file(multi.OUT / f, device=str(device)) for f in names)
    exact = common[work.PREFIX + "weight"]
    previous_coef = factors[work.PREFIX + "coefficients"]
    extras = previous_coef[:, -3:]
    first = common[work.PREFIX + "gain"][:, None]
    rows = torch.cat((indices["parents"][:, None], indices["extra"]), dim=1).long()
    gain = torch.cat((first, extras), dim=1).float()
    raw_anchor = (exact[rows].float() * gain[..., None]).sum(dim=1)
    cfg, overlay = (base.read(work.PARENT / name0) for name0 in ("config.json", "overlay.json"))
    with work.loader.TensorShards(work.PARENT, work.loader.source_index(work.PARENT)) as source:
        teacher = source.weight(work.PREFIX + "weight")[sorted(plan["mask"])].to(device=device, dtype=torch.float32)
        local, *_ = work.first_metric(source, cfg, overlay["projections"], device)
    # Each derivative covariance has mean diagonal one. Their average contributes one additional trace unit.
    context = local + 0.5 * (capture_values["pg19"] + capture_values["wiki"])
    context = 0.5 * (context + context.T)
    errors = {}

    def assess(name0, b, c):
        raw_error = teacher - (F.linear(c, b.T).float() + raw_anchor).to(torch.bfloat16).float()
        errors[name0] = {"first_block_squared": float(((raw_error @ local) * raw_error).sum()),
                         "context_squared": float(((raw_error @ context) * raw_error).sum())}

    assess("four_anchors_reference", common[work.PREFIX + "basis"], previous_coef[:, :-3])
    receipts = {}
    for role, metric in zip(ROLES, (local, context), strict=True):
        basis, coefficients = refit(teacher - raw_anchor, metric, plan["rank"])
        assess(role, basis, coefficients)
        packed = torch.cat((coefficients, extras), dim=-1)
        with patch.object(joint, "BODY", multi.OUT), patch.object(joint, "OUT", OUT / role), patch.object(joint, "ROLE", role):
            receipts[role] = joint.export(plan, manifest, {names[0]: common | {work.PREFIX + "basis": basis},
                                                          names[2]: {work.PREFIX + "coefficients": packed}})
    shared.save(name, {"weights": receipts, "parameters": plan["parameters"], "reconstruction": errors,
                       "protocol_sha256": shared.sha256(REPORT / "protocol.json"), "factor_seconds": monotonic() - start})


def score(plan, role, devices):
    (REPORT / "teacher").mkdir(exist_ok=True)
    work.link(GLOBAL / "teacher" / "fresh_c4.jsonl", REPORT / "teacher" / "fresh_c4.jsonl")
    proof = base.read(REPORT / "construction.json")
    if proof["protocol_sha256"] != shared.sha256(REPORT / "protocol.json"):
        raise ValueError("Candidate checkpoint belongs to a different frozen plan")
    with patch.object(joint, "REPORT", REPORT), patch.object(joint, "OUT", OUT / role), patch.object(joint, "ROLE", role), \
            patch.object(joint, "load_joint", multi.load_multi), patch.object(multi, "ROLE", role):
        joint.score(plan, role, devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "score"))
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--devices", nargs=2, default=("cuda:3", "cuda:7"))
    args = parser.parse_args()
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        mutex = files.enter_context((REPORT / f"{args.role or args.stage}.lock").open("a"))
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices = [torch.device(d) for d in args.devices]
        for gpu in sorted(d.index for d in devices):
            lease = files.enter_context((base.ROOT.parent / f"cuda{gpu}.lease").open("r+"))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_device(devices[0])
        torch.set_float32_matmul_precision("highest")
        plan = lock()
        if args.stage == "build":
            build(plan, capture(plan, devices), devices[0])
        elif args.role:
            score(plan, args.role, devices)
        else:
            parser.error("score requires --role")
