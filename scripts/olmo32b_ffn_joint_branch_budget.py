"""Use actual within-layer FFN cancellation to choose the fixed 32B removal masks."""

import argparse
import fcntl
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import olmo32b_value_ffn_hybrid as prior
import torch
from tokenizers import Tokenizer

base, release = prior.base, prior.release
REPORT = base.REPORT / "jvp_ffn_joint_mask_120"
OUT = base.OUT / "jvp_ffn_joint_mask_120"
ROLES = ("independent_energy", "joint_energy")
MAX_SWAPS = 32


def branch_gram(a, y, w, g, epsilon):
    """Inner products of actual RMSNorm Jacobian responses for all candidate pairs."""
    radius = (y.square().mean(-1, keepdim=True) + epsilon).rsqrt()
    u = a * radius
    b = u * ((y @ w) * radius.square() / y.shape[-1])
    wg = w * g[:, None]
    yg = y * g
    cross = b.mT @ (u * (yg @ wg))
    projected = b * yg.norm(dim=-1, keepdim=True)
    score = (u.mT @ u) * (wg.mT @ wg) - cross - cross.mT + projected.mT @ projected
    return (score + score.mT) * 0.5


def swap_masks(documents, start, limit):
    selected = start.clone()
    diagonal = documents.diagonal(dim1=-2, dim2=-1)
    initial = torch.einsum("bxy,x,y->b", documents, selected.float(), selected.float())

    def objective(cost):
        return cost.mean(0) + 0.5 * cost.amax(0)

    history = [float(objective(initial))]
    touched = torch.zeros_like(start)
    for _ in range(limit):
        add = (~selected & ~touched).nonzero().flatten()
        remove = (selected & ~touched).nonzero().flatten()
        if not len(add) or not len(remove):
            break
        active = documents @ selected.float()
        current = (active * selected).sum(-1)
        change = (2 * (active[:, None, add] - active[:, remove, None])
                  + diagonal[:, None, add] + diagonal[:, remove, None]
                  - 2 * documents[:, remove[:, None], add])
        candidates = objective(current[:, None, None] + change)
        position = int(candidates.argmin())
        score = float(candidates.flatten()[position])
        if score >= history[-1] * (1 - 1e-7):
            break
        i, j = divmod(position, len(add))
        previous, new = remove[i], add[j]
        selected[previous], selected[new] = False, True
        touched[previous], touched[new] = True, True
        history.append(score)
    if selected.sum() != start.sum():
        raise ValueError("A coordinated swap changed the native FFN width")
    return selected, history


def freeze(devices):
    baseline_dir = prior.REPORT
    baseline_file = baseline_dir / "result.json"
    role = "all_ffn"
    construction = release.read(baseline_dir / "construction.json")[role]["ffn"]
    results = release.read(baseline_file)["roles"][role]["development"]
    score_paths = {name: baseline_dir / role / "development" / f"{name}.jsonl" for name in results}
    if any(base.sha256(path) != results[k]["scores_sha256"] for k, path in score_paths.items()):
        raise ValueError("The physical equal-width scorer changed")
    plan_file = baseline_dir / "protocol.json"
    source = base.REPORT / "protocol.json"
    pins = (Path(__file__), Path(prior.__file__), plan_file, source, baseline_file,
            baseline_dir / "construction.json", release.DEFAULT_PACKAGE / "standalone.json")
    previous = release.read(plan_file)
    plan = {"devices": list(map(str, devices)), "split": 32, "roles": list(ROLES), "parameters": previous["parameters"],
            "control_scores": {k: str(p) for k, p in score_paths.items()}, "baseline_removal": construction["placement"],
            "sources_sha256": {str(p): base.sha256(p) for p in pins}, "books": previous["books"],
            "method": "Replay four archived 512-token training windows and two existing 2048-token training books "
                      "on the qualified parent. Preserve all physical widths of the 4.338% all-FFN candidate. "
                      "At each changed layer include the current removed indices and an equal number of still-live "
                      "indices selected by the existing per-channel calibration estimate. In a second replay of the same "
                      "unique positions build true pairwise RMSNorm-Jacobian inner products. Compare an independent-energy "
                      "mask using the same diagonal with one allowing cross terms. Both minimize mean plus half the "
                      "worst document's quadratic removal cost via exact finite swaps, at most min(width/4,32). "
                      "No loss backpropagation, weight refit, new training text, or development-based selection.",
            "gates": "Actual BF16 slices on the fixed complete teacher-paired development; both +2% upper bounds "
                     "must pass before the three original independent holdouts may run."}
    REPORT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = REPORT / "protocol.json"
    if lock.exists() and release.read(lock) != plan:
        raise ValueError("The equal-width correlated budget experiment changed")
    if not lock.exists():
        base.save(lock, plan)
    return release.read(source), plan


def shortlist(model, windows, existing, device):
    measured = prior.collect_ffn(model, windows, existing, device)
    pools, start = {}, {}
    for i, record in existing.items():
        samples = torch.stack(measured[i])
        risk = samples.mean(0) + 0.5 * samples.amax(0)
        taken = torch.tensor(record["removed"], dtype=torch.int64)
        cost = risk.clone()
        cost[taken] = torch.inf
        peers = cost.argsort(stable=True)[:len(taken)]
        pools[i] = torch.cat((taken, peers))
        start[i] = torch.arange(2 * len(taken)) < len(taken)
    return pools, start


def collect_pairwise(model, windows, pools, device):
    samples = {i: [] for i in pools}

    def capture(i, indices, module, args, output):
        activations = args[0].flatten(0, 1).index_select(-1, indices).float()
        raw = output.flatten(0, 1).float()
        candidates = module.weight.index_select(1, indices).float()
        rms = model.model.layers[i].post_feedforward_layernorm
        matrix = branch_gram(activations, raw, candidates, rms.weight.float(), rms.variance_epsilon) / len(raw)
        if not matrix.isfinite().all():
            raise ValueError("Native pairwise FFN tangent metric is not finite")
        samples[i].append(matrix.cpu())

    with ExitStack() as hooks:
        for i, ids in pools.items():
            proj = model.model.layers[i].mlp.down_proj
            callback = partial(capture, i, ids.to(proj.weight.device))
            hooks.callback(proj.register_forward_hook(callback).remove)
        for doc in windows:
            model.model(input_ids=torch.tensor([doc], device=device), use_cache=False)
            print("Measured actual pairwise FFN response", len(doc), flush=True)
    return samples


@torch.inference_mode()
def run(devices):
    reference, plan = freeze(devices)
    torch.cuda.set_device(devices[0])
    torch.set_float32_matmul_precision("highest")
    model = release.load_standalone(release.DEFAULT_PACKAGE, plan["devices"], plan["split"])
    tokenizer = Tokenizer.from_file(str(release.DEFAULT_PACKAGE / "tokenizer.json"))
    windows = reference["calibration"]["frozen_input_tokens"] + [book["ids"] for book in plan["books"]]
    existing = {int(i): value for i, value in plan["baseline_removal"].items()}
    results = {}
    with prior.shared.olmo_layer_rope(model):
        started = monotonic()
        pools, start = shortlist(model, windows, existing, devices[0])
        actual = collect_pairwise(model, windows, pools, devices[0])
        chosen, evidence, builds = {r: {} for r in ROLES}, {}, {}
        for i, documents in actual.items():
            matrix = torch.stack(documents).to(devices[0])
            mask_start = start[i].to(devices[0])
            evidence[i] = {}
            for role, cost in zip(ROLES, (torch.diag_embed(matrix.diagonal(dim1=-1, dim2=-2)), matrix), strict=True):
                mask, history = swap_masks(cost, mask_start, min(MAX_SWAPS, len(pools[i]) // 8))
                chosen[role][i] = pools[i][mask.cpu()].tolist()
                indicator = mask.float()
                evidence[i][role] = {"swaps": len(history) - 1, "optimizer_history": history,
                    "actual_joint_per_doc": torch.einsum("bxy,x,y->b", matrix, indicator, indicator).tolist()}
        for role, removal in chosen.items():
            with patch.object(prior, "OUT", OUT):
                builds[role] = prior.export_ffn(model, removal, role)
        base.save(REPORT / "construction.json", {"roles": builds, "per_layer": evidence,
                                                 "capture_and_export_seconds": monotonic() - started})
        for role, receipt in builds.items():
            with prior.installed_ffn(model, receipt, plan["parameters"]), patch.object(base, "REPORT", REPORT):
                dev = base.evaluate(model, tokenizer, reference, role, "development")
                admitted = all(x["passes_2pct"] for x in dev.values())
                hold = base.evaluate(model, tokenizer, reference, role, "holdout") if admitted else None
            comparisons = {k: base.compare(Path(plan["control_scores"][k]), REPORT / role / "development" /
                                           f"{k}.jsonl") for k in dev}
            results[role] = {"development": dev, "holdout": hold, "equal_width_compare": comparisons,
                             "passes_language_gate": hold is not None and all(x["passes_2pct"] for x in hold.values())}
            base.save(REPORT / "result.json", {"protocol_sha256": base.sha256(REPORT / "protocol.json"), "roles": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs=2, type=int, default=(3, 7))
    args = parser.parse_args()
    if len(set(args.devices)) != 2:
        parser.error("Choose two distinct GPUs")
    torch.set_num_threads(6)
    with ExitStack() as locks:
        for index in sorted(args.devices):
            lock = locks.enter_context((release.ROOT.parent / f"cuda{index}.lease").open("r+"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run([torch.device(f"cuda:{i}") for i in args.devices])
