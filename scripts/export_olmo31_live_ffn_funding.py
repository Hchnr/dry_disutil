"""Replace part of the fixed FFN cuts using self-rollout responses at equal budget."""

import argparse
import fcntl
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from drydistill.olmo_independent_qk_residual import FACTOR_FILE, load_independent_qk_residual
from drydistill.olmo_rope import olmo_layer_rope
from scripts import capture_olmo31_live_ffn_funding as live
from scripts.ifeval_run import sha, verify

REPORT, WORK = live.REPORT, live.WORK
ROLE = "global_independent_live_ffn_funded_rows"
LOCK, MASK, RECEIPT = (REPORT / f"{name}.json" for name in ("funding_protocol", "funding_selection", "checkpoint"))
NATIVE = live.artifact.local.NATIVE
READ, WRITE = live.READ, live.WRITE
PARTS = ("gate", "up", "down")
PHASES = ("prompt", "early_answer", "late_answer")
POSITIONS = 32


def freeze():
    if LOCK.exists():
        result = READ(LOCK)
        for path, digest in result["pins"].items():
            verify(path, digest)
        return result
    live_plan, _ = live.freeze()
    bundle = READ(live.artifact.local.LOCK)
    cuts_path = live.artifact.local.DENSE_ROWS_CHECK
    donor = READ(cuts_path)
    verify(cuts_path.with_name("protocol.json"), donor["protocol_sha256"])
    old = [row["removed_current_ffn_channels"] for row in donor["layers"]]
    if len(old) != 32 or any(len(set(x)) != 64 or x != sorted(x) for x in old):
        raise ValueError("Expected the archived 64 stable channel indices at each layer")
    paths = (Path(__file__), live.LOCK, Path(live.__file__), live.artifact.LOCK, live.artifact.RECEIPT,
             live.artifact.local.LOCK, cuts_path, cuts_path.with_name("protocol.json"))
    plan = {
        "pins": {str(p): sha(p) for p in paths}, "role": ROLE, "incumbent": live_plan["model"],
        "original_full_ffn": bundle["source_action"], "original_cuts": old,
        "slots_per_layer": 64, "max_replacements_per_layer": 16, "low_cost_kept_shortlist": 256,
        "anchor_count_per_episode_phase": POSITIONS, "code_weight": .65, "math_weight": .35,
        "max_negative_phase_benefit_fraction_per_swap": .01, "phases": list(PHASES),
        "scope": "Replay incumbent self-generated development sequences and estimate the squared output "
                 "contribution of every original FFN channel after the actual post-FFN RMS Jacobian. "
                 "Use the prompt, the start of the generated answer, and the end of the generated answer "
                 "as equally weighted strata within each domain. Normalize energy per anchor. Retain the "
                 "incumbent factor sidecar, all other tensors and dimensions exactly. Greedily replace at "
                 "most sixteen of the sixty-four original cuts per layer, only if both domain surrogates "
                 "improve and the worst phase deterioration per pair is bounded. Fit using only the "
                 "preassigned fit episodes; show disjoint audit surrogates and native outcomes without "
                 "using them to choose a checkpoint. No gradient updates, label-selected trajectories or "
                 "external outcomes in selection.",
    }
    WRITE(LOCK, plan)
    return plan


def name(layer, p):
    return f"model.layers.{layer}.mlp.{p}_proj.weight"


def mask_ids(n, cut):
    indices = torch.ones(n, dtype=torch.bool)
    indices[cut] = False
    return indices.nonzero(as_tuple=True)[0]


def anchor_lists(prompt_length, answer_length, device):
    boundary = prompt_length - 1
    middle = boundary + max(1, answer_length // 2)
    end = boundary + max(1, answer_length)
    # Last input token predicts the first generated token. Even a cap or immediate EOS is included.
    windows = ((0, prompt_length), (boundary, middle), (min(end - 1, middle), end))
    return [torch.linspace(lo, hi - 1, min(hi - lo, POSITIONS), device=device).long().unique()
            for lo, hi in windows]


def rms_channel_energy(a, y, downs, gain, eps, static_energy=None):
    """Per-token squared Euclidean norm of J_RMS(y) times each channel contribution."""
    square_g = gain.float().square()
    y = y.float()
    variance = y.square().mean(-1, keepdim=True) + eps
    weighted_y = y * square_g
    proj = (y @ downs) / (y.shape[-1] * variance)
    static = square_g @ downs.square() if static_energy is None else static_energy
    metric = static[None] - 2 * proj * (weighted_y @ downs)
    metric = metric + proj.square() * (weighted_y * y).sum(-1, keepdim=True)
    return a.float().square() * (metric.clamp_min(0) / variance)


class LayerBook:
    def __init__(self, gate, up, down, norm):
        self.gate = gate
        self.up = up
        self.down = down.float()
        self.norm = norm
        self.static_energy = norm.weight.float().square() @ self.down.square()
        self.score = {name: torch.zeros((3, len(gate)), device=gate.device, dtype=torch.float64)
                      for name in ("fit", "audit")}

    def observe(self, module, args, output, phases, split):
        x = torch.cat([args[0][0, ix] for ix in phases])
        y = torch.cat([output[0, ix] for ix in phases]).float()
        act = module.act_fn(F.linear(x, self.gate)) * F.linear(x, self.up)
        each = rms_channel_energy(act, y, self.down, self.norm.weight, self.norm.variance_epsilon,
                                  self.static_energy)
        if not each.isfinite().all():
            raise FloatingPointError("Nonfinite local RMS-Jacobian channel energy")
        scaled = each.double() / each.double().sum(-1, keepdim=True).clamp_min(1e-30)
        for j, phase in enumerate(scaled.split([len(ix) for ix in phases])):
            self.score[split][j] += phase.mean(0)


@torch.inference_mode()
def profile(plan, domain, gpu):
    output = REPORT / f"{domain}_profile.json"
    raw = WORK / f"{domain}_norm_scores.safetensors"
    if output.exists():
        saved = READ(output)
        verify(LOCK, saved["funding_sha256"])
        verify(raw, saved["scores_sha256"])
        return
    cap, splits = live.freeze()
    captured = REPORT / f"{domain}_trajectories.json"
    receipt = READ(captured)
    verify(live.LOCK, receipt["protocol_sha256"])
    verify(receipt["raw"], receipt["raw_sha256"])
    trajectories = READ(receipt["raw"])
    chart = cap["settings"][domain]
    source = plan["original_full_ffn"]
    sparse = Path(plan["incumbent"]["path"])
    dense = Path(source["path"]) / "model.safetensors"
    verify(dense, source["shards"][dense.name])
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    lease = NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    phase_counts, forwards = {}, 0
    with lease.open("a") as lock, safe_open(dense, framework="pt", device=str(device)) as full:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = load_independent_qk_residual(sparse, device).requires_grad_(False)
        observed = [x for x in model.model.layers]
        books, context = [], {"used": None, "split": None}
        with ExitStack() as hooks:
            hooks.enter_context(olmo_layer_rope(model))
            for i, block in enumerate(observed):
                gate, up, down = (full.get_tensor(name(i, part)) for part in PARTS)
                old = mask_ids(len(gate), plan["original_cuts"][i]).to(device)
                for w, part, axis in zip((gate, up, down), PARTS, (0, 0, 1), strict=True):
                    anchor = getattr(block.mlp, f"{part}_proj").weight
                    if not anchor.equal(w.index_select(axis, old)):
                        raise ValueError("Incumbent FFN is not the audited original ordered cut")
                book = LayerBook(gate, up, down, block.post_feedforward_layernorm)
                books.append(book)

                def observe(m, args, result, b=book):
                    b.observe(m, args, result, context["used"], context["split"])

                hooks.enter_context(block.mlp.register_forward_hook(observe))
            for split, rows in splits[domain].items():
                counts = [0] * len(PHASES)
                for row, path in zip(rows, trajectories[split], strict=True):
                    if row["id"] != path["id"]:
                        raise ValueError("The native path is from a different episode")
                    prompt, tokens = row["input_ids"], path["tokens"]
                    if len(tokens) > chart["shape"]["cap"]:
                        raise ValueError("The path exceeds the native frozen cap")
                    episode = torch.tensor([prompt + tokens], device=device)
                    phases = anchor_lists(len(prompt), len(tokens), device)
                    counts = [x + len(phase) for x, phase in zip(counts, phases, strict=True)]
                    context.update(split=split, used=phases)
                    model.model(input_ids=episode, use_cache=False)
                    forwards += 1
                phase_counts[split] = counts
                print(domain, split, len(rows), counts, flush=True)
        arrays = {f"{part}.{i}": b.score[part].cpu() / len(splits[domain][part])
                  for i, b in enumerate(books) for part in splits[domain]}
    save_file(arrays, raw)
    raw.chmod(0o600)
    WRITE(output, {"funding_sha256": sha(LOCK), "capture_sha256": sha(captured),
                   "scores": str(raw), "scores_sha256": sha(raw), "actual_replays": forwards,
                   "phase_anchor_counts": phase_counts})


def choose_swaps(code, math, old, plan):
    live_ids = mask_ids(code.shape[1], old)
    score = torch.cat((code, math))
    score = score / score[:, old].sum(-1, keepdim=True).clamp_min(1e-30)
    average = score.reshape(2, 3, -1).mean(1)
    weighted = plan["code_weight"] * average[0] + plan["math_weight"] * average[1]
    shortlist = live_ids[weighted[live_ids].argsort(stable=True)[:plan["low_cost_kept_shortlist"]]]
    gains = score[:, old, None] - score[:, None, shortlist]
    domain = gains.reshape(2, 3, len(old), len(shortlist)).mean(1)
    valid = (domain > 0).all(dim=0) & (gains >= -plan["max_negative_phase_benefit_fraction_per_swap"]).all(dim=0)
    values = (plan["code_weight"] * domain[0] + plan["math_weight"] * domain[1]).masked_fill(~valid, -torch.inf)
    swaps = []
    for _ in range(plan["max_replacements_per_layer"]):
        i = int(values.argmax())
        a, b = divmod(i, len(shortlist))
        if not torch.isfinite(values[a, b]):
            break
        swaps.append([int(old[a]), int(shortlist[b])])
        values[a, :] = -torch.inf
        values[:, b] = -torch.inf
    restored, removed = ({x[0] for x in swaps}, {x[1] for x in swaps})
    cut = sorted((set(old.tolist()) - restored) | removed)
    if len(cut) != plan["slots_per_layer"]:
        raise AssertionError("Channel swaps cannot change layer capacity")
    return swaps, cut


def fit(plan):
    if MASK.exists():
        verify(LOCK, READ(MASK)["funding_sha256"])
        return READ(MASK)
    data, pins = {}, {}
    for domain in live.VIEWS:
        file = REPORT / f"{domain}_profile.json"
        receipt = READ(file)
        verify(LOCK, receipt["funding_sha256"])
        verify(receipt["scores"], receipt["scores_sha256"])
        verify(REPORT / f"{domain}_trajectories.json", receipt["capture_sha256"])
        data[domain] = load_file(receipt["scores"])
        pins[str(file)] = sha(file)
    record = []
    for i, old_cut in enumerate(plan["original_cuts"]):
        swaps, cut = choose_swaps(data["code"][f"fit.{i}"], data["math"][f"fit.{i}"],
                                   torch.tensor(old_cut), plan)
        diagnostics = {}
        for d, domain in data.items():
            diagnostics[d] = {}
            for split in ("fit", "audit"):
                scores = domain[f"{split}.{i}"]
                before, after = scores[:, old_cut].sum(-1), scores[:, cut].sum(-1)
                diagnostics[d][split] = {"before": before.tolist(), "after": after.tolist(),
                                          "relative_change": (after / before.clamp_min(1e-30) - 1).tolist()}
        record.append({"layer": i, "removed_channels": cut, "swap_restored_removed": swaps,
                       "phase_surrogate": diagnostics})
    out = {"funding_sha256": sha(LOCK), "pins": pins, "layers": record,
           "swap_count": sum(len(x["swap_restored_removed"]) for x in record)}
    WRITE(MASK, out)
    print(MASK, out["swap_count"], flush=True)
    return out


@torch.inference_mode()
def export(plan, mask):
    with (WORK / "export.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if RECEIPT.exists():
            receipt = READ(RECEIPT)
            verify(LOCK, receipt["protocol_sha256"])
            verify(MASK, receipt["selection_sha256"])
            return
        incumbent, source = plan["incumbent"], plan["original_full_ffn"]
        candidate = Path(incumbent["path"])
        action = Path(source["path"]) / "model.safetensors"
        for n, sha256 in (incumbent["metadata"] | incumbent["shards"]).items():
            verify(candidate / n, sha256)
        verify(action, source["shards"][action.name])
        if not mask["swap_count"]:
            raise ValueError("No admissible live-path budget swaps")
        original = load_file(candidate / "model.safetensors")
        state = original.copy()
        changed = []
        with safe_open(action, framework="pt", device="cpu") as full:
            for layer in mask["layers"]:
                i = layer["layer"]
                if not layer["swap_restored_removed"]:
                    continue
                width = len(full.get_tensor(name(i, "up")))
                keep = mask_ids(width, layer["removed_channels"])
                for part, axis in zip(PARTS, (0, 0, 1), strict=True):
                    key = name(i, part)
                    tensor = full.get_tensor(key).index_select(axis, keep).contiguous()
                    if tensor.shape != state[key].shape or tensor.dtype != state[key].dtype:
                        raise ValueError("Funding intervention changed storage shape or dtype")
                    state[key] = tensor
                    changed.append(key)
        target = WORK / ROLE
        with TemporaryDirectory(prefix=".new-", dir=WORK) as tmp:
            stage = Path(tmp) / ROLE
            stage.mkdir(mode=0o700)
            for path in candidate.iterdir():
                if path.is_file() and path.name != "model.safetensors":
                    shutil.copyfile(path, stage / path.name)
            verify(stage / FACTOR_FILE, incumbent["shards"][FACTOR_FILE])
            save_file(state, stage / "model.safetensors", metadata={"format": "pt"})
            with safe_open(stage / "model.safetensors", framework="pt", device="cpu") as reopened:
                if set(reopened.keys()) != set(original) or not all(
                    reopened.get_tensor(k).view(torch.uint8).equal(v.view(torch.uint8))
                    for k, v in original.items() if k not in changed
                ):
                    raise ValueError("A protected model tensor changed")
            shards = {"model.safetensors": sha(stage / "model.safetensors"), FACTOR_FILE: incumbent["shards"][FACTOR_FILE]}
            candidate_report = NATIVE.model_record(
                {"path": stage, "shards": shards, "parameters": incumbent["parameters"]}
            )
            model = load_independent_qk_residual(stage, "cpu")
            if sum(x.numel() for x in model.parameters()) != incumbent["parameters"]:
                raise ValueError("Cold-loaded parameter count changed")
            del model
            stage.rename(target)
        receipt = {"protocol_sha256": sha(LOCK), "selection_sha256": sha(MASK),
                   "models": {ROLE: candidate_report | {"path": str(target)}},
                   "changed_ffn_tensors": changed, "swap_count": mask["swap_count"],
                   "same_factor_bytes": True, "same_all_non_ffn_bytes": True,
                   "exact_incumbent_parameter_count": True, "cpu_native_cold_reload": True}
        WRITE(RECEIPT, receipt)
        print(RECEIPT, sha(RECEIPT), incumbent["parameters"], mask["swap_count"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "profile", "select", "export"))
    p.add_argument("--domain", choices=tuple(live.VIEWS))
    p.add_argument("--gpu", type=int, choices=(4, 5))
    args = p.parse_args()
    torch.set_num_threads(4)
    plan = freeze()
    if args.stage == "profile":
        if args.domain is None or args.gpu is None:
            p.error("Pass one fixed profile domain and assigned GPU")
        profile(plan, args.domain, args.gpu)
    elif args.stage == "select":
        fit(plan)
    elif args.stage == "export":
        export(plan, fit(plan))
    else:
        print(LOCK, sha(LOCK), flush=True)
