"""Redistribute a fixed Q/K budget by end-to-end next-action sensitivity."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.olmo_rope import olmo_layer_rope
from scripts import eval_olmo3_qk_stagewise_sdpa as canonical
from scripts import olmo3_qk_gain_weighted_budget as weight
from scripts import olmo3_qk_readout_budget as readout
from scripts import score_olmo3_qk_budget_prose as prose
from scripts.ifeval_run import sha, verify, write_json


core = readout.transfer
REPORT = core.REPORT.with_name("physical_compression_transfer_action_exchange")
WORK = core.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
ROLES = ("action_exchange", "local_kl_exchange")
BASELINE = weight.ROLE
SWAPS = 192
CHUNK = 128


def freeze():
    if LOCK.exists():
        plan = core.panel.read(LOCK)
        for filename, digest in plan["pins"].items():
            verify(Path(filename), digest)
        return plan
    archive = readout.freeze()
    baseline_path = weight.REPORT / f"{BASELINE}.json"
    baseline = core.panel.read(baseline_path)
    verify(weight.LOCK, baseline["protocol_sha256"])
    mask_path = weight.REPORT / "mask.json"
    verify(mask_path, baseline["selected_masks_sha256"])
    primary = core.panel.freeze()
    closed = core.closed.freeze(primary)
    legacy = [Path(__file__), Path(readout.__file__), Path(core.__file__),
              Path(canonical.__file__), Path(prose.__file__), readout.LOCK, core.panel.LOCK,
              core.closed.LOCK, prose.LOCK, weight.LOCK, baseline_path, mask_path,
              Path("src/drydistill/query_compact.py"), Path("src/drydistill/olmo_rope.py")]
    plan = {
        "pins": {str(p): sha(p) for p in legacy}, "baseline": baseline, "mask": str(mask_path),
        "inherited": archive["compact"], "dense": archive["dense"], "histories": archive["histories"],
        "compressed_parameters": baseline["parameters"], "row_budget": archive["row_budget"],
        "selection_seed": archive["selection_seed"], "max_swaps": SWAPS, "max_swaps_per_head": 2,
        "code_math_tradeoff": 1.0, "trace_scale_quantile": 0.90,
        "selection": "Forbid every partial plane. Exchange a restored four-row plane with an unrestored "
                     "four-row plane inside the same layer and head. Freeze 192 exchanges based on improvement "
                     "in the code action score less absolute change in the math action score. Use local "
                     "attention KL for the comparison arm on the identical fitting histories and with identical "
                     "head budgets. Refit the same RMS compensation on only the changed layers.",
        "loss": "At the original historical query positions, compare each recorded continuation token to "
                "the current student's strongest competing token. Backpropagate mean softplus of the rival "
                "minus target logit with checkpoint weights frozen. At each attention head project the eventual "
                "loss gradient on each dense four-row rotary plane via its analytic attention-score contribution. "
                "Average within domain after scaling each trace by the 90th percentile absolute eligible-plane "
                "score. Use three fitting histories from each domain. Two check histories are used after masks "
                "are frozen, with rival tokens fixed by the starting model.",
        "evaluation": "Use the previously exposed 16 math and 16 closed-code tasks on identical canonical "
                      "Transformers BF16 SDPA, plus exposed matched historical prose. Report separately the "
                      "generation questions absent from all eight replay histories. No newest holdout material.",
        "batch": primary["batch"], "caps": {"math": primary["caps"]["math"], "code": closed["cap"]},
        "stops": primary["stops"], "cases": {"math": primary["rows"]["math"], "code": closed["rows"]},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def open_model(spec, device):
    location = Path(spec["path"])
    for name, digest in spec["files"].items():
        verify(location / name, digest)
    net = core.load_paired_parent_vocab(location, device).requires_grad_(False)
    if net.dtype != torch.bfloat16 or sum(x.numel() for x in net.parameters()) != spec["parameters"]:
        raise ValueError("Wrong physical BF16 checkpoint")
    return net


def positions(case, device):
    ids = torch.tensor(case["input_ids"], device=device)
    picks = torch.tensor([p for p in case["query_positions"] if p+1 < len(ids)], device=device)
    return ids, picks, ids[picks+1]


def read_logits(net, hidden, picks):
    output = net.model(inputs_embeds=hidden, use_cache=False).last_hidden_state[0, picks]
    return net.lm_head(output).float()


def next_action_loss(logits, expected, rivals=None):
    target = logits.gather(1, expected[:, None])[:, 0]
    if rivals is None:
        rivals = logits.detach().scatter(1, expected[:, None], -torch.inf).argmax(1)
    gap = target - logits.gather(1, rivals[:, None])[:, 0]
    metrics = {"target_top1": int((logits.argmax(1) == expected).sum()),
               "positions": len(expected), "mean_target_minus_rival": float(gap.detach().mean()),
               "contrast_loss": float(F.softplus(-gap.detach()).mean()), "rivals": rivals.tolist()}
    return F.softplus(-gap).mean(), metrics


@torch.no_grad()
def plane_scores(raw, reverse, rope, sliding, scale):
    native_q, native_k, values, ref_q, ref_k = raw
    native_q, native_k = (x[0].float() for x in apply_rotary_pos_emb(native_q, native_k, *rope))
    ref_q, ref_k = (x[0].float() for x in apply_rotary_pos_emb(ref_q, ref_k, *rope))
    values = values[0].float()
    heads, count, width = native_q.shape
    reverse = reverse.reshape(1, count, heads, width).transpose(1, 2)[0].float()
    keys = torch.arange(count, device=values.device)
    action = values.new_zeros((heads, width//2))
    local = torch.zeros_like(action)
    for start in range(0, count, CHUNK):
        end = min(start + CHUNK, count)
        distance = keys[start:end, None] - keys[None, :]
        allowed = distance >= 0
        if sliding is not None:
            allowed &= distance < sliding
        prob = ((native_q[:, start:end] @ native_k.transpose(1, 2))*scale).masked_fill(
            ~allowed, -torch.inf).softmax(-1)
        reference_prob = ((ref_q[:, start:end] @ ref_k.transpose(1, 2))*scale).masked_fill(
            ~allowed, -torch.inf).softmax(-1)
        dprob = reverse[:, start:end] @ values.transpose(1, 2)
        dscores = prob * (dprob - (dprob*prob).sum(-1, keepdim=True))
        for total, deriv in ((action, dscores), (local, (prob-reference_prob)/(heads*count))):
            contributions = ((deriv @ ref_k)*ref_q[:, start:end]).sum(1)
            contributions = -scale * contributions.reshape(heads, 2, width//2).sum(1)
            total += contributions
    return torch.stack((action, local)).cpu().numpy()


def capture(net, case, dense):
    ids, picks, expected = positions(case, net.device)
    count = len(ids)
    heads = net.config.num_attention_heads
    width = net.config.hidden_size//heads
    epsilon = net.config.rms_norm_eps
    result, states, hooks = {}, {}, []

    def split(x):
        return x.detach().reshape(1, count, heads, width).transpose(1, 2)

    @torch.no_grad()
    def begin(module, _args, kwargs):
        planted = []
        source = kwargs["hidden_states"].detach()
        weights = dense[module.layer_idx]
        for matrix, gain in zip(weights[::2], weights[1::2], strict=True):
            x = F.linear(source, matrix).float()
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon)
            planted.append(split(gain*x.bfloat16()))
        states[module.layer_idx] = {"rotary": kwargs["position_embeddings"], "dense": planted}

    def capture_value(layer, key):
        def save(_module, _args, value):
            states[layer][key] = split(value)
        return save

    def capture_response(layer, module):
        def register(_projection, args):
            def reduce(grad):
                state = states.pop(layer)
                axes = (state["q"], state["k"], state["v"], *state["dense"])
                result[layer] = plane_scores(axes, grad, state["rotary"], module.sliding_window, module.scaling)
            args[0].register_hook(reduce)
        return register

    initial = net.get_input_embeddings()(ids[None, :]).detach().requires_grad_()
    with olmo_layer_rope(net):
        try:
            for layer in net.model.layers:
                module = layer.self_attn
                i = module.layer_idx
                hooks.append(module.register_forward_pre_hook(begin, with_kwargs=True))
                for node, name in ((module.q_norm, "q"), (module.k_norm, "k"), (module.v_proj, "v")):
                    hooks.append(node.register_forward_hook(capture_value(i, name)))
                hooks.append(module.o_proj.register_forward_pre_hook(capture_response(i, module)))
            loss, metrics = next_action_loss(read_logits(net, initial, picks), expected)
            loss.backward()
        finally:
            for hook in hooks:
                hook.remove()
    if states or len(result) != len(net.model.layers):
        raise ValueError("Attention action adjoint did not reach every physical layer")
    return np.stack([result[i] for i in range(len(net.model.layers))]), metrics


def rank_exchanges(score, selected, eligible, plan, quota=None):
    code, math = score
    candidates = {}
    for layer, head in np.ndindex(selected.shape[:2]):
        drop = np.flatnonzero(selected[layer, head])
        restore = np.flatnonzero(eligible[layer, head] & ~selected[layer, head])
        if quota is not None and (layer, head) not in quota:
            continue
        pairs = []
        while len(drop) and len(restore) and len(pairs) < plan["max_swaps_per_head"]:
            code_change = code[layer, head, restore, None] - code[layer, head, drop]
            math_change = math[layer, head, restore, None] - math[layer, head, drop]
            gain = code_change - plan["code_math_tradeoff"] * abs(math_change)
            a, b = np.unravel_index(np.argmax(gain), gain.shape)
            pairs.append({"layer": layer, "head": head, "add": int(restore[a]), "remove": int(drop[b]),
                          "gain": float(gain[a, b]), "code": float(code_change[a, b]),
                          "math": float(math_change[a, b])})
            drop, restore = np.delete(drop, b), np.delete(restore, a)
        candidates[layer, head] = pairs
    if quota is not None:
        answer = [item for key, n in sorted(quota.items()) for item in candidates[key][:n]]
    else:
        answer = sorted((r for values in candidates.values() for r in values),
                        key=lambda r: (-r["gain"], r["layer"], r["head"], r["add"], r["remove"]))[:plan["max_swaps"]]
        if any(r["gain"] <= 0 for r in answer):
            raise ValueError("Frozen action dose cannot be filled with positive guarded swaps")
    if len(answer) != plan["max_swaps"]:
        raise ValueError("Unfilled matched head exchange quota")
    return answer


@torch.no_grad()
def check_actions(net, cases, fixed=None):
    summary = {}
    with olmo_layer_rope(net):
        for case in cases:
            ids, picks, expected = positions(case, net.device)
            logits = read_logits(net, net.get_input_embeddings()(ids[None, :]), picks)
            rivals = torch.tensor(fixed[case["id"]]["rivals"], device=net.device) if fixed else None
            _, summary[case["id"]] = next_action_loss(logits, expected, rivals)
    return summary


@torch.no_grad()
def write_candidates(plan, dense, changes, selected, inherited, config):
    start = Path(plan["baseline"]["path"])
    physical = load_file(start / "model.safetensors")
    parents = [load_file(start / name) for name in core.AUX]
    for role, edits in changes.items():
        chosen = selected.copy()
        for r in edits:
            l, h = r["layer"], r["head"]
            if not chosen[l, h, r["remove"]] or chosen[l, h, r["add"]]:
                raise ValueError("The selected edits overlap")
            chosen[l, h, r["remove"]] = False
            chosen[l, h, r["add"]] = True
        if not (chosen.sum(-1) == selected.sum(-1)).all():
            raise ValueError("Physical head row budgets differ")
        groups = [{"layer": int(l), "head": int(h), "plane": int(i)} for l, h, i in np.argwhere(chosen)]
        masks = readout.restored_masks(inherited, groups, config["num_attention_heads"])
        spec = core.panel.read(start / "config.json")
        mapping = core.panel.read(start / "mapping.json")
        tensors = dict(physical)
        changed = []
        for layer in sorted({r["layer"] for r in edits}):
            for side, matrix, gain, keep in zip(("q", "k"), dense[layer][::2], dense[layer][1::2],
                                                masks[layer], strict=True):
                j = int(side == "k")
                shape = spec[readout.PROJECTION_CONFIGS[side]][layer]
                w, g, coords = readout.query_weights(matrix, gain, ~keep, shape["rank"],
                                                    plan["selection_seed"] + 2*layer + j, shape["diagonal"])
                if coords.numel() != len(shape["keep"]):
                    raise ValueError("The replacement changed an individual Q/K projection width")
                spec[readout.PROJECTION_CONFIGS[side]][layer] = shape | {"keep": coords.tolist()}
                name = f"model.layers.{layer}.self_attn.{side}"
                for key, value in ((f"{name}_proj.weight", w), (f"{name}_norm.weight", g)):
                    if tensors[key].shape != value.shape:
                        raise ValueError("The replacement changed a physical weight shape")
                    tensors[key] = value.cpu()
                    changed.append(key)
        fit = [r for r in plan["histories"] if r["role"] == "fit"]
        metadata = {"archived_calibration_tokens": sum(len(r["input_ids"]) for r in fit),
                    "model_forwards": len(fit), "gradient_evaluations": len(fit),
                    "changed_tensors": changed, "selected_masks_sha256": sha(REPORT / "exchanges.json"),
                    "identical_parameter_count": True, "archived_validation_used_for_masks": False}
        with patch.multiple(core, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
            core.record_package(role, tensors, parents, spec, mapping, start, metadata, plan)


def build(plan, device):
    baseline = plan["baseline"]
    config = core.panel.read(Path(plan["inherited"]["path"]) / "config.json")
    with ExitStack() as stack:
        readers = core.readers(stack, Path(plan["dense"]["path"]), plan["dense"]["shards"])
        dense, inherited = readout.layer_payload(readers, config, device)
    heads = config["num_attention_heads"]
    eligible = np.stack([(~(q|k)).view(heads, 2, -1).all(1).cpu().numpy() for q, k in inherited])
    selected = np.zeros_like(eligible)
    for r in core.panel.read(Path(plan["mask"]))["groups"]:
        selected[r["layer"], r["head"], r["plane"]] = True
    if not eligible[selected].all() or int(selected.sum())*4 != plan["row_budget"]:
        raise ValueError("Baseline does not consist exclusively of physical four-row restores")
    net = open_model(baseline, device)
    fit = [r for r in plan["histories"] if r["role"] == "fit"]
    checks = [r for r in plan["histories"] if r["role"] == "check"]
    scores, fit_metrics = {}, {}
    for case in fit:
        values, metrics = capture(net, case, dense)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite action or attention sensitivity on archived case {case['id']}")
        scales = np.quantile(abs(values.transpose(1, 0, 2, 3)[:, eligible]), plan["trace_scale_quantile"], axis=1)
        scores[case["id"]] = values/np.maximum(scales[None, :, None, None], 1e-12)
        fit_metrics[case["id"]] = metrics
        print(case["domain"], case["id"], "backward completed", metrics["contrast_loss"], flush=True)
    domain_scores = np.stack([np.mean([scores[r["id"]] for r in fit if r["domain"] == domain], 0)
                              for domain in ("code", "math")]).transpose(2, 0, 1, 3, 4)
    action = rank_exchanges(domain_scores[0], selected, eligible, plan)
    quota = Counter((r["layer"], r["head"]) for r in action)
    control = rank_exchanges(domain_scores[1], selected, eligible, plan, quota)
    changes = dict(zip(ROLES, (action, control), strict=True))
    write_json(REPORT/"exchanges.json", {"protocol_sha256": sha(LOCK), "changes": changes,
                                        "heads": len(quota), "fit_action_metrics": fit_metrics})
    fixed = check_actions(net, checks)
    del net
    write_candidates(plan, dense, changes, selected, inherited, config)
    del dense
    result = {BASELINE: fixed}
    for role in ROLES:
        model = open_model(core.panel.read(REPORT/f"{role}.json"), device)
        result[role] = check_actions(model, checks, fixed)
        del model
    write_json(REPORT/"action_check.json", {"protocol_sha256": sha(LOCK), "arms": result})
    print("fixed check", {k: {i: v["contrast_loss"] for i,v in r.items()} for k,r in result.items()}, flush=True)


def specification(plan, role):
    if role == BASELINE:
        return plan["baseline"]
    item = core.panel.read(REPORT/f"{role}.json")
    verify(LOCK, item["protocol_sha256"])
    return item


def evaluate(plan, role, device):
    with patch.multiple(canonical, REPORT=REPORT, WORK=WORK, LOCK=LOCK):
        canonical.evaluate(plan | {"models": {role: specification(plan, role)}}, role, device)


def score(plan, role, device):
    old = prose.freeze()
    with patch.multiple(prose, LOCK=LOCK, REPORT=REPORT):
        prose.score(old | {"models": old["models"] | {role: specification(plan, role)}}, role, device)


def compare(plan):
    names = (*ROLES, BASELINE)
    rng = np.random.default_rng(198041)
    known = {r["id"] for r in plan["histories"]}
    contrasts = [(ROLES[0], BASELINE), (ROLES[1], BASELINE), ROLES]
    result, paired = {}, {}
    for domain in ("math", "code"):
        trials = {}
        for role in names:
            raw = core.panel.read(WORK/f"{role}_{domain}.json")
            verify(LOCK, raw["protocol_sha256"])
            trials[role] = {r["id"]: r for r in raw["rows"]}
        ids = [r["id"] for r in plan["cases"][domain]]
        if any(set(r) != set(ids) for r in trials.values()):
            raise ValueError("Unmatched generation inputs")
        result[domain] = {}
        for key, subset in (("all", ids), ("outside_replays", [i for i in ids if i not in known])):
            strict = {k: np.array([int(rows[i]["strict"]) for i in subset]) for k, rows in trials.items()}
            indices = rng.integers(len(subset), size=(10000, len(subset)))
            pairs = {}
            for a, b in contrasts:
                delta = (strict[a]-strict[b])*100
                pairs[f"{a}_vs_{b}"] = {"delta_pp": float(delta.mean()),
                                       "ci95_pp": np.quantile(delta[indices].mean(1), [.025, .975]).tolist(),
                                       "gain": [i for i, d in zip(subset, delta, strict=True) if d > 0],
                                       "loss": [i for i, d in zip(subset, delta, strict=True) if d < 0]}
            result[domain][key] = {"n": len(subset), "strict": {k: int(x.sum()) for k, x in strict.items()},
                                   "pairs": pairs}
        paired[domain] = {k: sha(WORK/f"{k}_{domain}.json") for k in names}
    write_json(REPORT/"paired_dev.json", {"protocol_sha256": sha(LOCK), "domains": result, "raw_hashes": paired})
    print({k: r["all"]["strict"] for k, r in result.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("build", "evaluate", "score", "compare"))
    cli.add_argument("--role", choices=(*ROLES, BASELINE), default=ROLES[0])
    cli.add_argument("--gpu", type=int, default=0)
    options = cli.parse_args()
    plan = freeze()
    if options.operation == "compare":
        compare(plan)
    else:
        with (core.panel.WORK.parent/f"cuda{options.gpu}.lease").open("r+") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            device = torch.device(f"cuda:{options.gpu}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if options.operation == "build":
                build(plan, device)
            elif options.operation == "evaluate":
                evaluate(plan, options.role, device)
            else:
                score(plan, options.role, device)
