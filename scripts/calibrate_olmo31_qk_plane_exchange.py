"""Rank equal-budget RoPE plane exchanges on fixed development trajectories."""

import argparse
import fcntl
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.width_search import load_variable
from scripts import capture_olmo31_projected_math_transport_guard as math_data
from scripts import eval_olmo31_native_math_holdout as native
from scripts import export_olmo31_math31_tail5098 as parent
from scripts import fit_olmo31_projected_math_margin_transport as margin
from scripts.ifeval_run import sha, verify, write_json

REPORT = parent.REPORT / "plane_exchange"
WORK = parent.WORK / "plane_exchange"
LOCK, INPUTS, MASKS = REPORT / "protocol.json", WORK / "inputs.json", REPORT / "exchanges.json"
DOMAINS = ("math", "code")
SOURCE_ROLES = ("tail_qk_action_exchange", "tail_qk_kl_exchange")
READ = parent.READ


def cohort(rows, observed, domain, fits, audits, cap):
    paths = {}
    for group in sorted(observed):
        by_id = {x["id"]: x["input_ids"] for x in rows[group]}
        for item in observed[group]:
            if item["strict"] and item["finish"] == "eos" and not item.get("interventions"):
                prompt, answer = by_id[item["id"]], item["tokens"]
                if len(answer) >= 32 and len(prompt) <= cap - 32:
                    paths.setdefault(item["id"], {"prompt_count": len(prompt), "ids": (prompt + answer)[:cap]})
    order = sorted(paths, key=lambda x: hashlib.sha256(f"plane-exchange-v1/{domain}/{x}".encode()).digest())
    if len(order) < fits + audits:
        raise ValueError(f"Insufficient complete archived {domain} development histories")
    return [{**paths[item], "use": "fit" if i < fits else "audit", "slot": i,
             "source_id_sha256": hashlib.sha256(item.encode()).hexdigest()}
            for i, item in enumerate(order[:fits + audits])]


def freeze():
    if LOCK.exists():
        plan = READ(LOCK)
        for p, h in plan["pins"].items():
            verify(p, h)
        verify(INPUTS, plan["input_sha256"])
        return plan
    physical = READ(parent.RECEIPT)
    verify(parent.LOCK, physical["protocol_sha256"])
    model = native.model_record(physical["models"][parent.MARGIN])
    dense = READ(parent.LOCK)["dense_math_parent"]
    for desc in (model, dense):
        verify(Path(desc["path"]) / "tokenizer.json", model["metadata"]["tokenizer.json"])
    code_receipt = margin.REPORT / f"{margin.ROLES[0]}.json"
    code_path = Path(READ(code_receipt)["source_code_raw"])
    verify(margin.LOCK, READ(code_receipt)["protocol_sha256"])
    verify(code_path, READ(code_receipt)["source_code_raw_sha256"])
    code_cases = margin.PROGRAM.branch.old.ROWS
    math_group = "math_canonical"
    math_receipt = math_data.REPORT / f"larger_{math_group}_capture.json"
    verify(math_data.LOCK, READ(math_receipt)["protocol_sha256"])
    verify(math_data.CASES, READ(math_data.LOCK)["cases_sha256"])
    math_path = Path(READ(math_receipt)["raw"])
    verify(math_path, READ(math_receipt)["raw_sha256"])
    cap, fits, held = 640, 4, 2
    histories = {
        "math": cohort({math_group: READ(math_data.CASES)[math_group]}, {math_group: READ(math_path)},
                       "math", fits, held, cap),
        "code": cohort(READ(code_cases), READ(code_path), "code", fits, held, cap),
    }
    cfg = Path(model["path"]) / "config.json"
    spec = READ(cfg)
    if spec["num_attention_heads"] != spec["num_key_value_heads"] or spec["hidden_size"] != 4096:
        raise ValueError("This exact exchange uses paired Q/K heads with a shared width")
    pins = (Path(__file__), parent.LOCK, parent.RECEIPT, cfg, margin.LOCK, code_receipt, code_path,
            code_cases, math_data.LOCK, math_data.CASES, math_receipt, math_path)
    plan = {"source": model, "dense": dense, "pins": {str(p): sha(p) for p in pins}, "fit_per_domain": fits,
            "audit_per_domain": held, "cap": cap, "landmarks": 28, "context_probe_positions": 20,
            "swaps": 256, "shortlist_each_side": 3, "roles": list(SOURCE_ROLES),
            "selection": "Both rules use the same 256 layer/head quotas, selected by mean full-projection "
                         "attention KL in the same compact states. Only whole four-row paired Q/K RoPE planes "
                         "may be added or removed, one swap per head. First-order scores shortlist swaps; "
                         "each final swap is ranked by exact local softmax with the inherited RMS denominator. "
                         "Action scores use the compact model's output adjoint and exact value mixing; "
                         "the matched control uses attention KL. Balance both development domains equally.",
            "scope": "Archived, accepted development continuations only. Four fitting and two independent "
                     "audit histories per domain. Autograd is used only for the action adjoint, no model weight "
                     "is optimized. Independent arithmetic and code are never opened in construction."}
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (WORK / "freeze.lease").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        if not LOCK.exists():
            write_json(INPUTS, histories)
            INPUTS.chmod(0o600)
            write_json(LOCK, plan | {"input_sha256": sha(INPUTS)})
        if READ(INPUTS) != histories or READ(LOCK) != plan | {"input_sha256": sha(INPUTS)}:
            raise ValueError("The archived development contract changed while freezing")
    return READ(LOCK)


def model_for(plan, device, model=None):
    spec = model or plan["source"]
    root = Path(spec["path"])
    for n, h in (spec["shards"] | spec["metadata"]).items():
        verify(root / n, h)
    loaded = load_variable(root, device).requires_grad_(False)
    if sum(p.numel() for p in loaded.parameters()) != plan["source"]["parameters"]:
        raise ValueError("Expected the fixed compact parameter budget")
    return loaded


def dense_qk(plan, device):
    root = Path(plan["dense"]["path"])
    weights = {}
    for path, digest in plan["dense"]["shards"].items():
        verify(root / path, digest)
        shard = load_file(root / path)
        weights.update((k, x.to(device)) for k, x in shard.items()
                       if k.endswith(("q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.weight")))
    return [tuple(weights[f"model.layers.{i}.self_attn.{side}_{part}.weight"]
                  for side in ("q", "k") for part in ("proj", "norm")) for i in range(32)]


def positions(example, plan, device):
    ids = torch.tensor(example["ids"], device=device)
    aim = torch.linspace(example["prompt_count"] - 1, len(ids) - 2, plan["landmarks"], device=device).long().unique()
    extra = torch.linspace(0, len(ids) - 2, plan["context_probe_positions"], device=device).long()
    return ids, aim, torch.cat((aim, extra)).unique(), ids[aim + 1]


def actions(model, ids, picks, targets, rivals=None, hidden=None):
    embeds = model.get_input_embeddings()(ids[None]) if hidden is None else hidden
    h = model.model(inputs_embeds=embeds, use_cache=False).last_hidden_state[0, picks]
    logits = model.lm_head(h).float()
    if rivals is None:
        rivals = logits.detach().scatter(1, targets[:, None], -torch.inf).argmax(1)
    gap = logits.gather(1, targets[:, None]) - logits.gather(1, rivals[:, None])
    objective = F.softplus(-gap).mean()
    return objective, rivals, {"decisions": len(targets), "top1": int((logits.argmax(1) == targets).sum()),
                               "gap": float(gap.detach().mean()), "loss": float(objective.detach())}


def attention_tape(model, example, plan, dense):
    ids, picks, queries, targets = positions(example, plan, model.device)
    cfg = model.config
    nheads, width = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
    slots, tape, hooks = {}, {}, []

    def split(x):
        return x.reshape(1, len(ids), nheads, width).transpose(1, 2)

    @torch.no_grad()
    def start(module, _, kwargs):
        layer = module.layer_idx
        x = kwargs["hidden_states"].detach()
        qw, qg, kw, kg = dense[layer]
        slots[layer] = {"rope": kwargs["position_embeddings"], "rawq": F.linear(x, qw), "rawk": F.linear(x, kw),
                        "qgain": qg, "kgain": kg, "window": module.sliding_window or 0, "scale": module.scaling}

    def raw_hook(layer, side):
        @torch.no_grad()
        def save(_, __, raw):
            slot = slots[layer]
            orig, gain = slot.pop("raw" + side).float(), slot.pop(side + "gain")
            epsilon = cfg.rms_norm_eps
            old_denominator = (raw.float().square().mean(-1, keepdim=True) + epsilon).rsqrt()
            true_denominator = (orig.square().mean(-1, keepdim=True) + epsilon).rsqrt()
            slot["restore" + side] = split((orig * old_denominator).bfloat16() * gain)
            slot["dense" + side] = split((orig * true_denominator).bfloat16() * gain)
        return save

    def output_hook(layer, name):
        def save(_, __, out):
            slots[layer][name] = split(out.detach())
        return save

    def output_adjoint(layer):
        def register(_, args):
            @torch.no_grad()
            def collect(gradient):
                state = slots.pop(layer)
                rope = state["rope"]
                fields = {}
                for prefix in ("", "restore", "dense"):
                    q, k = apply_rotary_pos_emb(state[prefix+"q"], state[prefix+"k"], *rope)
                    fields[prefix+"q"] = q[0, :, queries].contiguous().cpu()
                    fields[prefix+"k"] = k[0].contiguous().cpu()
                fields["v"] = state["v"][0].contiguous().cpu()
                fields["reverse"] = split(gradient.detach())[0, :, queries].contiguous().cpu()
                fields["geometry"] = torch.tensor([state["window"], state["scale"]], dtype=torch.float64)
                tape[layer] = fields
            args[0].register_hook(collect)
        return register

    embeds = model.get_input_embeddings()(ids[None]).detach().requires_grad_(True)
    with olmo_layer_rope(model):
        try:
            for block in model.model.layers:
                m = block.self_attn
                i = m.layer_idx
                hooks.append(m.register_forward_pre_hook(start, with_kwargs=True))
                for side in ("q", "k"):
                    hooks.append(getattr(m, side+"_proj").register_forward_hook(raw_hook(i, side)))
                    hooks.append(getattr(m, side+"_norm").register_forward_hook(output_hook(i, side)))
                hooks.append(m.v_proj.register_forward_hook(output_hook(i, "v")))
                hooks.append(m.o_proj.register_forward_pre_hook(output_adjoint(i)))
            loss, _, summary = actions(model, ids, picks, targets, hidden=embeds)
            loss.backward()
        finally:
            for hook in hooks:
                hook.remove()
    if slots or len(tape) != 32:
        raise ValueError("Action adjoint failed to cover every native attention layer")
    return {"queries": queries.cpu(), **{f"{i}/{k}": x for i, a in tape.items() for k, x in a.items()}}, summary


@torch.no_grad()
def distribution(layer, ids, device):
    length = layer["k"].shape[1]
    window, scale = (float(v) for v in layer["geometry"])
    distance = ids.to(device)[:, None] - torch.arange(length, device=device)[None, :]
    allowed = distance >= 0
    if window:
        allowed &= distance < int(window)
    z = {k: x.to(device, dtype=torch.float32) for k, x in layer.items() if k != "geometry"}
    current = ((z["q"] @ z["k"].transpose(1, 2)) * scale).masked_fill(~allowed, -torch.inf)
    dense = ((z["denseq"] @ z["densek"].transpose(1, 2)) * scale).masked_fill(~allowed, -torch.inf)
    pd = dense.softmax(-1)
    curvature = (pd * (dense.log_softmax(-1)-current.log_softmax(-1)).masked_fill(~allowed, 0)).sum(-1).mean(-1)
    benefit = -(z["reverse"] @ z["v"].transpose(1, 2))
    return z, current, pd, benefit, curvature, scale


def plane_effect(gradient, q, k, scale):
    raw = ((gradient @ k) * q).sum(1)
    return scale * raw.reshape(len(raw), 2, -1).sum(1)


@torch.no_grad()
def linear_scores(z, current, teacher, benefit, scale):
    p = current.softmax(-1)
    action = p * (benefit - (p*benefit).sum(-1, keepdim=True))
    kl = (teacher - p) / p.shape[1]
    values = []
    for grad in (action, kl):
        values.append(torch.stack((plane_effect(grad, z["restoreq"], z["restorek"], scale),
                                   -plane_effect(grad, z["q"], z["k"], scale))))
    return torch.stack(values)


def layer_from(tape, i):
    return {k: tape[f"{i}/{k}"] for k in ("q", "k", "restoreq", "restorek", "denseq", "densek", "v", "reverse", "geometry")}


def capture(plan, domain, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    result = REPORT / f"{domain}_capture.json"
    if result.exists():
        record = READ(result)
        verify(LOCK, record["protocol_sha256"])
        for row in record["rows"]:
            verify(row["path"], row["sha256"])
        return
    lease = native.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as card:
        fcntl.flock(card, fcntl.LOCK_EX)
        model, weights = model_for(plan, device), dense_qk(plan, device)
        records = []
        for example in READ(INPUTS)[domain]:
            if example["use"] != "fit":
                continue
            tape, stats = attention_tape(model, example, plan, weights)
            raw, risks = [], []
            for i in range(32):
                z, c, t, b, error, scale = distribution(layer_from(tape, i), tape["queries"], device)
                raw.append(linear_scores(z, c, t, b, scale).cpu())
                risks.append(error.cpu())
            tape.update({"linear": torch.stack(raw), "baseline_kl": torch.stack(risks)})
            out = WORK / f"{domain}_{example['slot']}.safetensors"
            save_file(tape, str(out), metadata={"protocol_sha256": sha(LOCK), "domain": domain})
            out.chmod(0o600)
            records.append({"path": str(out), "sha256": sha(out), "slot": example["slot"], "actions": stats})
            print(domain, example["slot"], stats, flush=True)
            del tape
    write_json(result, {"protocol_sha256": sha(LOCK), "rows": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", *DOMAINS))
    cli.add_argument("--gpu", type=int)
    args = cli.parse_args()
    frozen = freeze()
    if args.stage == "freeze":
        print(LOCK, sha(LOCK), flush=True)
    else:
        if args.gpu is None:
            cli.error("Capture requires a GPU")
        capture(frozen, args.stage, args.gpu)
