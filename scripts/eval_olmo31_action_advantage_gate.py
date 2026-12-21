"""Deploy physically paid causal-action gates and score original native outcomes."""

import argparse
import gc
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_action_advantage_gate as exp

io, trial, native = exp.io, exp.trial, exp.native
LOCK = exp.REPORT / "evaluation_protocol.json"
MODES = ("no_op", "constant", "permuted", "advantage")


class ActionHead(nn.Module):
    def __init__(self, weight, probes, rules):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.probes = nn.Parameter(probes, requires_grad=False)
        self.count = len(rules)
        self.register_buffer("winners", torch.tensor([q["winner"] for q in rules]), persistent=False)
        self.register_buffer("options", torch.tensor([q["alternative"] for q in rules]), persistent=False)
        rng = torch.Generator().manual_seed(exp.SEED)
        self.register_buffer("permutation", torch.randperm(weight.shape[-1], generator=rng), persistent=False)
        self.state = None

    def forward(self, states):
        self.state = states
        return F.linear(states, self.weight)

    def actions(self, logits, spent, mode):
        leading = logits.argmax(-1)
        if mode == "no_op":
            return leading, torch.zeros_like(spent), leading
        top = logits.topk(exp.TOP).indices
        candidate = logits[:, self.options].float()
        hi = logits.gather(-1, leading[:, None]).float()
        eligible = (
            (leading[:, None] == self.winners)
            & (top[..., None] == self.options).any(-2)
            & (hi - candidate <= exp.MAX_GAP)
            & ~spent[:, None]
        )
        if mode == "constant":
            preference = candidate.masked_fill(~eligible, -torch.inf)
            value, j = preference.max(-1)
            accept = torch.isfinite(value)
        else:
            unit = F.normalize(self.state.float(), dim=-1).bfloat16()
            probes = self.probes
            if mode == "permuted":
                positive = F.linear(unit, probes[:self.count, self.permutation]).float()
                negative = F.linear(unit, probes[self.count:]).float()
            else:
                similarity = F.linear(unit, probes).float()
                positive, negative = similarity[:, :self.count], similarity[:, self.count:]
            value, j = positive.masked_fill(~eligible, -torch.inf).max(-1)
            accept = value >= negative.amax(-1) + exp.VETO
        return torch.where(accept, self.options[j], leading), accept, leading


class ActionDecoder(Decoder):
    def __init__(self, model, context, mode):
        self.mode = mode
        self.spent = torch.zeros(native.BATCH, dtype=torch.bool, device=next(model.parameters()).device)
        self.event = []
        self.latest = [None] * native.BATCH
        super().__init__(model, batch=native.BATCH, context=context)

    def _step(self):
        z = self.forward(self.token, self.slots, self.position)
        as_if_spent = self.spent | (self.position <= 0)
        return self.model.lm_head.actions(z, as_if_spent, self.mode)

    def prefill(self, seq, slots):
        logits = super().prefill(seq, slots)
        slot = torch.tensor(slots, dtype=torch.long, device=logits.device)
        zeros = torch.zeros(len(slots), dtype=torch.bool, device=logits.device)
        choices, actions, origin = self.model.lm_head.actions(logits, zeros, self.mode)
        self.spent[slot] = actions
        for s, q, edit, old in zip(slots, choices.tolist(), actions.tolist(), origin.tolist(), strict=True):
            self.latest[s] = q
            if edit:
                self.event.append((s, 0, old, q))
        if self.mode != "no_op":
            logits.scatter_(1, choices[:, None], torch.inf)
        return logits

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        choices, actions, origin = self.output
        self.spent.logical_or_(actions)
        self.latest = choices.tolist()
        if self.mode != "no_op":
            for s, (pos, edit) in enumerate(zip(lengths, actions.tolist(), strict=True)):
                if edit:
                    self.event.append((s, pos, int(origin[s]), self.latest[s]))
        return self.latest


def freeze():
    if LOCK.exists():
        z = trial.read(LOCK)
        for p, digest in z["pins"].items():
            io.verify(Path(p), digest)
        return z
    z = {
        "pins": {str(p): io.sha(p) for p in (Path(__file__), exp.LOCK, Path(exp.__file__),
                                                 Path("src/drydistill/olmo_decode.py"))},
        "primary_modes": MODES,
        "units": "physical checkpoint parameters and rule metadata bytes, real EOS, strict executed sandbox",
        "teacher_support": (
            "Use complete Math3.1 and Code3.1 on the actual held author prompts at the same B8 and native "
            "scoring, if and only if there are tentative dual-domain gains beyond all physical controls. "
            "Do not accept an old specialist-only metadata flag from a different authored cohort."
        ),
        "external": (
            "The still-unused 16/10/12 independent MATH, program and IFEval panel remains closed until the "
            "paired outcome authors and all original guard gates pass. Prior used independent not reused."
        ),
    }
    io.write_json(LOCK, z)
    return z


def make_checkpoint(plan, evidence):
    receiver = trial.read(Path(plan["physical_receiver"]))
    receiver_dir = Path(receiver["model"]["path"])
    bank = exp.WORK / "state_probes.safetensors"
    info = evidence["physical_bank"]
    io.verify(bank, info["sha256"])
    physical = exp.WORK / "action_receiver"
    physical.mkdir(exist_ok=False)
    for f in receiver_dir.iterdir():
        if f.suffix in (".json", ".txt", ".jinja") and f.name != "runtime_manifest.json":
            shutil.copyfile(f, physical / f.name)
    config_path = physical / "config.json"
    config = trial.read(config_path)
    config.pop("budgeted_teacher_routes")
    config["action_advantage"] = {
        "rules": info["positive_states"], "probe_count": len(load_file(bank)["lm_head.probes"]),
        "seed": exp.SEED, "max_logit_margin": exp.MAX_GAP, "max_proposal_rank": exp.TOP,
    }
    io.write_json(config_path, config)
    base = receiver_dir / "model.safetensors"
    io.verify(base, receiver["model"]["shards"][base.name])
    dest = physical / "model.safetensors"
    with safe_open(base, framework="pt", device="cpu") as f:
        removed = {k for k in f.keys() if k.endswith((".o_proj.experts", ".o_proj.right"))}
        all_tensors = {k: f.get_tensor(k) for k in f.keys() if k not in removed}
        all_tensors.update(load_file(bank))
        n_omitted = sum(f.get_tensor(k).numel() for k in removed)
        n_added = all_tensors["lm_head.probes"].numel()
        count = sum(v.numel() for v in all_tensors.values())
        if n_omitted != 1572864 or count != plan["parameters"] - n_omitted + n_added or count > plan["parameters"]:
            raise ValueError("The full physical controller exceeds the original stored weight budget")
        save_file(all_tensors, dest, metadata={"format": "pt"})
    result = {
        "protocol_sha256": io.sha(LOCK), "discovery_sha256": io.sha(exp.REPORT / "discovery.json"),
        "model": {"path": str(physical), "shards": {dest.name: io.sha(dest)}},
        "parameters": count, "original_parameters": plan["parameters"], "removed_route_values": n_omitted,
        "added_probe_values": n_added, "tensors": len(all_tensors), "size_bytes": dest.stat().st_size,
        "config_sha256": io.sha(config_path), "actuated_rule_metadata_bytes": len(str(config["action_advantage"]).encode()),
        "tokenizer_sha256": io.sha(physical / "tokenizer.json"),
    }
    io.write_json(exp.REPORT / "physical.json", result)
    print("paid physical action controller", result, flush=True)
    return result


def load_model(receipt, device):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    path = Path(receipt["model"]["path"])
    io.verify(path / "config.json", receipt["config_sha256"])
    io.verify(path / "tokenizer.json", receipt["tokenizer_sha256"])
    for name, digest in receipt["model"]["shards"].items():
        io.verify(path / name, digest)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    tensors = load_file(path / "model.safetensors")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        for i, layer in enumerate(model.model.layers):
            w = cfg.intermediate_sizes[i]
            if w == cfg.intermediate_size:
                continue
            m = layer.mlp
            m.gate_proj = nn.Linear(cfg.hidden_size, w, bias=False, device="meta")
            m.up_proj = nn.Linear(cfg.hidden_size, w, bias=False, device="meta")
            m.down_proj = nn.Linear(w, cfg.hidden_size, bias=False, device="meta")
            m.intermediate_size = w
    model.lm_head = ActionHead(tensors["lm_head.weight"], tensors["lm_head.probes"], cfg.action_advantage["rules"])
    model.load_state_dict(tensors, strict=True, assign=True)
    model = model.to(device).eval().requires_grad_(False)
    n = sum(q.numel() for q in model.parameters())
    if n != receipt["parameters"]:
        raise ValueError("Strictly loaded model exceeds its physical receipt")
    return model, Tokenizer.from_file(str(path / "tokenizer.json"))


@torch.inference_mode()
def generate(model, tok, plan, domain, queue, mode, optional_ifeval=None):
    limit = native.CAPS[domain]
    context = ((max(len(q["input_ids"]) for q in queue) + limit + 127) // 128) * 128
    rows = {}
    with decoder_layer_rope():
        decoder = ActionDecoder(model, context, mode)
        for at in range(0, len(queue), native.BATCH):
            batch = queue[at:at + native.BATCH]
            slots = {q["id"]: i for i, q in enumerate(batch)}
            decoder.event.clear()
            witness = native.external.WitnessTokenizer(tok)
            for q, text, n, kind in decoder.generate(
                [(r, r["input_ids"], limit) for r in batch], plan["stops"], witness, lambda *_: False
            ):
                key = q["id"]
                s = slots[key]
                history = list(witness.ids)
                stop = decoder.latest[s] if kind == "eos" else None
                if len(history) != n or (kind == "eos" and stop not in plan["stops"]):
                    raise ValueError("Native receiver token or EOS capture failed")
                changes = [
                    {"index": pos - len(q["input_ids"]) + 1 if pos else 0, "old": old, "new": next}
                    for slot, pos, old, next in decoder.event if slot == s
                ]
                if len(changes) > 1:
                    raise ValueError("The one-action intervention upper bound was exceeded")
                if domain == "ifeval":
                    passed = native.score(domain, q, text, kind, optional_ifeval)
                    reason = None
                else:
                    skill, reason = native.external.correct(domain, q, text)
                    passed = bool(skill and (domain != "math" or kind == "eos"))
                rows[key] = {
                    "id": key, "tokens": history, "text": text, "finish": kind,
                    "actual_stop": stop, "pass": passed, "reason": reason, "interventions": changes,
                }
    return rows


def evaluate(plan, device):
    proof_path = exp.REPORT / "discovery.json"
    evidence = trial.read(proof_path)
    io.verify(exp.LOCK, evidence["protocol_sha256"])
    if not evidence["eligible_for_fit"]:
        print("Frozen two-domain causal evidence did not authorize a routed entity", flush=True)
        return
    freeze()
    path = exp.REPORT / "physical.json"
    if path.exists():
        receipt = trial.read(path)
        io.verify(LOCK, receipt["protocol_sha256"])
    else:
        receipt = make_checkpoint(plan, evidence)
    model, tok = load_model(receipt, device)
    original = exp.reach.read_pinned(Path(plan["originals"]["guard"]), exp.carrier.original.LOCK)
    existing = trial.read(Path(plan["anchor_author_raw"]))["rows"]
    all_scores = {}
    for mode in MODES:
        all_scores[mode] = {}
        for phase in ("author_check", "guard"):
            all_scores[mode][phase] = {}
            for domain, queue in plan[phase].items():
                q = generate(model, tok, plan, domain, queue, mode)
                all_scores[mode][phase][domain] = q
                print(mode, phase, domain, sum(r["pass"] for r in q.values()), len(q), flush=True)
        raw_path = exp.WORK / f"{mode}_author_raw.json"
        io.write_json(raw_path, {
            "protocol_sha256": io.sha(LOCK), "mode": mode, **all_scores[mode],
        })
        scored = all_scores[mode]["author_check"]
        guarded = all_scores[mode]["guard"]
        control = all_scores["no_op"]["author_check"]
        detail = {
            "protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(raw_path),
            "original_guard_losses": [k for d, rr in guarded.items() for k, x in rr.items() if original[d][k]["pass"] and not x["pass"]],
            "original_guard_exact_ids_stop": {
                d: sum(exp.same(u, original[d][k]) for k,u in rr.items()) for d,rr in guarded.items()
            },
            "strict_author_outcomes": {d: sum(q["pass"] for q in rr.values()) for d, rr in scored.items()},
            "natural_eos_pass": {
                d: sum(q["pass"] and q["finish"] == "eos" for q in rr.values()) for d, rr in scored.items()
            },
            "losses_from_native_original_author": {
                d: [k for k, q in rr.items() if existing[d][k]["pass"] and not q["pass"]]
                for d, rr in scored.items()
            },
            "gains_over_narrow_no_op": {
                d: [k for k, q in rr.items() if not control[d][k]["pass"] and q["pass"] and q["finish"] == "eos"]
                for d, rr in scored.items()
            },
            "guard_interventions": {
                d: [k for k, q in rr.items() if q["interventions"]] for d, rr in guarded.items()
            },
            "author_interventions": {d: [k for k, q in rr.items() if q["interventions"]] for d, rr in scored.items()},
        }
        if mode == "advantage":
            matched = [all_scores[k]["author_check"] for k in ("constant", "permuted")]
            tentative = {
                d: [
                    row["id"] for row in plan["author_check"][d]
                    if row["id"] in detail["gains_over_narrow_no_op"][d]
                    and all(not arm[d][row["id"]]["pass"] for arm in matched)
                ]
                for d in scored
            }
            detail["tentative_beyond_matched_controls"] = tentative
            verified = {d: [] for d in exp.DOMAINS}
            teacher_scores = {}
            if all(tentative.values()):
                for d, role in (("math", "math31"), ("code", "code31")):
                    donor, teacher_tok = native.load_model(plan["models"][role], device)
                    teacher_scores[d] = exp.carrier.original.captured_run(
                        donor, teacher_tok, plan, plan["author_check"][d], d,
                    )
                    verified[d] = [
                        key for key in tentative[d]
                        if teacher_scores[d][key]["pass"] and teacher_scores[d][key]["finish"] == "eos"
                    ]
                    del donor
                    gc.collect()
                    torch.cuda.empty_cache()
                teacher_file = exp.WORK / "held_author_specialists.json"
                io.write_json(teacher_file, {"protocol_sha256": io.sha(LOCK), "rows": teacher_scores})
                detail["real_held_specialist_reference_sha256"] = io.sha(teacher_file)
            detail["specialist_beyond_matched_controls"] = verified
            detail["qualified"] = bool(
                not detail["original_guard_losses"]
                and not any(detail["losses_from_native_original_author"].values())
                and all(detail["specialist_beyond_matched_controls"].values())
            )
        io.write_json(exp.REPORT / f"{mode}_author.json", detail)
        print("fixed physical author result", mode, detail, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    plan = exp.freeze()
    freeze()
    print("frozen physical action-controller author gate", io.sha(LOCK), flush=True)
    if args.action == "run":
        evaluate(plan, args.device)
