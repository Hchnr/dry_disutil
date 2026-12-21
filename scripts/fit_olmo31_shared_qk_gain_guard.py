"""Fit bounded BF16 Q/K gain doses using only archived verified development paths."""

import argparse
import fcntl
import hashlib
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from drydistill.olmo_rope import olmo_layer_rope
from drydistill.olmo_shared_qk_residual import FACTOR_FILE, load_shared_qk_residual
from scripts import capture_olmo31_action_readout_repair as dev
from scripts import export_olmo31_shared_qk_residual as source
from scripts.ifeval_run import sha, verify

REPORT, WORK = source.REPORT / "gain_guard", source.WORK / "gain_guard"
LOCK, FIT, RECEIPT = (REPORT / f"{n}.json" for n in ("protocol", "development", "checkpoint"))
ROLES = ("shared_qk_code_guard_5098", "shared_qk_dose_match_5098")
CODE, MATH = "code", "math"
DOMAINS = (CODE, MATH)
TRAIN, AUDIT = "train", "audit"
READ, WRITE = source.READ, source.WRITE
HEADS_PER_GROUP = 4
CAP, N_FIT, N_AUDIT = 1024, 8, 4
FLOOR = .075


def digest_id(domain, ident):
    return hashlib.sha256(f"shared-gain-guard-v1/{domain}/{ident}".encode()).hexdigest()


def plan_histories():
    scope = dev.freeze()
    histories, inputs = {}, []
    for domain in DOMAINS:
        receipt_path = dev.REPORT / f"{domain}_capture.json"
        receipt = READ(receipt_path)
        verify(dev.LOCK, receipt["protocol_sha256"])
        verify(receipt["states"], receipt["states_sha256"])
        verify(receipt["source_replay"], receipt["source_replay_sha256"])
        cases_path = Path(scope[f"{domain}_rows"])
        cases = {(group, c["id"]): tuple(c["input_ids"]) for group, r in READ(cases_path).items() for c in r}
        raw = {(group, c["id"]): c for group, r in READ(receipt["source_replay"]).items() for c in r}
        tape = load_file(receipt["states"])
        offset, candidates = 0, {}
        for path in receipt["paths"]:
            stop = offset + path["length"]
            key = (path["view"], path["id"])
            if path["kind"] == "native" and raw[key]["strict"]:
                prompt, accepted = cases[key], tuple(tape["native"][offset:stop].tolist())
                valid_stop = accepted and accepted[-1] in scope[domain]["stops"]
                if not valid_stop or (domain == CODE and list(accepted[:-1]) != raw[key]["tokens"]):
                    raise ValueError("Development route differs from the archived native winner tape")
                if len(prompt) + len(accepted) <= CAP:
                    item = {"domain": domain, "id": key[1], "view": key[0], "prompt": prompt,
                            "accepted": accepted, "offset": offset, "tape_file": receipt["states"]}
                    old = candidates.get(key[1])
                    if old is None or (len(prompt) + len(accepted), key[0]) < (
                        len(old["prompt"]) + len(old["accepted"]), old["view"]
                    ):
                        candidates[key[1]] = item
            offset = stop
        if offset != len(tape["native"]):
            raise ValueError("The native decision tape did not cover all archived path records")
        order = sorted(candidates, key=lambda ident: digest_id(domain, ident))
        if len(order) < N_FIT + N_AUDIT:
            raise ValueError(f"Insufficient verified disjoint {domain} paths")
        histories[domain] = {split: [candidates[x] for x in order[start:stop]]
                             for split, start, stop in ((TRAIN, 0, N_FIT), (AUDIT, N_FIT, N_FIT + N_AUDIT))}
        inputs.extend((receipt_path, Path(receipt["states"]), Path(receipt["source_replay"]), cases_path))
    return histories, inputs


def freeze():
    histories, evidence = plan_histories()
    spec = READ(source.RECEIPT)["models"][source.ROLE]
    verify(source.LOCK, READ(source.RECEIPT)["protocol_sha256"])
    paths = {Path(__file__), dev.LOCK, source.LOCK, source.RECEIPT, Path(dev.__file__),
             Path("src/drydistill/olmo_shared_qk_residual.py"), *evidence}
    plan = {
        "source": spec, "pins": {str(p): sha(p) for p in sorted(paths)},
        "roles": list(ROLES), "lr": .065, "steps": 32, "audit_every": 8,
        "head_group_size": HEADS_PER_GROUP, "min_dose": FLOOR, "max_input_tokens": CAP,
        "fit_path_count_per_domain": N_FIT, "audit_path_count_per_domain": N_AUDIT,
        "top_rivals": 3, "code_positions": 64, "math_positions": 48,
        "loss_weights": {"code": 1, "math": .7, "relative_gain_drift": .18},
        "audit_selection_weights": {"code": 1, "math": .65, "relative_gain_drift": .25},
        "min_retained_effective_square_energy": .45, "code_audit_admission_epsilon": .001,
        "paths": {d: {s: [{"id_sha256": digest_id(d, x["id"]), "view": x["view"],
                           "prompt_tokens": len(x["prompt"]), "answer_tokens": len(x["accepted"])}
                          for x in rows] for s, rows in sub.items()} for d, sub in histories.items()},
        "scope": "Only archived execution-verified action code paths and verified arithmetic traces, "
                 "disjoint by underlying case ID. At the fit landmarks protect action code winner "
                 "relative to action and full-factor challengers; preserve full-factor arithmetic "
                 "winner on the archived context. Fit bounded contraction per layer × four neighboring "
                 "query/key heads, with the Q and K gain dose tied. Candidate arithmetic uses BF16 "
                 "gain rounding on every forward. Choose once from 8/16/24/32 steps by audited soft "
                 "margin change and minimum 45% retained effective square energy. Also export a single "
                 "uniform dose matching retained gain-weighted restoration energy. Holdout prompts, "
                 "outcomes and aggregate results are absent from fit and audit.",
    }
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    WRITE(LOCK, plan)
    return plan, histories


def groups(rows, width):
    return rows.div(width * HEADS_PER_GROUP, rounding_mode="floor")


class AttachedDose:
    def __init__(self, model):
        nheads = model.config.num_attention_heads
        self.width = model.config.hidden_size // nheads
        if nheads % HEADS_PER_GROUP or nheads != model.config.num_key_value_heads:
            raise ValueError("Expected grouped same-width query and key heads")
        count = nheads // HEADS_PER_GROUP
        self.doses = torch.ones((len(model.model.layers), count), device=model.device).requires_grad_()
        self.mass = torch.zeros_like(self.doses.detach())
        self.model = model

    def attach(self, stack):
        for layer, block in enumerate(self.model.model.layers):
            for side in ("q", "k"):
                qkv = block.self_attn
                norm, proj = getattr(qkv, side + "_norm"), getattr(qkv, side + "_proj")
                index = groups(norm.rows, self.width)
                row = norm.gains.detach().float().square() * proj.coefficients.detach().float().square().sum(-1)
                self.mass[layer].index_add_(0, index, row)
                stack.callback(setattr, norm, "forward", norm.forward)
                norm.forward = MethodType(self.method(layer, index), norm)
        self.mass = self.mass / self.mass.sum()

    def method(self, layer, index):
        def forward(norm, packed):
            raw, extra = packed.split((norm.base.weight.numel(), norm.gains.numel()), dim=-1)
            inverse = (raw.float().square().mean(-1, keepdim=True) + norm.base.variance_epsilon).rsqrt()
            gains = (norm.gains.float() * self.doses[layer, index]).to(norm.gains.dtype)
            restored = (extra.float() * inverse * gains).to(raw.dtype)
            return norm.base(raw).index_copy(-1, norm.rows, restored)
        return forward


def spread(n, count, device):
    return torch.linspace(0, n - 1, min(n, count), device=device).long().unique()


def top_others(logits, target, count):
    masked = logits.scatter(1, target[:, None], -torch.inf)
    return masked.topk(count, dim=1).indices


def body(model, x):
    return model.model(input_ids=x[None], use_cache=False).last_hidden_state[0]


@torch.no_grad()
def prepare(model, items, plan):
    device, prepared, tapes = model.device, [], {}
    width = plan["top_rivals"]
    for item in items:
        domain = item["domain"]
        count = len(item["accepted"])
        cap = 128 if domain == CODE else 72
        anchors = spread(count, cap, device)
        x = torch.tensor(item["prompt"] + item["accepted"][:-1], dtype=torch.long, device=device)
        positions = anchors + len(item["prompt"]) - 1
        full = model.lm_head(body(model, x)[positions]).float()
        if domain == CODE:
            if item["tape_file"] not in tapes:
                tapes[item["tape_file"]] = load_file(item["tape_file"])
            tape = tapes[item["tape_file"]]["hidden"]
            base_hidden = tape[item["offset"]:item["offset"] + count].to(device)[anchors]
            reference = model.lm_head(base_hidden).float()
            target = torch.tensor(item["accepted"], dtype=torch.long, device=device)[anchors]
            challenger = top_others(reference, target, width)
            gap = reference.gather(1, target[:, None]).squeeze(-1) - reference.gather(1, challenger[:, :1]).squeeze(-1)
        else:
            reference = full
            target = full.argmax(dim=-1)
            challenger = top_others(reference, target, width)
            gap = reference.gather(1, target[:, None]).squeeze(-1) - reference.gather(1, challenger[:, :1]).squeeze(-1)
        rivals = torch.cat((challenger, top_others(full, target, width)), dim=-1)
        threshold = (gap.clip(0, 1.25) * (.8 if domain == CODE else .65)).detach()
        current_gap = full.gather(1, target[:, None]).squeeze(-1) - full.gather(1, rivals).amax(-1)
        if domain == CODE:
            allowed = torch.nonzero(gap >= -.0625).flatten()
            if len(allowed) < 14:
                raise ValueError("Insufficient consistent native code choices in stored hidden states")
            rank = (threshold - current_gap)[allowed].argsort(descending=True, stable=True)
            scale = plan["code_positions"]
            critical = allowed[rank[: scale * 3 // 4]]
            roam = allowed[spread(len(allowed), scale // 4, device)]
            pick = torch.cat((critical, roam)).unique()
        else:
            pick = spread(len(positions), plan["math_positions"], device)
        relative = model.lm_head.weight[target[pick], None, :].float() - model.lm_head.weight[rivals[pick]].float()
        prepared.append({
            "x": x, "positions": positions[pick], "relative": relative.to(torch.bfloat16),
            "threshold": threshold[pick], "target": target[pick], "rivals": rivals[pick],
        })
    return prepared


def violation(gap, threshold):
    shortfall = (threshold - gap).clamp_min(0)
    return F.smooth_l1_loss(shortfall, torch.zeros_like(shortfall), beta=.25)


def local_gap(model, item):
    hidden = body(model, item["x"])[item["positions"]]
    relative = torch.einsum("bp,bkp->bk", hidden, item["relative"]).float()
    return relative.amin(-1)


@torch.no_grad()
def audit(model, examples, dose, value):
    dose.doses.copy_(value)
    evidence = {}
    for domain in DOMAINS:
        violations, winner, verified, positions = [], [], [], 0
        for x in examples[domain]:
            hidden = body(model, x["x"])[x["positions"]]
            logits = model.lm_head(hidden).float()
            gaps = logits.gather(1, x["target"][:, None]).squeeze(-1) - logits.gather(1, x["rivals"]).amax(-1)
            violations.append(float(violation(gaps, x["threshold"])))
            winner.append(float((gaps >= 0).float().mean()))
            verified.append(float((logits.argmax(-1) == x["target"]).float().mean()))
            positions += len(gaps)
        evidence[domain] = {"margin_loss": sum(violations) / len(violations),
                            "among_frozen_rivals_accuracy": sum(winner) / len(winner),
                            "all_vocab_action_agreement": sum(verified) / len(verified),
                            "positions": positions}
    evidence["retained_effective_square_energy"] = float((dose.mass * value.square()).sum())
    evidence["relative_gain_drift"] = float((dose.mass * (1 - value).square()).sum())
    return evidence


def rank_metric(plan, stats):
    w = plan["audit_selection_weights"]
    return sum(w[d] * stats[d]["margin_loss"] for d in DOMAINS) + w["relative_gain_drift"] * stats["relative_gain_drift"]


def fit(plan, histories, gpu):
    if FIT.exists():
        verify(LOCK, READ(FIT)["protocol_sha256"])
        return
    device = torch.device("cuda", gpu)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    spec = plan["source"]
    source_path = Path(spec["path"])
    for name, expected in (spec["shards"] | spec["metadata"]).items():
        verify(source_path / name, expected)
    lease = source.NATIVE.native.official.linear.WORK.parent / f"cuda{gpu}.lease"
    with lease.open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = load_shared_qk_residual(source_path, device).requires_grad_(False)
        stack.enter_context(olmo_layer_rope(model))
        dose = AttachedDose(model)
        train = {d: prepare(model, histories[d][TRAIN], plan) for d in DOMAINS}
        audit_rows = {d: prepare(model, histories[d][AUDIT], plan) for d in DOMAINS}
        dose.attach(stack)
        full = torch.ones_like(dose.doses.detach())
        initial = audit(model, audit_rows, dose, full)
        opts = torch.optim.Adam((dose.doses,), lr=plan["lr"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opts, T_max=plan["steps"], eta_min=.012)
        w = plan["loss_weights"]
        candidates, measures = {}, {"full": initial}
        training = []
        for step in range(1, plan["steps"] + 1):
            opts.zero_grad(set_to_none=True)
            update = {"step": step}
            for i, domain in enumerate(DOMAINS):
                row = train[domain][((step - 1) * (3 if i else 1)) % len(train[domain])]
                loss = violation(local_gap(model, row), row["threshold"])
                (w[domain] * loss).backward()
                update[domain] = float(loss.detach())
            loss_drift = (dose.mass * (1 - dose.doses).square()).sum()
            (w["relative_gain_drift"] * loss_drift).backward()
            torch.nn.utils.clip_grad_norm_(dose.doses, 1.0)
            opts.step()
            scheduler.step()
            with torch.no_grad():
                dose.doses.clamp_(FLOOR, 1.)
            training.append(update)
            if step % plan["audit_every"] == 0:
                candidate = dose.doses.detach().clone()
                candidates[step] = candidate
                measures[str(step)] = audit(model, audit_rows, dose, candidate)
                print("audit", step, measures[str(step)], flush=True)
        eligible = [s for s in candidates if measures[str(s)]["retained_effective_square_energy"]
                    >= plan["min_retained_effective_square_energy"]]
        if not eligible:
            raise ValueError("No gain schedule preserving the frozen minimum additional weighted energy")
        chosen = min(eligible, key=lambda s: (rank_metric(plan, measures[str(s)]), s))
        tuned = candidates[chosen]
        amount = measures[str(chosen)]["retained_effective_square_energy"] ** .5
        uniform = torch.full_like(tuned, amount)
        measures["uniform_energy_match"] = audit(model, audit_rows, dose, uniform)
        final_train = {
            "baseline": audit(model, train, dose, full),
            "learned": audit(model, train, dose, tuned),
            "uniform_energy_match": audit(model, train, dose, uniform),
        }
    report = {
        "protocol_sha256": sha(LOCK), "chosen_step": chosen,
        "audit_code_margin_admitted": initial[CODE]["margin_loss"] - measures[str(chosen)][CODE]["margin_loss"]
                                      >= plan["code_audit_admission_epsilon"],
        "fit": final_train, "audit": measures, "updates": training,
        "learned_doses": tuned.detach().cpu().tolist(), "uniform_dose": amount,
        "unique_fit_tokens": sum(len(r["prompt"]) + len(r["accepted"])
                                 for d in histories.values() for r in d[TRAIN]),
        "unique_audit_tokens": sum(len(r["prompt"]) + len(r["accepted"])
                                   for d in histories.values() for r in d[AUDIT]),
        "trainable_runtime_group_scalars": tuned.numel(),
    }
    WRITE(FIT, report)
    print(FIT, chosen, report["audit_code_margin_admitted"], flush=True)


def exact_factors(tensors, config, doses):
    width = config["hidden_size"] // config["num_attention_heads"]
    state, changed = {}, 0
    orig_energy, new_energy = 0., 0.
    for key, current in tensors.items():
        if not key.endswith(".gains"):
            state[key] = current
            continue
        layer, side, _ = key.split(".")
        index = groups(tensors[f"{layer}.{side}.rows"], width)
        new = (current.float() * doses[int(layer), index]).to(current.dtype)
        changed += int((current != new).sum())
        energy = tensors[f"{layer}.{side}.coefficients"].float().square().sum(1)
        orig_energy += float((energy * current.float().square()).sum())
        new_energy += float((energy * new.float().square()).sum())
        state[key] = new
    if not changed:
        raise ValueError("The gain experiment produced no physical BF16 gain change")
    return state, changed, new_energy / orig_energy


@torch.inference_mode()
def export(plan):
    if RECEIPT.exists():
        verify(LOCK, READ(RECEIPT)["protocol_sha256"])
        return
    tuned = READ(FIT)
    verify(LOCK, tuned["protocol_sha256"])
    pathname = Path(plan["source"]["path"])
    for name, expected in (plan["source"]["shards"] | plan["source"]["metadata"]).items():
        verify(pathname / name, expected)
    config = READ(pathname / "config.json")
    fits = torch.tensor(tuned["learned_doses"], dtype=torch.float32)
    tensors = load_file(pathname / FACTOR_FILE)
    specs, detail = {}, {}
    for role, doses in zip(ROLES, (fits, torch.full_like(fits, tuned["uniform_dose"])), strict=True):
        final = WORK / role
        if final.exists():
            raise ValueError(f"Unregistered physical artifact {final}")
        state, changed, retained = exact_factors(tensors, config, doses)
        with TemporaryDirectory(prefix="candidate-", dir=WORK) as directory:
            artifact = Path(directory)
            for file in pathname.iterdir():
                if file.name == FACTOR_FILE:
                    continue
                if file.name == source.MODEL:
                    os.link(file, artifact / file.name)
                elif file.is_file():
                    shutil.copyfile(file, artifact / file.name)
            # The immutable shared base shard is included by content-addressed hard link.
            save_file(state, artifact / FACTOR_FILE, metadata={"format": "pt"})
            loaded = load_shared_qk_residual(artifact, "cpu")
            if sum(p.numel() for p in loaded.parameters()) != plan["source"]["parameters"]:
                raise ValueError("Portable gain candidate changed the physical budget")
            del loaded
            spec = source.NATIVE.model_record({
                "path": artifact, "parameters": plan["source"]["parameters"],
                "shards": plan["source"]["shards"] | {FACTOR_FILE: sha(artifact / FACTOR_FILE)},
            }) | {"path": str(final)}
            artifact.rename(final)
        specs[role] = spec
        detail[role] = {"changed_bf16_gains": changed, "retained_effective_square_energy": retained,
                        "exact_unchanged_base_shard": True, "basis_coefficients_indices_exact": True,
                        "exact_lm_head_and_same_ffn_funding": True}
        print(role, detail[role], flush=True)
    WRITE(RECEIPT, {"protocol_sha256": sha(LOCK), "fit_sha256": sha(FIT), "models": specs, "details": detail})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit", "export"))
    cli.add_argument("--gpu", type=int, default=4)
    args = cli.parse_args()
    settings, examples = freeze()
    if args.stage == "fit":
        fit(settings, examples, args.gpu)
    elif args.stage == "export":
        export(settings)
    else:
        print(LOCK, sha(LOCK), flush=True)
