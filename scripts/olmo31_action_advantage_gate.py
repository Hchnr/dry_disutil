"""Find one-step causal teacher advantages on a physically matched receiver."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_budgeted_math_router as carrier
from scripts import olmo31_expert_branch_writeback as experts
from scripts import olmo31_outcome_window_writeback as older
from scripts import olmo31_reachable_fork_merge as reach
from scripts import olmo31_whole_teacher_null_merge as whole

io, trial, native = reach.io, reach.trial, reach.native
REPORT = carrier.REPORT.parent / "action_advantage_gate"
WORK = carrier.WORK.parent / "olmo31_action_advantage_gate"
LOCK = REPORT / "protocol.json"
PROBES, SEED = 383, 202612220213
MAX_GAP, TOP, VETO = 4.0, 4, 0.005
DOMAINS = ("math", "code")


def priority(key):
    return hashlib.sha256(f"{SEED}/{key}".encode()).digest()


def freeze():
    if LOCK.exists():
        z = trial.read(LOCK)
        for p, sha in z["pins"].items():
            io.verify(Path(p), sha)
        return z
    carrier_plan = carrier.freeze()
    original_plan = whole.freeze()
    physical = carrier.REPORT / "physical.json"
    decisive = experts.WORK / "mining.json"
    known = trial.read(decisive)["found"]
    pools = (experts.freeze(), older.freeze())
    paths = set()
    source, held, support = {}, {}, {}
    guard = {q["id"] for rows in original_plan["guard"].values() for q in rows}
    for domain in DOMAINS:
        chosen = {}
        for plan, runner in zip(pools, (experts, older), strict=True):
            store = runner.WORK
            anchor = store / "train_fixed_masked.json"
            old = trial.read(anchor)
            io.verify(runner.LOCK, old["protocol_sha256"])
            paths.add(anchor)
            people = ("math31", "code31", "if_teacher") if runner == experts else ("code31", "math31")
            if domain == "math":
                people = tuple(sorted(people, key=lambda r: (r != "math31", r)))
            for role in people:
                raw = store / f"train_{role}.json"
                data = trial.read(raw)
                io.verify(runner.LOCK, data["protocol_sha256"])
                paths.add(raw)
                for item in plan["train"][domain]:
                    key = item["id"]
                    if key in guard or key == "math-train-algebra-0275":
                        continue
                    a = old["rows"][domain][key]
                    t = data["rows"][domain][key]
                    if a["pass"] or not t["pass"] or t["finish"] != "eos":
                        continue
                    # Prefer separately witnessed viable one-action proposals for discovery, not for held scores.
                    witness = known.get(key, {})
                    rank = (role != witness.get("teacher"), role != ("math31" if domain == "math" else "code31"))
                    best = chosen.get(key)
                    if best is None or rank < best["selection_rank"]:
                        chosen[key] = {
                            "row": item, "teacher": role, "teacher_tokens": t["tokens"],
                            "selection_rank": rank, "prior_single_action": bool(witness),
                        }
        order = sorted(chosen, key=lambda k: (not chosen[k]["prior_single_action"], priority(k)))[:12]
        source[domain] = [chosen[k]["row"] for k in order]
        support[domain] = {k: {f: v for f, v in chosen[k].items() if f not in ("row", "selection_rank")} for k in order}
        held[domain] = [q for q in original_plan["author_check"][domain] if q["id"] not in chosen]
        if len(source[domain]) < 3 or len(held[domain]) < 6:
            raise ValueError(f"Not enough teacher-supported construction or separate author validation for {domain}")
    fit_tokens = {tuple(q["input_ids"]) for rows in source.values() for q in rows}
    held_tokens = {tuple(q["input_ids"]) for rows in held.values() for q in rows}
    if fit_tokens & held_tokens:
        raise ValueError("Discovery and held authors have a tokenized prompt collision")
    paths.update((Path(__file__), Path(carrier.__file__), physical, carrier.LOCK, whole.LOCK, experts.LOCK,
                  older.LOCK, decisive, Path(original_plan["originals"]["guard"]),
                  whole.REPORT / "independent_protocol.json", Path("src/drydistill/olmo_decode.py")))
    z = original_plan | {
        "pins": {str(p): io.sha(p) for p in sorted(paths)}, "physical_receiver": str(physical),
        "discovery": source, "proposal_teachers": support, "author_check": held,
        "probe_capacity": PROBES, "minimum_guard_cosine_separation": VETO,
        "search": (
            "Natural archived complete-teacher successes vs original failures, then recapture this physically "
            "narrow receiver. Only first actual teacher-vs-receiver divergent emitted action within first 256 "
            "and before latter half of teacher output. A nonspecial teacher proposal must be native top4 and "
            "within four logits. Reproduce exact native no-op tokens at the same cache before forcing only "
            "the proposed one action. Further continuation is free and must naturally pass with actual EOS. "
            "Presented prefix alone must not already pass."
        ),
        "function": (
            "One true changed token per request, only original winner/proposal action pairs physically witnessed "
            "to repair a complete outcome. Nearest BF16 normalized successful intervention state must exceed "
            "nearest successful anchor guard state by >=0.005 cosine, and proposal remains native top4 "
            "within 4 logits. Constant and deterministic prototype-coordinate permutation use identical "
            "pair, reachability and intervention budgets; no-op does not alter token decisions."
        ),
        "control": (
            "Always evaluate no-op, constant, matched permutation, and advantage gate on the same physical "
            "stored tensors. All ten original naturally passing guards must still pass. Held author gains "
            "must include both mathematics and actual executable benign programs, preserve existing held "
            "successes, and exceed no-op/constant/permutation before fresh blind may be scored."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, z)
    return z


class ObserveHead(torch.nn.Module):
    def __init__(self, plain):
        super().__init__()
        self.plain = plain
        self.states = None

    def forward(self, x):
        self.states = x
        return self.plain(x)


class DecisionTrace(Decoder):
    def __init__(self, model, context, full_history=False):
        self.target = {}
        self.forced = {}
        self.views = {}
        self.history = None
        if full_history:
            self.history = torch.empty((native.BATCH, context, model.config.hidden_size),
                                       device=next(model.parameters()).device, dtype=model.dtype)
        super().__init__(model, batch=native.BATCH, context=context)

    def _step(self):
        logits = self.forward(self.token, self.slots, self.position)
        return logits.argmax(-1), logits, self.model.lm_head.states

    def preserve(self, slot, values, state):
        if slot in self.target:
            self.views[slot] = (values.clone(), state.clone())

    def prefill(self, seq, slots):
        z = super().prefill(seq, slots)
        states = self.model.lm_head.states
        for j, (s, ids) in enumerate(zip(slots, seq, strict=True)):
            pos = len(ids) - 1
            if self.history is not None:
                self.history[s, pos] = states[j]
            if self.target.get(s) == pos:
                self.preserve(s, z[j], states[j])
        if self.forced:
            z = z.clone()
            for j, (s, ids) in enumerate(zip(slots, seq, strict=True)):
                a = self.forced.get(s)
                if a and a[0] == len(ids) - 1:
                    z[j, a[1]] = torch.inf
        return z

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        greedy, logits, states = self.output
        choices = greedy.tolist()
        if self.history is not None:
            where = torch.where(self.position > 0, self.position, self.context - 1).long()
            self.history[self.slots.long(), where] = states
        for slot, n in enumerate(lengths):
            if n == self.target.get(slot):
                self.preserve(slot, logits[slot], states[slot])
            command = self.forced.get(slot)
            if command and n == command[0]:
                choices[slot] = command[1]
        return choices


@torch.inference_mode()
def trace(model, tok, plan, domain, rows, watch=None, force=False, full_history=False):
    n = native.CAPS[domain]
    context = ((max(len(q["input_ids"]) for q in rows) + n + 127) // 128) * 128
    observed, result, positions = {}, {}, []
    prior = model.lm_head
    model.lm_head = ObserveHead(prior)
    try:
        with decoder_layer_rope():
            dec = DecisionTrace(model, context, full_history)
            for start in range(0, len(rows), native.BATCH):
                batch = rows[start:start + native.BATCH]
                by_slot = {q["id"]: i for i, q in enumerate(batch)}
                dec.views.clear()
                dec.target = {
                    by_slot[k]: len(batch[by_slot[k]]["input_ids"]) - 1 + v["index"]
                    for k, v in (watch or {}).items() if k in by_slot
                }
                dec.forced = {
                    by_slot[k]: (dec.target[by_slot[k]], v["alternative"])
                    for k, v in (watch or {}).items() if k in by_slot
                } if force else {}
                witness = native.external.WitnessTokenizer(tok)
                for q, text, count, finish in dec.generate(
                    [(q, q["input_ids"], n) for q in batch], plan["stops"], witness, lambda *_: False
                ):
                    k = q["id"]
                    ids = list(witness.ids)
                    checked, reason = native.external.correct(domain, q, text)
                    result[k] = {
                        "id": k, "tokens": ids, "finish": finish, "text": text, "reason": reason,
                        "pass": checked and (finish == "eos" or domain != "math"),
                    }
                    if len(ids) != count:
                        raise ValueError("Native generation witness lost a decision")
                    s = by_slot[k]
                    if s in dec.target:
                        observed[k] = dec.views[s]
                    if full_history and result[k]["pass"]:
                        begin = len(q["input_ids"]) - 1
                        last = begin + count + int(finish == "eos")
                        positions.append(dec.history[s, begin:last].clone())
    finally:
        model.lm_head = prior
    return result, observed, positions


def same(a, b):
    return (a["tokens"], a["finish"], a["pass"]) == (b["tokens"], b["finish"], b["pass"])


def propose(plan, domain, exact):
    operations = {}
    for k, teacher in plan["proposal_teachers"][domain].items():
        origin = exact[k]
        if origin["pass"]:
            continue
        a, b = origin["tokens"], teacher["teacher_tokens"]
        i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if i is None or i > 256 or 2 * i >= len(b) or b[i] >= min(plan["stops"]):
            continue
        operations[k] = {
            "id": k, "index": i, "prefix": a[:i], "winner": a[i],
            "alternative": b[i], "teacher": teacher["teacher"], "domain": domain,
        }
    return operations


def select_bank(positives, protected):
    pos = torch.stack([h for _, h in positives]).float()
    pos = torch.nn.functional.normalize(pos, dim=-1)
    neg = torch.nn.functional.normalize(torch.cat(protected).float(), dim=-1)
    similarity = neg @ pos.T
    selected = []
    for j in range(similarity.shape[1]):
        selected += similarity[:, j].argsort(descending=True, stable=True)[:24].tolist()
    hard = sorted(set(selected))
    needed = PROBES - len(pos)
    if len(hard) > needed:
        hard = similarity.amax(-1).topk(needed).indices.tolist()
    remainder = sorted(set(range(len(neg))) - set(hard))
    filler = [remainder[(len(remainder) * j) // (needed - len(hard))]
              for j in range(needed - len(hard))]
    chosen = neg[hard + filler]
    probes = torch.cat((pos, chosen)).bfloat16().contiguous().cpu()
    if probes.shape != (PROBES, 4096):
        raise ValueError("Action memory does not match its physical reserved budget")
    # This diagnostic does not change the fixed threshold or select a checkpoint.
    real_pos = probes[:len(pos)].to(pos.device).float()
    real_neg = probes[len(pos):].to(pos.device).float()
    actual = (pos * real_pos).sum(-1) - (pos @ real_neg.T).amax(-1)
    return probes, len(hard), actual.tolist()


def mine(plan, device):
    receipt = trial.read(Path(plan["physical_receiver"]))
    model, tok = carrier.load_artifact(receipt, device, mode="pruned")
    all_candidates, positives, full_guards, tallies = {}, [], [], {}
    for domain, queue in plan["discovery"].items():
        free, _, _ = trace(model, tok, plan, domain, queue)
        proposal = propose(plan, domain, free)
        control, captured, _ = trace(model, tok, plan, domain, queue, proposal)
        if any(not same(x, free[k]) for k, x in control.items()):
            raise ValueError("Original pruned control does not reproduce own free trajectory")
        allowed = {}
        for k, rule in proposal.items():
            logits, h = captured[k]
            top = logits.topk(TOP).indices.tolist()
            winner = int(logits.argmax())
            if winner != rule["winner"]:
                raise ValueError("Saved native winner not reproducible")
            deficit = float(logits[winner].float() - logits[rule["alternative"]].float())
            info = rule | {"native_top4": top, "deficit": deficit, "eligible": rule["alternative"] in top and deficit <= MAX_GAP}
            all_candidates[k] = info
            if info["eligible"]:
                allowed[k] = info
        if allowed:
            alternate, _, _ = trace(model, tok, plan, domain, queue, allowed, force=True)
            if any(not same(free[k], v) for k, v in alternate.items() if k not in allowed):
                raise ValueError("Isolation of one-action forced rollout failed on an untouched author")
            for k, v in allowed.items():
                case = next(q for q in queue if q["id"] == k)
                result = alternate[k]
                supplied = v["prefix"] + [v["alternative"]]
                prefix_pass, _ = native.external.correct(domain, case, tok.decode(supplied, skip_special_tokens=False))
                if result["tokens"][:len(supplied)] != supplied:
                    raise ValueError("Teacher forced action was not actually observed in receiver trajectory")
                v.update({
                    "own_outcome": {n: free[k][n] for n in ("pass", "finish", "reason")},
                    "forced_outcome": {n: result[n] for n in ("pass", "finish", "reason")},
                    "own_length": len(free[k]["tokens"]), "forced_length": len(result["tokens"]),
                    "verified": bool(not prefix_pass and result["pass"] and result["finish"] == "eos"
                                     and len(result["tokens"]) > len(supplied)),
                })
                if v["verified"]:
                    positives.append((v, captured[k][1]))
        reference, _, acts = trace(model, tok, plan, domain, plan["guard"][domain], full_history=True)
        if any(not v["pass"] for v in reference.values()):
            raise ValueError("Existing physical narrow receiver fails a base protection")
        full_guards.extend(acts)
        tallies[domain] = {
            "source_free": len(free), "source_teacher_divergence": len(proposal), "native_reachable": len(allowed),
            "causal_verified": sum(v["domain"] == domain for v, _ in positives),
            "guard_positions": sum(len(x) for x in acts),
        }
        print("actual single-action candidate discovery", domain, tallies[domain], flush=True)
    evidence = {
        "protocol_sha256": io.sha(LOCK), "by_domain": tallies, "events": all_candidates,
        "eligible_for_fit": {v["domain"] for v, _ in positives} == set(DOMAINS),
    }
    if evidence["eligible_for_fit"]:
        bank, hard, margin = select_bank(positives, full_guards)
        path = WORK / "state_probes.safetensors"
        save_file({"lm_head.probes": bank}, path, metadata={"format": "pt"})
        bank_info = {
            "probes": PROBES, "positive_count": len(positives), "hard_guard_count": hard,
            "positive_states": [{k: i[k] for k in ("id", "domain", "teacher", "winner", "alternative", "index")}
                                for i, _ in positives],
            "own_over_success_guard_cosine_separation": margin, "sha256": io.sha(path),
        }
        evidence["physical_bank"] = bank_info
    io.write_json(REPORT / "discovery.json", evidence)
    print("frozen causal result", tallies, evidence["eligible_for_fit"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "mine"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    p = freeze()
    print("frozen one-action advantage", io.sha(LOCK),
          {d: (len(p["discovery"][d]), len(p["author_check"][d])) for d in DOMAINS}, flush=True)
    if args.action == "mine":
        mine(p, args.device)
