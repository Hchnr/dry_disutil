"""Freeze and verify one-action expert proposals on the receiver's original KV path."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import olmo31_full_outcome_transfer as full
from scripts import olmo31_outcome_window_writeback as window

io, trial, native = full.io, full.trial, window.old
REPORT = full.REPORT.parent / "reachable_fork_merge"
WORK = full.WORK.parent / "olmo31_reachable_fork_merge"
LOCK = REPORT / "protocol.json"
ROLES = {"math": "math31", "code": "code31"}
EDIT = ("model.layers.18.mlp.down_proj", "model.layers.24.self_attn.o_proj")
SAMPLES = (0, 1, 2, 4, 8, 16, 32, 64)
TOP, GAP, REL = 4, 4.0, 0.004


def read_pinned(path, lock):
    data = trial.read(Path(path))
    io.verify(lock, data["protocol_sha256"])
    return data["rows"]


def freeze():
    if LOCK.exists():
        plan = trial.read(LOCK)
        for path, digest in plan["pins"].items():
            io.verify(path, digest)
        return plan
    earlier = full.freeze()
    source = window.freeze()
    if source["anchor"] != earlier["anchor"] or source["stops"] != earlier["stops"]:
        raise ValueError("Original-window donors and current receiver are incompatible")
    wanted = ("fixed_masked", "math31", "code31")
    pages = {k: window.WORK / f"train_{k}.json" for k in wanted}
    pages["guard"] = full.WORK / "guard_fixed_masked.json"
    original = read_pinned(pages["fixed_masked"], window.LOCK)
    teachers = {k: read_pinned(pages[k], window.LOCK) for k in wanted[1:]}
    protected = read_pinned(pages["guard"], full.LOCK)
    queues = {}
    proposals = {}
    for domain, role in ROLES.items():
        rows = source["train"][domain]
        teacher = teachers[role][domain]
        receiver = original[domain]
        queues[domain] = rows
        for row in rows:
            key = row["id"]
            bad, good = receiver[key], teacher[key]
            if bad["pass"] or not good["pass"] or good["finish"] != "eos":
                continue
            a, b = bad["tokens"], good["tokens"]
            pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            if pos is None or 2 * pos >= len(b):
                continue
            proposals[key] = {
                "domain": domain, "teacher": role, "index": pos, "prefix": a[:pos],
                "recipient": a[pos], "alternative": b[pos],
            }
    guard = {
        d: [row for row in rows if protected[d][row["id"]]["pass"]]
        for d, rows in earlier["guard"].items()
    }
    if sum(map(len, guard.values())) != 10 or set(proposals) & {q["id"] for rows in guard.values() for q in rows}:
        raise ValueError("Frozen ten true author safeguards must be separate")
    # Keep the original queue even when a guard has no fitting sample.
    pins = (
        Path(__file__), window.LOCK, full.LOCK, *pages.values(), Path(native.__file__),
        Path("src/drydistill/olmo_decode.py"), Path("src/drydistill/olmo_rope.py"),
    )
    plan = {
        "pins": {str(p): io.sha(p) for p in pins},
        "parameters": earlier["parameters"], "anchor": earlier["anchor"], "models": earlier["models"],
        "stops": earlier["stops"], "construction": queues, "guard": earlier["guard"],
        "proposals": proposals, "originals": {k: str(p) for k, p in pages.items()},
        "decision": {"top": TOP, "max_logit_deficit": GAP, "anchor_actions": list(SAMPLES)},
        "case_rule": (
            "Take each frozen author where natural matched specialist succeeds with EOS and receiver fails. "
            "Use only its first differing token in the first half of the successful natural donor output. "
            "On original receiver cache require native top 4 and <=4 logit "
            "gap, no special or terminal token. Exact replay of receiver action must fail identically. Only the "
            "alternative action may differ, then all later actions free. Positive math requires strict answer and "
            "native EOS, code requires independent execution and native EOS; no externally supplied suffix."
        ),
        "fit_rule": (
            "Two internal matrices, fixed local chosen-vs-current-competitor action margin, minimum-norm constrained "
            "step targeting +0.25 raw logits, measured as actual positive native full-vocabulary top margin. Protect "
            "the minimum-margin sampled nonterminal and actual terminal actions of all 10 naturally successful guards. "
            "Zero linear effect at sampled margin constraints, actual native guard must keep all 10 successes. "
            "Control separately fixed-seed row-permuted physical direction projected off the same linear guards and "
            "matched per-matrix BF16 squared motion; maximum candidate relative motion 0.4%, match within 0.5%."
        ),
        "admission": (
            "Require actual alternative success for both named specialists; physical BF16 must actually choose "
            "both supported-domain actions at their original common contexts, preserve all 10 author outcomes and "
            "recover >=2 source items naturally. Only then score the still-separate fresh independent panel."
        ),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, plan)
    return plan


class DecisionDecoder(Decoder):
    def __init__(self, model, context):
        self.wants = {}
        self.found = defaultdict(dict)
        super().__init__(model, batch=native.BATCH, context=context)

    def _step(self):
        z = self.forward(self.token, self.slots, self.position)
        return z, z.argmax(-1)

    def observe(self, logits, slot, pos, wanted):
        ids = logits.argsort(descending=True, stable=True)[:8]
        info = {"ids": ids.tolist(), "scores": logits[ids].float().tolist()}
        if wanted is not None:
            info["proposal_score"] = float(logits[wanted])
        self.found[slot][pos] = info

    def step(self, tokens, lengths):
        self.position.copy_(torch.as_tensor(lengths, dtype=torch.int32))
        self.token[:, 0].copy_(torch.as_tensor(tokens, dtype=torch.long))
        self.graph.replay()
        z, result = self.output
        for slot, length in enumerate(lengths):
            if length in self.wants.get(slot, {}):
                self.observe(z[slot], slot, length, self.wants[slot][length])
        return result.tolist()

    def prefill(self, seq, slots):
        logits = super().prefill(seq, slots)
        for j, (ids, slot) in enumerate(zip(seq, slots, strict=True)):
            length = len(ids) - 1
            if length in self.wants.get(slot, {}):
                self.observe(logits[j], slot, length, self.wants[slot][length])
        return logits


@torch.inference_mode()
def trace(model, tok, plan, domain, queue, watches=None, forced=None):
    watches, forced = watches or {}, forced or {}
    cap = native.CAPS[domain]
    ctx = ((max(len(r["input_ids"]) for r in queue) + cap + 127) // 128) * 128
    rows, choices = {}, {}
    with decoder_layer_rope():
        d = DecisionDecoder(model, ctx)
        occupy_prefill, occupy_step = d.prefill, d.step
        for start in range(0, len(queue), native.BATCH):
            block = queue[start : start + native.BATCH]
            points = [len(q["input_ids"]) for q in block]
            slots = {q["id"]: j for j, q in enumerate(block)}
            supply = [forced.get(q["id"], []) for q in block]
            last = [None] * native.BATCH
            d.wants = {
                slots[key]: {points[slots[key]] + pos - 1: word for pos, word in v.items()}
                for key, v in watches.items() if key in slots
            }
            d.found.clear()

            def prefill(inputs, active):
                scores = occupy_prefill(inputs, active)
                if any(supply):
                    scores = scores.clone()
                    for j, slot in enumerate(active):
                        if supply[slot]:
                            scores[j, supply[slot][0]] = torch.inf
                for slot, tok_id in zip(active, scores.argmax(-1).tolist(), strict=True):
                    last[slot] = tok_id
                return scores

            def step(ids, positions):
                result = occupy_step(ids, positions)
                for j, data in enumerate(supply):
                    k = positions[j] - points[j] + 1
                    if 0 < k < len(data):
                        result[j] = data[k]
                last[:] = result
                return result

            d.prefill, d.step = prefill, step
            witness = native.external.WitnessTokenizer(tok)
            try:
                items = [(q, q["input_ids"], cap) for q in block]
                for q, text, n, finish in d.generate(items, plan["stops"], witness, lambda *_: False):
                    key, actions = q["id"], list(witness.ids)
                    slot = slots[key]
                    stop = last[slot] if finish == "eos" else None
                    forced_ids = supply[slot]
                    if len(actions) != n or actions[: len(forced_ids)] != forced_ids:
                        raise ValueError("Native generated and forced token receipt disagree")
                    if stop is not None and stop not in plan["stops"]:
                        raise ValueError("Invalid observed terminal ID")
                    passed, remark = native.external.correct(domain, q, text)
                    rows[key] = {
                        "id": key, "tokens": actions, "text": text, "finish": finish, "actual_stop": stop,
                        "pass": bool(passed and (domain != "math" or stop is not None)),
                        "answer_or_execution": remark,
                    }
                for q in block:
                    key = q["id"]
                    slot = slots[key]
                    choices[key] = {
                        p - points[slot] + 1: value for p, value in d.found[slot].items()
                    }
            finally:
                del d.prefill, d.step
    return rows, choices


def equal_path(a, b):
    return (a["tokens"], a["finish"]) == (b["tokens"], b["finish"])


def summarize_trajectory(row):
    return {
        "pass": row["pass"], "finish": row["finish"], "actual_stop": row["actual_stop"],
        "n": len(row["tokens"]), "answer_or_execution": row["answer_or_execution"],
    }


def mine(plan, device):
    net, tok = native.load_model(plan["anchor"], device)
    src = read_pinned(plan["originals"]["fixed_masked"], window.LOCK)
    gold = read_pinned(plan["originals"]["guard"], full.LOCK)
    results, records, return_guards, totals = {}, [], [], {}
    for domain, queue in plan["construction"].items():
        proposals = {k: x for k, x in plan["proposals"].items() if x["domain"] == domain}
        watches = {k: {x["index"]: x["alternative"]} for k, x in proposals.items()}
        actual, choices = trace(net, tok, plan, domain, queue, watches)
        if any(not equal_path(r, src[domain][k]) for k, r in actual.items()):
            raise ValueError(f"Receiver construction paths differ from original batch: {domain}")
        own, teacher = {}, {}
        for key, data in proposals.items():
            z = choices[key][data["index"]]
            if z["ids"][0] != data["recipient"]:
                raise ValueError("Observed receiver action disagrees with fixed teacher trace")
            alt = data["alternative"]
            gap = z["scores"][0] - z["proposal_score"]
            rank = z["ids"].index(alt) + 1 if alt in z["ids"] else None
            allowed = rank is not None and rank <= TOP and gap <= GAP and alt < min(plan["stops"])
            results[key] = {
                **data, "native_top": z, "native_rank": rank, "logit_deficit": gap, "eligible": bool(allowed),
                "token_strings": [tok.decode([i], skip_special_tokens=False) for i in (data["recipient"], alt)],
            }
            if allowed:
                own[key], teacher[key] = data["prefix"] + [data["recipient"]], data["prefix"] + [alt]
        if own:
            baseline, _ = trace(net, tok, plan, domain, queue, forced=own)
            switched, _ = trace(net, tok, plan, domain, queue, forced=teacher)
            if any(not equal_path(b, actual[k]) for k, b in baseline.items()):
                raise ValueError("Own-action causal control did not reproduce every original trajectory")
            if any(not equal_path(switched[k], actual[k]) for k in actual.keys() - teacher.keys()):
                raise ValueError("Untouched author companion changed in donor-action replay")
            for key in own:
                r, b, s = results[key], baseline[key], switched[key]
                supplied = tok.decode(teacher[key], skip_special_tokens=False)
                prefix_pass, _ = native.external.correct(domain, next(q for q in queue if q["id"] == key), supplied)
                r.update({
                    "own_action": summarize_trajectory(b), "teacher_action": summarize_trajectory(s),
                    "supplied_prefix_alone_passes": bool(prefix_pass),
                    "verified_outcome": bool(
                        s["pass"] and s["actual_stop"] in plan["stops"] and not b["pass"] and not prefix_pass
                        and len(s["tokens"]) > len(teacher[key])
                    ),
                })
                if r["verified_outcome"]:
                    records.append(r | {"own_raw": b, "teacher_raw": s})
        totals[domain] = {
            "eligible": len(own), "verified": sum(x["domain"] == domain for x in records),
            "scouting_generated_positions": sum(len(r["tokens"]) for r in actual.values())
            + (sum(len(r["tokens"]) for r in baseline.values()) + sum(len(r["tokens"]) for r in switched.values())
               if own else 0),
        }
        print("author forks", domain, totals[domain], flush=True)
        queue_g = plan["guard"][domain]
        watches = {
            k: {i: None for i in (*[i for i in SAMPLES if i < len(r["tokens"])], len(r["tokens"]))}
            for k, r in gold[domain].items() if r["pass"]
        }
        baseline, g_choices = trace(net, tok, plan, domain, queue_g, watches)
        if any(not equal_path(r, gold[domain][k]) for k, r in baseline.items()):
            raise ValueError("Observed guard path differs from physical anchor archive")
        for key, watched in watches.items():
            row, points = gold[domain][key], g_choices[key]
            end = len(row["tokens"])
            early = min(set(watched) - {end}, key=lambda i: (points[i]["scores"][0] - points[i]["scores"][1], i))
            for kind, index in (("weak", early), ("eos", end)):
                z = points[index]
                word = row["actual_stop"] if index == end else row["tokens"][index]
                if z["ids"][0] != word:
                    raise ValueError(f"Original safeguard action unexpected: {key} {kind}")
                return_guards.append({
                    "id": key, "domain": domain, "kind": kind, "index": index, "prefix": row["tokens"][:index],
                    "chosen": word, "rival": z["ids"][1], "native_margin": z["scores"][0] - z["scores"][1],
                })
        totals[domain]["guard_generated_positions"] = sum(len(r["tokens"]) for r in baseline.values())
    evidence = WORK / "native_branches.json"
    io.write_json(evidence, {"protocol_sha256": io.sha(LOCK), "verified": records, "guards": return_guards})
    io.write_json(REPORT / "scout.json", {
        "protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(evidence),
        "totals": totals, "proposals": results, "hard_guard_states": len(return_guards),
        "eligible_to_fit": set(r["domain"] for r in records) == set(ROLES),
    })
    print("frozen receiver branch evidence", totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "mine"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    protocol = freeze()
    print("frozen", io.sha(LOCK), len(protocol["proposals"]), flush=True)
    if args.action == "mine":
        mine(protocol, args.device)
