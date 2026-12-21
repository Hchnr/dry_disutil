"""Test new end-versus-review decisions with a 2x2 native one-token factorial."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from scripts import olmo31_action_advantage_gate as probe
from scripts import olmo31_new_causal_author_decisions as new

io, trial = probe.io, probe.trial
REPORT = new.REPORT / "answer_punctuation"
WORK = new.WORK / "answer_punctuation"
LOCK = REPORT / "protocol.json"
ARMS = {
    "assert_inline": ".", "question_inline": "?",
    "assert_paragraph": ".\n\n", "question_paragraph": "?\n\n",
}


def freeze():
    if LOCK.exists():
        p = trial.read(LOCK)
        for source, digest in p["pins"].items():
            io.verify(Path(source), digest)
        return p
    panel = new.freeze()
    exact = trial.read(new.REPORT / "results.json")
    io.verify(new.LOCK, exact["protocol_sha256"])
    rejected = exact["outcomes"]["math"]["new_end_decision"]["rejected"]
    if len(rejected) != 2:
        raise ValueError("Factorial requires two independently authored correct-answer boundaries")
    parent = probe.freeze()
    receipt = trial.read(Path(parent["physical_receiver"]))
    tok = Tokenizer.from_file(str(Path(receipt["model"]["path"]) / "tokenizer.json"))
    tokens = {k: tok.encode(v, add_special_tokens=False).ids for k, v in ARMS.items()}
    if any(len(v) != 1 for v in tokens.values()):
        raise ValueError("Every punctuation decision must be precisely one native token")
    actions = {k: v[0] for k, v in tokens.items()}
    for row in rejected.values():
        if set(row["native_top4"]) != set(actions.values()):
            raise ValueError("Both correct authored boundaries must admit exactly the four punctuation actions")
    raw = new.WORK / "source_raw.json"
    io.verify(raw, exact["raw_sha256"])
    paths = (
        Path(__file__), new.LOCK, new.REPORT / "results.json", raw, probe.LOCK,
        Path(parent["physical_receiver"]), Path(probe.__file__),
    )
    z = {
        "pins": {str(p): io.sha(p) for p in paths},
        "source_held_math_decisions": rejected, "actions": actions, "action_text": ARMS,
        "native_top4_and_max_margin": 4.0, "design": (
            "Two distinct authored maths already reaching the exactly correct answer before a capped natural "
            "failure. All four native top4 actions form a punctuation factorial: assertion/question crossed "
            "with inline/paragraph separator. Observe full receiver decision signals and use the same "
            "one-token forced step, then release forever. First all eight duplicated slots must exactly replay "
            "the original paths and reproduce equal receiver vocabulary scores and final hidden states within "
            "each source; otherwise run each arm in the original eight-question layout, preserving its own "
            "native full replay and unaffected siblings. The original punctuation arm must exactly replay the "
            "original failure; no EOS is forced or artificially allowed."
        ),
        "primary": "Exact original answer and natural EOS on free suffix. Outcome only certifies conclusion behavior, not new calculation.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    io.write_json(LOCK, z)
    return z


def genuine(row, position, alternative, origin):
    expect = origin["tokens"][:position] + [alternative]
    if row["tokens"][:len(expect)] != expect:
        raise ValueError("Punctuation token was not the observed native state transition")
    return {
        "tokens": len(row["tokens"]), "finish": row["finish"], "answer": row["reason"],
        "strict": row["finish"] == "eos" and bool(row["pass"]), "first_free_tokens": row["tokens"][position + 1:position + 9],
    }


def run(device):
    config = freeze()
    plan = new.freeze()
    carrier = probe.freeze()
    receipt = trial.read(Path(carrier["physical_receiver"]))
    model, tok = probe.carrier.load_artifact(receipt, device, mode="pruned")
    source = trial.read(new.WORK / "source_raw.json")["receiver"]["math"]
    targets = config["source_held_math_decisions"]
    cases = {q["id"]: q for q in plan["cases"]["math"]}
    dupes, planned = [], {}
    for q, case in targets.items():
        for arm, action in config["actions"].items():
            key = f"{q}/{arm}"
            dupes.append(cases[q] | {"id": key})
            planned[key] = {"id": q, "arm": arm, "index": case["index"], "alternative": action}
    native, observed, _ = probe.trace(model, tok, plan, "math", dupes, planned)
    exact = all(probe.same(r, source[planned[k]["id"]]) for k, r in native.items())
    exact_state = True
    for q in targets:
        short = [cap for k, cap in observed.items() if planned[k]["id"] == q]
        for logits, h in short[1:]:
            exact_state &= bool(logits.equal(short[0][0]) and h.equal(short[0][1]))
    results, all_raw = {}, {}
    if exact and exact_state:
        modes = {"duplicate_batched_exact": True, "original_eight_layout_fallback": False}
        baseline, watches = native, observed
        scored, _, _ = probe.trace(model, tok, plan, "math", dupes, planned, force=True)
        for k, z in scored.items():
            info = planned[k]
            org = source[info["id"]]
            decision = watches[k][0]
            current = int(decision.argmax())
            delta = float(decision[current].float() - decision[info["alternative"]].float())
            if info["alternative"] not in decision.topk(4).indices.tolist() or delta > 4:
                raise ValueError("A claimed factorial action no longer satisfies the native reachability gate")
            if current == info["alternative"] and not probe.same(z, baseline[k]):
                raise ValueError("Identical-action arm did not reproduce exact native baseline")
            results.setdefault(info["id"], {})[info["arm"]] = genuine(z, info["index"], info["alternative"], org) | {
                "logit_deficit": delta, "same_original_action": current == info["alternative"],
            }
        all_raw = scored
    else:
        modes = {"duplicate_batched_exact": False, "original_eight_layout_fallback": True}
        rows = plan["cases"]["math"]
        base_watch = {k: {"index": q["index"]} for k, q in targets.items()}
        control, watch, _ = probe.trace(model, tok, plan, "math", rows, base_watch)
        if any(not probe.same(v, source[k]) for k, v in control.items()):
            raise ValueError("Native fallback layout changed the scored source paths")
        for arm, action in config["actions"].items():
            chosen = {k: q | {"alternative": action} for k, q in base_watch.items()}
            out, _, _ = probe.trace(model, tok, plan, "math", rows, chosen, force=True)
            for k, z in out.items():
                if k not in chosen:
                    if not probe.same(z, control[k]):
                        raise ValueError("Unaffected sibling changed in the original timing/layout")
                    continue
                position = targets[k]["index"]
                decision = watch[k][0]
                old = int(decision.argmax())
                delta = float(decision[old].float() - decision[action].float())
                if action not in decision.topk(4).indices.tolist() or delta > 4:
                    raise ValueError("Native fallback did not retain full factorial reachability")
                if old == action and not probe.same(z, control[k]):
                    raise ValueError("Identical-action fallback did not reproduce native exact baseline")
                results.setdefault(k, {})[arm] = genuine(z, position, action, control[k]) | {
                    "logit_deficit": delta, "same_original_action": old == action,
                }
                all_raw[f"{k}/{arm}"] = z
    path = WORK / "raw_factorial.json"
    io.write_json(path, {"protocol_sha256": io.sha(LOCK), "rows": all_raw})
    io.write_json(REPORT / "results.json", {
        "protocol_sha256": io.sha(LOCK), "raw_sha256": io.sha(path), "layout_control": modes, "outcomes": results,
    })
    print("actual same-state punctuation effects", modes, results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--device", default="cuda:4")
    args = parser.parse_args()
    freeze()
    print("frozen independently authored punctuation factorial", io.sha(LOCK), flush=True)
    if args.action == "run":
        run(args.device)
