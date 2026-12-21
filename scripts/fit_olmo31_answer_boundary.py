"""Fit pre-answer-safe EOS transfer from Code on identical anchor prefixes."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_rope import olmo_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import eval_olmo31_answer_boundary as trial
from scripts.ifeval_run import sha, verify, write_json
from scripts.query_layered_frontier import write_student

PLAN = trial.REPORT / "fit_protocol.json"
HEAD = "lm_head.weight"
CALIBRATION = ("fit", "shadow")
DESIGN = dict(
    minimum_donor_margin_improvement=0.125, maximum_anchor_gap=1.5, minimum_fit_questions=6,
    minimum_shadow_questions=3, maximum_requested_gain=1.5, desired_lead=0.125, penalty_ridge=0.05,
    minimum_shadow_flips=2, maximum_premature_flips=0, maximum_control_dose_error=0.03,
)
read = trial.read


def freeze():
    p = trial.freeze()
    if PLAN.exists():
        rules = read(PLAN)
        for filename, digest in rules["sources"].items():
            verify(Path(filename), digest)
        return p, rules
    sources = (Path(__file__), trial.LOCK, Path(native.__file__), Path("src/drydistill/olmo_rope.py"))
    rules = {
        "sources": {str(path): sha(path) for path in sources}, "design": DESIGN,
        "method": "First complete answer declaration on the original anchor trajectory. Label only "
                  "unambiguous declarations agreeing with the reference. Collect preceding native decisions "
                  "and orthogonally protect them and separate working code references. Capture Code's native "
                  "full-prefix EOS preference against the same anchor-selected alternative. Write only the "
                  "existing EOS row, using frozen competitive margins and the reference cohort. Controls are "
                  "a Gaussian orientation and a mean prefix direction within the same protected complement, "
                  "with individually matched BF16 squared weight displacement.",
    }
    write_json(PLAN, rules)
    return p, rules


def targets(tok, case, ids, finish):
    answer = trial.rational.rational(case["answer"])
    positive = next(
        (k for k in range(8, len(ids) + int(finish == "eos")) if trial.boundary(
            tok.decode(ids[:k], skip_special_tokens=False), k == len(ids) and finish == "eos"
        ) == answer),
        None,
    )
    end = positive if positive is not None else len(ids)
    offsets = (1, 2, 4, 8, 16, 32)
    negative = {max(1, end - bound) for bound in offsets} | {end // 4, end // 2, 3 * end // 4}
    result = {i: False for i in negative if 0 < i < end}
    if positive is not None:
        result[positive] = True
    return result


def paths(split):
    return trial.WORK / f"{split}_features.pt", trial.REPORT / f"{split}_features.json"


@torch.inference_mode()
def capture_anchor(split, device):
    p, _ = freeze()
    model, tok, _ = trial.model_for(p, "fusion", split, device)
    cases = [(x, x["input"], x["cap"]) for x in p["splits"][split]]
    original = {row["id"]: row for row in trial.records(p, "fusion", split)}
    id_for_prompt = {tuple(ids): x["id"] for x, ids, _ in cases}
    offsets = {x["id"]: len(ids) for x, ids, _ in cases}
    picks = {x["id"]: targets(tok, x, original[x["id"]]["tokens"], original[x["id"]]["finish"])
             for x, _, _ in cases}
    active, rows = {}, {}
    with decoder_layer_rope():
        decoder, graph = native.graph_decoder(model, p)
        do_prefill, do_step = decoder.prefill, decoder.step

        def prefill(seq, slots):
            for slot, ids in zip(slots, seq, strict=True):
                active[slot] = id_for_prompt[tuple(ids)]
            return do_prefill(seq, slots)

        def step(tokens, lengths):
            out = do_step(tokens, lengths)
            for slot, key in active.items():
                pos = lengths[slot] - offsets[key] + 1
                if pos not in picks[key]:
                    continue
                full = graph["logits"][slot]
                winner = out[slot]
                if int(full.argmax()) != winner or (key, pos) in rows:
                    raise ValueError("Wrong native graph position or duplicate feature")
                alternatives = full.clone()
                alternatives[p["stops"]] = -torch.inf
                competitor = int(alternatives.argmax())
                rows[key, pos] = {
                    "hidden": graph["input"][slot].cpu().clone(), "correct_boundary": picks[key][pos],
                    "winner": winner, "competitor": competitor, "alternative_logit": float(full[competitor]),
                    "original_eos_logit": float(full[trial.EOS]), "second_eos_logit": float(full[p["stops"][1]]),
                }
            return out

        witness = trial.WitnessTokenizer(tok)
        with patch.object(decoder, "prefill", prefill), patch.object(decoder, "step", step):
            for item, _, _, finish in decoder.generate(cases, p["stops"], witness, lambda *_: False):
                key = item["id"]
                if list(witness.ids) != original[key]["tokens"] or finish != original[key]["finish"]:
                    raise ValueError(f"Selected states changed ghost trajectory for {key}")
    if set(rows) != {(key, pos) for key, positions in picks.items() for pos in positions}:
        raise ValueError("The unchanged replay lacks one or more frozen positions")
    path, receipt = paths(split)
    torch.save(rows, path)
    write_json(receipt, {"fit_protocol_sha256": sha(PLAN), "path": str(path), "features_sha256": sha(path),
                         "native_run_sha256": sha(trial.run_path("fusion", split)), "states": len(rows),
                         "correct_boundaries": sum(x["correct_boundary"] for x in rows.values())})
    print(split, "native active states", len(rows), "correct boundaries",
          sum(x["correct_boundary"] for x in rows.values()), flush=True)


def observations(p, split):
    path, receipt = paths(split)
    audit = read(receipt)
    verify(PLAN, audit["fit_protocol_sha256"])
    verify(trial.run_path("fusion", split), audit["native_run_sha256"])
    verify(path, audit["features_sha256"])
    features = torch.load(path, weights_only=True, map_location="cpu")
    return features, {r["id"]: r for r in trial.records(p, "fusion", split)}


@torch.inference_mode()
def capture_code(device):
    p, _ = freeze()
    model, _, _ = trial.model_for(p, "code", "independent", device)
    result, tokens = {}, 0
    with olmo_layer_rope(model):
        for split in CALIBRATION:
            states, original = observations(p, split)
            by_case = {x["id"]: x for x in p["splits"][split]}
            result[split] = []
            for (key, idx), state in states.items():
                if not state["correct_boundary"]:
                    continue
                prompt = by_case[key]["input"]
                ids = prompt + original[key]["tokens"][:idx]
                tokens += len(ids)
                logits = model(torch.tensor([ids], device=device), use_cache=False, logits_to_keep=1).logits[0, 0]
                result[split].append(
                    {"id": key, "position": idx, "native_input_tokens": len(ids),
                     "code_margin": float(logits[trial.EOS]) - float(logits[state["competitor"]]),
                     "code_own_top1": int(logits.argmax())}
                )
    out = trial.REPORT / "donor_same_prefix.json"
    write_json(out, {"fit_protocol_sha256": sha(PLAN), "observations": result, "input_tokens": tokens,
                     "anchor_feature_sha256": {split: sha(paths(split)[0]) for split in CALIBRATION}})
    print("same-prefix Code", {split: len(rows) for split, rows in result.items()}, tokens, flush=True)


@torch.inference_mode()
def code_guard(model):
    rows = dict(fit=[], shadow=[])
    marks = dict(fit=[], shadow=[])
    with olmo_layer_rope(model):
        for case in trial.trial.old_guard.checked()["cases"]["code"]:
            ids = torch.tensor([case["input"]], device=model.device)
            hidden = model.model(ids, use_cache=False).last_hidden_state[0, case["positions"]]
            logits = model.lm_head(hidden)
            alt = logits.clone()
            alt[:, trial.EOS] = -torch.inf
            rows[case["subset"]].append(hidden.float())
            marks[case["subset"]].append((alt.amax(1).float(), logits.argmax(1)))
    return ({key: torch.cat(values) for key, values in rows.items()},
            {key: tuple(torch.cat(x) for x in zip(*values, strict=True)) for key, values in marks.items()})


def columns(observed, teacher, rules):
    out = []
    for evidence in teacher:
        key = evidence["id"], evidence["position"]
        row = observed[key]
        anchor_margin = row["original_eos_logit"] - row["alternative_logit"]
        gain = evidence["code_margin"] - anchor_margin
        if (row["winner"] not in (trial.EOS, 100265)
                and -rules["maximum_anchor_gap"] <= anchor_margin <= 0
                and gain >= rules["minimum_donor_margin_improvement"]):
            out.append(key)
    return out


def complement(guard):
    gram = guard @ guard.T
    values, basis = torch.linalg.eigh(gram)
    keep = values > values.max() * 1e-9
    return (basis[:, keep] / values[keep].sqrt()).T @ guard


def matched(anchor, direction, goal, tolerance):
    low, high = 0.0, 1.0
    best = None
    for _ in range(32):
        alpha = (low + high) / 2
        weights = (anchor + alpha * direction).bfloat16()
        dose = float((weights.float() - anchor).square().sum())
        if best is None or abs(dose - goal) < abs(best[1] - goal):
            best = weights, dose
        if dose < goal:
            low = alpha
            if alpha > high * .999:
                high *= 2
        else:
            high = alpha
    if abs(best[1] / goal - 1) > tolerance:
        raise ValueError("Control does not match the actual EOS-row BF16 square dose")
    return best


def shadow_metrics(name, updated, observed, eligible, guard, guard_marks, original):
    keys = list(observed)
    current_logits = torch.nn.functional.linear(
        torch.stack([observed[key]["hidden"] for key in keys]).to(updated.device), updated[None]
    )[:, 0].float().tolist()
    eligible_set = set(eligible)
    gains, prematurely, changes, fits = [], [], [], []
    for key, value in zip(keys, current_logits, strict=True):
        row = observed[key]
        alternative = max(row["second_eos_logit"], row["alternative_logit"])
        chosen = value > alternative if row["winner"] != trial.EOS else value >= alternative
        if key in eligible_set:
            gains.append(value - row["original_eos_logit"])
            if chosen:
                fits.append(list(key))
        if chosen != (row["winner"] == trial.EOS):
            changes.append(list(key))
        if not row["correct_boundary"] and row["winner"] not in (trial.EOS, 100265) and chosen:
            prematurely.append(list(key))
    old_max, old_ids = guard_marks
    code = torch.nn.functional.linear(guard.bfloat16(), updated[None])[:, 0].float()
    wrong = int(((code > old_max) & (old_ids != trial.EOS)).sum())
    code_changes = guard @ (updated.float() - original)
    return {"name": name, "eligible_states": len(gains), "eligible_mean_logit_change": float(np.mean(gains)),
            "flips": fits, "premature_flips": prematurely, "all_eos_choice_changes": changes,
            "code_premature_flips": wrong, "code_abs_delta_p95": float(torch.quantile(code_changes.abs(), .95))}


@torch.inference_mode()
def fit(device):
    p, rules = freeze()
    rules = rules["design"]
    out, exports = trial.REPORT / "shadow.json", trial.REPORT / "checkpoints.json"
    if out.exists():
        verify(trial.LOCK, read(out)["protocol_sha256"])
        return
    evidence = read(trial.REPORT / "donor_same_prefix.json")
    verify(PLAN, evidence["fit_protocol_sha256"])
    native_rows = {s: observations(p, s)[0] for s in CALIBRATION}
    for part, digest in evidence["anchor_feature_sha256"].items():
        verify(paths(part)[0], digest)
    chosen = {s: columns(native_rows[s], evidence["observations"][s], rules) for s in CALIBRATION}
    features = {s: sha(paths(s)[0]) for s in CALIBRATION}
    receipt = {"protocol_sha256": sha(trial.LOCK), "fit_protocol_sha256": sha(PLAN),
               "donor_sha256": sha(trial.REPORT / "donor_same_prefix.json"), "features_sha256": features,
               "eligible": {s: [list(k) for k in values] for s, values in chosen.items()}}
    if any(len({key for key, _ in chosen[s]}) < rules[f"minimum_{s}_questions"] for s in CALIBRATION):
        write_json(out, receipt | {"passed": False, "reason": "Too few usable positive teacher margins"})
        print("coverage stop", {s: len(chosen[s]) for s in CALIBRATION}, flush=True)
        return

    model, _, _ = trial.model_for(p, "fusion", "fit", device)
    guard, marks = code_guard(model)
    fit_states = native_rows["fit"]
    x = torch.stack([fit_states[k]["hidden"] for k in chosen["fit"]]).double().to(device)
    negatives = torch.stack([row["hidden"] for row in fit_states.values() if not row["correct_boundary"]]).double().to(device)
    frame = complement(torch.cat((guard["fit"].double(), negatives)))
    x_orth = x - (x @ frame.T) @ frame
    grams = x_orth @ x_orth.T
    grams.diagonal().add_(rules["penalty_ridge"] * grams.diagonal().mean())
    requested = torch.tensor([
        min(rules["maximum_requested_gain"], rules["desired_lead"] +
            fit_states[k]["alternative_logit"] - fit_states[k]["original_eos_logit"]) for k in chosen["fit"]
    ], dtype=torch.float64, device=device)
    shift = x_orth.T @ torch.linalg.solve(grams, requested)
    old = model.lm_head.weight[trial.EOS].float()
    proposed = (old.double() + shift).bfloat16()
    goal = float((proposed.float() - old).square().sum())
    if goal == 0:
        raise ValueError("The physical EOS row did not change")
    gen = torch.Generator().manual_seed(20261219)
    noise = torch.randn(old.shape, generator=gen).double().to(device)
    random = noise - (noise @ frame.T) @ frame
    mean = x_orth.mean(0)
    baseline, doses = {"boundary": proposed}, {"boundary": goal}
    for role, direction in (("control", random), ("uniform", mean)):
        direction = (direction * (shift.norm() / direction.norm())).float()
        baseline[role], doses[role] = matched(old, direction, goal, rules["maximum_control_dose_error"])
    shadow = {role: shadow_metrics(role, value, native_rows["shadow"], chosen["shadow"],
                                   guard["shadow"], marks["shadow"], old) for role, value in baseline.items()}
    treated = shadow["boundary"]
    passes = (len(treated["flips"]) >= rules["minimum_shadow_flips"]
              and len(treated["premature_flips"]) <= rules["maximum_premature_flips"]
              and treated["code_premature_flips"] == 0
              and len(treated["flips"]) > len(shadow["control"]["flips"])
              and len(treated["flips"]) > len(shadow["uniform"]["flips"]))
    proof = receipt | {"passed": passes, "native_shadow_head": shadow, "bf16_square_doses": doses,
                       "fit_guard_rank": frame.shape[0], "fit_contexts": len(fit_states),
                       "shadow_contexts": len(native_rows["shadow"])}
    if passes:
        anchor = Path(p["models"]["fusion"]["path"])
        with safe_open(anchor / "model.safetensors", framework="pt", device="cpu") as handle:
            full = {name: handle.get_tensor(name) for name in handle.keys()}
        head = full[HEAD].clone()
        if sum(weight.numel() for weight in full.values()) != trial.trial.PARAMETERS:
            raise ValueError("Same-size anchor weight count changed")
        builds = {}
        for role, value in baseline.items():
            head[trial.EOS].copy_(value.cpu())
            target = trial.WORK / role
            digest = write_student(full | {HEAD: head}, read(anchor / "config.json"), anchor, target)
            (target / "config.json").write_bytes((anchor / "config.json").read_bytes())
            with safe_open(target / "model.safetensors", framework="pt", device="cpu") as handle:
                if not torch.equal(head, handle.get_tensor(HEAD)) or any(
                    not torch.equal(value, handle.get_tensor(key)) for key, value in full.items() if key != HEAD
                ):
                    raise ValueError("Physical export changed unrelated weights")
            builds[role] = {"path": str(target), "shards": {"model.safetensors": digest},
                            "parameters": trial.trial.PARAMETERS}
        write_json(exports, {"models": builds, "modified_tensor": HEAD, "modified_row": trial.EOS,
                             "fit_protocol_sha256": sha(PLAN)})
        proof["checkpoints_sha256"] = sha(exports)
    write_json(out, proof)
    print("native shadow", passes, {r: len(x["flips"]) for r, x in shadow.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    capture = stages.add_parser("capture")
    capture.add_argument("split", choices=CALIBRATION)
    capture.add_argument("device")
    stages.add_parser("donor").add_argument("device")
    stages.add_parser("fit").add_argument("device")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "capture":
        capture_anchor(args.split, args.device)
    elif args.stage == "donor":
        capture_code(args.device)
    else:
        fit(args.device)
