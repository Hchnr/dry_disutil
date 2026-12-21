"""Fit the frozen middle-of-reasoning Code3.1 readout and its mirror."""
import argparse
import gc
import math
import re
import shutil
from collections import Counter
from fractions import Fraction
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights, _serialize, finalize
from drydistill.olmo_rope import olmo_layer_rope
from scripts import code31_intermediate_repair as protocol
from scripts.ifeval_rollout_margin import load_model
from scripts.ifeval_run import REPORTS, sha, verify, write_json
from scripts.math_anchored_residual_map import apply_energy
from scripts.math_code_readiness import read_json
from scripts.math_natural_finalization import CALC, arithmetic

PLAN = REPORTS / "code31_intermediate_repair_fit_lock.json"
RESULT = REPORTS / "code31_intermediate_repair_fit.json"
KEY = "lm_head.weight"
MAX_FIT_CONTEXT = 2048
DIGIT = re.compile(r"-?\d+")


def fit_lock():
    protocol.freeze()
    plan = {
        "discovery_lock_sha256": sha(protocol.LOCK), "fit_script_sha256": sha(__file__),
        "maximum_calibration_context_tokens": MAX_FIT_CONTEXT,
        "feasibility_minimum_points": "Three independent problem IDs supported from exact prefixes before global fit.",
        "writeback": "Existing LM head rows only. Signed min-norm ridge in orthogonal anchor guard complement, match mirror BF16 squared displacement within 1%.",
        "prescreen": "Require true and wrong integers each fit one lexical token; cap exact common-prefix probes at 40. Require baseline wrong token top-1, Math true token top-1, both opposing margins exceed fixed threshold.",
        "guard_admission": "At least two independently executed programs and two strict completed math paths. After writeback every unmodified naturally emitted guard token remains exact BF16 head top-1 wherever the old head reproduces it.",
        "repair_admission": "At least two verified entries must change top-1 to the exact locally correct lexical token after BF16 writeback. Target row change norm at most 0.55.",
        "selection": "Use up to six independent eligible IDs in fixed pool order, all on-policy first. Fall back to donor-prefix only when fewer than three on-policy qualify. With one per ID, stop for fewer than three.",
        "assessment": "Raw numeric, nontruncated numeric, strict explicit final correct, and executable code, paired by ID. No changes after observing development or independent.",
    }
    if PLAN.exists():
        if read_json(PLAN) != plan:
            raise ValueError("The fit changed after lock")
    else:
        write_json(PLAN, plan)
    return plan


def lexeme(tok, token):
    piece = tok.decode([token], skip_special_tokens=False)
    return int(piece) if DIGIT.fullmatch(piece) else None


def fingerprint(tok, text, ids, match, true_value):
    n = match.start("value")
    explicit = text[:n]
    correct = tok.encode(explicit + str(true_value), add_special_tokens=False).ids
    original = tok.encode(explicit + match.group("value"), add_special_tokens=False).ids
    if not correct or not original or correct[:-1] != original[:-1]:
        return None
    at = len(original) - 1
    if ids[:len(original)] != original or len(ids) - at < 16:
        return None
    if lexeme(tok, correct[-1]) != true_value:
        return None
    return at, correct[-1], original[-1]


def witnesses(locked, code, math_rows, tok, cfg):
    witnesses = {"code_wrong_equation": [], "math_correct_equation": []}
    eligible = []
    stats = Counter()
    for case in locked["cohort"]["pool"]:
        row = case["row"]
        c = code[row["id"]]
        m = math_rows.get(row["id"])
        if m is None or not protocol.strict(m, row["answer"]):
            continue
        eligible.append(row["id"])
        answer = Fraction(row["answer"].replace(",", ""))
        for ty, trace in zip(witnesses, (c, m)):
            for eq in CALC.finditer(trace["text"]):
                true_value = arithmetic(eq.group("expr"))
                stated = arithmetic(eq.group("value"))
                if true_value is None or stated is None or true_value == answer or stated == answer:
                    continue
                if (true_value == stated) != (ty == "math_correct_equation"):
                    continue
                if true_value.denominator != 1 or stated.denominator != 1:
                    continue
                stats[f"{ty}_integer_before_token_filter"] += 1
                numeric = fingerprint(tok, trace["text"], trace["generated"], eq, int(true_value))
                if numeric is None or lexeme(tok, numeric[2]) != int(stated):
                    continue
                at, good, bad = numeric
                witnesses[ty].append({
                    "id": row["id"], "type": ty, "scope": eq.group(), "answer": str(answer),
                    "token_prefix": case["input"] + trace["generated"][:at],
                    "good": good, "bad": bad if ty == "code_wrong_equation" else None,
                    "good_value": int(true_value), "natural_value": int(stated),
                })
                break
    probes = []
    for typ, seq in witnesses.items():
        stats[f"{typ}_tokenized_eligible_ids"] = len(seq)
        probes.extend(seq)
    return probes[:cfg["candidate_probe_cap"]], eligible, dict(stats)


def teacher_source(role, device):
    path = protocol.receipt(role).parent
    model = load_model(path, device)
    if model.config.tie_word_embeddings:
        raise ValueError("The readout must be untied")
    return model


def last(model, seq):
    inp = torch.tensor([seq], dtype=torch.long, device=model.device)
    return model.model(inp, use_cache=False).last_hidden_state[0]


def choose_guards(locked, code):
    programs = sorted((c for c in locked["cohort"]["guard"] if code[c["row"]["id"]]["correct"]),
                      key=lambda c: (code[c["row"]["id"]]["total_new"], c["row"]["id"]))[:4]
    math_cases = sorted(
        (c for c in locked["cohort"]["pool"]
         if protocol.strict(code[c["row"]["id"]], c["row"]["answer"])),
        key=lambda c: (code[c["row"]["id"]]["total_new"], c["row"]["id"]),
    )[:3]
    return programs + math_cases


def readout(model, state):
    return model.lm_head(state).float()


def branch(model, item):
    state = last(model, item["token_prefix"])[-1]
    logits = readout(model, state)
    best = int(logits.argmax())
    return state, logits, best


def probe(locked, cfg, device, tok, code, donor):
    proposals, eligible, stats = witnesses(locked, code, donor, tok, cfg)
    guards = choose_guards(locked, code)
    guards = [
        {"id": c["row"]["id"], "task": c["row"]["task"],
         "full": c["input"] + code[c["row"]["id"]]["generated"],
         "prompt_tokens": len(c["input"]), "natural_ids": code[c["row"]["id"]]["generated"]}
        for c in guards
    ]
    threshold = cfg["per_label_margin"]
    observed, guard_states, replay = [], [], []
    code_model = teacher_source(protocol.CODE, device)
    with olmo_layer_rope(code_model):
        for item in proposals:
            state, logit, top = branch(code_model, item)
            bad = item["bad"] if item["bad"] is not None else top
            wrong = lexeme(tok, bad)
            if wrong is None or wrong == item["good_value"] or Fraction(wrong) == Fraction(item["answer"]):
                continue
            margin = float(logit[item["good"]] - logit[bad])
            observed.append(item | {
                "bad": bad, "bad_value": wrong, "anchor_top1": top, "anchor_margin": margin,
                "anchor_target_vs_top": float(logit[item["good"]] - logit.max()),
                "anchor_supported": top == bad and margin < -threshold,
                "h": state.cpu(),
            })
        for g in guards:
            hid = last(code_model, g["full"])
            logits = readout(code_model, hid[g["prompt_tokens"] - 1:-1])
            guess = logits.argmax(-1)
            tgt = torch.tensor(g["natural_ids"], device=guess.device)
            guard_states.append(hid.cpu())
            replay.append(g | {"matching_natural": int((guess == tgt).sum()), "total_natural": len(guess)})
    source = code_model.lm_head.weight.detach().cpu()
    del code_model
    gc.collect()
    torch.cuda.empty_cache()
    supported = [a for a in observed if a["anchor_supported"]]
    if supported:
        math_model = teacher_source(protocol.MATH, device)
        with olmo_layer_rope(math_model):
            for item in supported:
                _, logits, top = branch(math_model, item)
                margin = float(logits[item["good"]] - logits[item["bad"]])
                item.update(math_top1=top, math_margin=margin,
                            math_supported=(top == item["good"] and margin > threshold))
        del math_model
        gc.collect()
        torch.cuda.empty_cache()
    ledger = [a for a in supported if a["math_supported"]]
    on_policy = [a for a in ledger if a["type"] == "code_wrong_equation"]
    allowed = on_policy if len(on_policy) >= cfg["minimum_points"] else ledger
    seen, fitted = set(), []
    guard_budget = sum(len(g["full"]) for g in guards)
    spent = guard_budget
    for item in allowed:
        if item["id"] in seen or spent + len(item["token_prefix"]) > MAX_FIT_CONTEXT:
            continue
        seen.add(item["id"])
        fitted.append(item)
        spent += len(item["token_prefix"])
        if len(fitted) == cfg["maximum_points"]:
            break
    notes = {
        "eligible_donor_strict_anchor_failed_ids": eligible, "candidate_counts": stats,
        "raw_proposed_prefixes": len(proposals), "code_supported": len(supported),
        "teacher_opposed": len(ledger), "teacher_opposed_on_policy": len(on_policy),
        "exploratory_unique_prefix_context_tokens": sum(len(a["token_prefix"]) for a in proposals),
        "retained_fit_context_tokens": spent, "retained_guards_context_tokens": guard_budget,
        "guard_natural_replay": [{"id": g["id"], "task": g["task"], "length": len(g["full"]),
                                  "matching_natural": g["matching_natural"], "total_natural": g["total_natural"]}
                                 for g in replay],
        "screening": [{k: v for k, v in a.items() if k != "h"} for a in observed],
        "selected_ids": [a["id"] for a in fitted],
    }
    return fitted, guard_states, guards, source, notes


def energy(a, b):
    return float((a.float() - b.float()).square().sum())


def solve(fitted, features, source, cfg, device):
    guards = torch.cat(features).float().to(device)
    h = torch.stack([i["h"] for i in fitted]).float().to(device)
    _, sig, basis = torch.linalg.svd(torch.nn.functional.normalize(guards, dim=-1), full_matrices=False)
    basis = basis[sig > 1e-4 * sig.max()]
    projected = h - (h @ basis.T) @ basis
    rows = sorted({i[field] for i in fitted for field in ("good", "bad")})
    column = {r: j for j, r in enumerate(rows)}
    signs = torch.zeros(len(h), len(rows), device=device)
    for i, item in enumerate(fitted):
        signs[i, column[item["good"]]] = 1
        signs[i, column[item["bad"]]] = -1
    gram = (projected @ projected.T) * (signs @ signs.T)
    ridge = cfg["ridge"] * gram.diag().mean()
    desired = torch.tensor([cfg["target_margin"] - i["anchor_margin"] for i in fitted], device=device)
    offset = (signs.T * torch.linalg.solve(gram + ridge * torch.eye(len(h), device=device), desired)) @ projected
    alpha = min(1.0, cfg["per_row_delta_cap"] / float(offset.norm(dim=-1).max()))
    offset *= alpha
    before = source[rows].to(device)
    after = (before.float() + offset).to(before.dtype)
    dose = energy(after, before)
    mirror, mirror_scale = apply_energy(before, -offset, dose, 25)
    mirror_dose = energy(mirror, before)
    leakage = guards @ (after.float() - before.float()).T
    note = {
        "target_token_rows": rows, "guard_rank": len(basis),
        "retained_orthogonal_feature_norm_ratio": (projected.norm(dim=-1) / h.norm(dim=-1)).tolist(),
        "guard_fp32_max_drift": float((guards @ offset.T).abs().max()),
        "guard_actual_bf16_max_linear_drift": float(leakage.abs().max()),
        "guard_actual_bf16_rms_linear_drift": float(leakage.square().mean().sqrt()),
        "dose": dose, "mirror_dose": mirror_dose, "scale": alpha, "mirror_scale": mirror_scale,
        "mirror_dose_relative_error": abs(mirror_dose / dose - 1) if dose else 1,
    }
    return h, rows, after, mirror, note


def exact_audit(fitted, h, rows, after, source, guard_states, metadata, device):
    source = source.to(device)
    logits = (h.bfloat16() @ source.T).float()
    before = logits.argmax(-1)
    logs = []
    edits = []
    for values in after:
        actual = logits.clone()
        actual[:, rows] = (h.bfloat16() @ values.T).float()
        edits.append(actual)
    for i, item in enumerate(fitted):
        token = item["good"]
        vals = []
        for view in (logits, *edits):
            margin = float(view[i, token] - view[i, item["bad"]])
            vals.append({"top1": int(view[i].argmax()), "correct": int(view[i].argmax()) == token, "margin": margin})
        logs.append({"id": item["id"], "type": item["type"], "bf16": vals, "good": token, "bad": item["bad"]})
    guards = []
    for feats, data in zip(guard_states, metadata):
        states = feats[data["prompt_tokens"] - 1:-1].to(device)
        logits = states @ source.T
        current = logits.argmax(-1)
        natural = torch.tensor(data["natural_ids"], device=device)
        baseline_match = current == natural
        flips = []
        for values in after:
            alt = logits.clone()
            alt[:, rows] = states @ values.T
            other = alt.argmax(-1)
            flips.append({"all_top1_flips": int((other != current).sum()),
                          "natural_replay_regressions": int(((other != natural) & baseline_match).sum())})
        guards.append({"id": data["id"], "replayed": int(baseline_match.sum()), "emitted": len(natural), "edits": flips})
    return logs, guards


def materialize(role, rows, values, notes, shared):
    anchor = Weights(protocol.receipt(protocol.CODE).parent)
    if anchor.cfg["tie_word_embeddings"]:
        raise ValueError("The original embedding and readout must be distinct")
    out = protocol.receipt(role).parent
    out.mkdir(parents=True, exist_ok=False)
    root = protocol.WORK
    root.mkdir(parents=True, exist_ok=True)
    receipt = {
        "lock_sha256": sha(protocol.LOCK), "fit_lock_sha256": sha(PLAN),
        "anchor_source_sha256": sha(protocol.receipt(protocol.CODE)), "edited_tensor": KEY,
        "notes": notes, "shards": {},
        "index": {"weight_map": {}, "metadata": {"total_size": 0, "total_parameters": 0}},
    }
    input_receipt = read_json(protocol.receipt(protocol.CODE))
    source_digests = {e["path"]: e["lfs"]["oid"] for e in input_receipt["entries"] if e.get("lfs")}
    changed_name = anchor.mapping[KEY]
    for filename in sorted(set(anchor.mapping.values())):
        src = anchor.path / filename
        if filename == changed_name:
            body_name = "model-readout-shard-body.safetensors"
            head_name = "model-edited-readout.safetensors"
            with safe_open(src, framework="pt", device="cpu") as handle:
                body = {k: handle.get_tensor(k) for k in handle.keys() if k != KEY}
                shared_body = _serialize(out, body_name, body, receipt, shared)
                head = handle.get_tensor(KEY).clone()
            head[rows] = values.cpu()
            _serialize(out, head_name, {KEY: head}, receipt)
        else:
            dst = out / filename
            shutil.copyfile(src, dst)
            verify(dst, source_digests[filename])
            receipt["shards"][filename] = source_digests[filename]
            with safe_open(src, framework="pt", device="cpu") as handle:
                for name in handle.keys():
                    value = handle.get_tensor(name)
                    receipt["index"]["weight_map"][name] = filename
                    receipt["index"]["metadata"]["total_size"] += value.numel() * value.element_size()
                    receipt["index"]["metadata"]["total_parameters"] += value.numel()
    if receipt["index"]["metadata"]["total_parameters"] != 7_298_011_136:
        raise ValueError("Unexpected physical model size")
    finalize(role, anchor, out, {"results": str(root)}, receipt)
    return shared_body


@torch.inference_mode()
def fit(device):
    fit_lock()
    cfg = read_json(protocol.PLAN)
    locked = protocol.freeze()
    tok = Tokenizer.from_file(locked["settings"]["tokenizer"])
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(device)
    code_data = protocol.read_run("discovery", protocol.CODE)
    math_data = protocol.read_run("discovery", protocol.MATH)
    code, donor = ({r["id"]: r for r in data["rows"]} for data in (code_data, math_data))
    fitted, features, meta, source, notes = probe(locked, cfg, device, tok, code, donor)
    notes.update(fit_lock_sha256=sha(PLAN), code_discovery_correct=sum(r["correct"] for r in code_data["rows"] if r["task"] == "gsm_diag"),
                 code_discovery_complete=sum(protocol.whole(r) for r in code_data["rows"] if r["task"] == "gsm_diag"),
                 math_discovery_items=len(donor), math_discovery_correct=sum(r["correct"] for r in donor.values()),
                 math_discovery_complete=sum(protocol.whole(r) for r in donor.values()))
    blocked = []
    if len(fitted) < cfg["minimum_points"]:
        blocked.append("too_few_independent_opposing_numeric_branches")
    if any(sum(g["task"] == task for g in meta) < 2 for task in ("gsm_diag", "humaneval")):
        blocked.append("too_few_verified_natural_guard_paths")
    if blocked:
        write_json(RESULT, notes | {"feasible": False, "blocking_conditions": blocked})
        print("infeasible", blocked, notes["candidate_counts"], notes["selected_ids"], flush=True)
        return
    h, rows, after, mirror, effect = solve(fitted, features, source, cfg, device)
    margins, guards = exact_audit(fitted, h, rows, (after, mirror), source, features, meta, device)
    notes.update(geometry=effect, margins=margins, exact_guard=guards)
    if sum(r["bf16"][1]["correct"] and not r["bf16"][0]["correct"] for r in margins) < 2:
        blocked.append("fewer_than_two_exact_bf16_top1_numeric_repairs")
    if any(g["edits"][0]["natural_replay_regressions"] for g in guards):
        blocked.append("lost_natural_anchor_guard_states")
    if effect["mirror_dose_relative_error"] > 0.01:
        blocked.append("mirror_bf16_perturbation_outside_1_percent")
    write_json(RESULT, notes | {"feasible": not blocked, "blocking_conditions": blocked})
    if blocked:
        print("infeasible", blocked, flush=True)
        return
    print("exporting", effect, flush=True)
    shared = materialize(cfg["candidate"], rows, after, effect, None)
    materialize(cfg["control"], rows, mirror, effect, shared)
    print("entities", *[sha(protocol.receipt(cfg[k])) for k in ("candidate", "control")], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "fit"))
    cli.add_argument("--device", default="cuda:4")
    args = cli.parse_args()
    if args.stage == "fit":
        fit(args.device)
    else:
        fit_lock()
        print(sha(PLAN))
