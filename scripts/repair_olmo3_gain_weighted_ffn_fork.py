"""Materialize a verified old code AST decision in the last SwiGLU down weight."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from drydistill.olmo_rope import olmo_layer_rope
from scripts import repair_olmo3_gain_weighted_o as origin
from scripts.ifeval_run import sha, verify, write_json


panel, core = origin.panel, origin.core
REPORT = origin.SOURCE / "ffn31_suffix_decision"
WORK = origin.WORK.with_name(REPORT.name)
LOCK = REPORT / "protocol.json"
ROLE = origin.BASELINE
ROLES = ("baseline", "margin", "anti_margin")
GPU = 7
LAYER = 31
TENSOR = f"model.layers.{LAYER}.mlp.down_proj.weight"
FORK = "think-author-code-overlap_with_residue_bound"
CAP_RELATIVE_WEIGHT = .025
TARGET_LOGIT_MARGIN = .50
RIDGE_RATIO = .01
GUARD_ROWS = 12
SEED = 202612208261
DRAWS = 20_000


def freeze():
    if LOCK.exists():
        plan = panel.read(LOCK)
        for p, h in plan["pins"].items():
            verify(Path(p), h)
        return plan
    previous = origin.freeze()
    receipt = origin.REPORT / f"{ROLE}_scores.json"
    old = origin.WORK / f"{ROLE}_code.json"
    evidence = panel.read(receipt)
    verify(origin.LOCK, evidence["protocol_sha256"])
    verify(old, evidence["domains"]["code"]["sha256"])
    weights = previous["models"][ROLE]
    tok = Tokenizer.from_file(str(Path(weights["path"]) / "tokenizer.json"))
    example = next(q for q in previous["cases"]["code"] if q["id"] == FORK)
    out = next(q for q in panel.read(old)["rows"] if q["id"] == FORK)
    text = tok.decode(out["tokens"], skip_special_tokens=False)
    if out["strict"] or out["finish"] != "eos" or text.count("left[i]") != 1:
        raise ValueError("The only designated archived semantic fork is unavailable")
    char = text.index("left[i]") + len("left")
    prefix = text[:char]
    old_piece = "[i"
    new_piece = "[n - l + i"
    a = next((i for i in range(len(out["tokens"])) if tok.decode(out["tokens"][:i], skip_special_tokens=False) == prefix), None)
    b = next((i for i in range(a + 1, len(out["tokens"])) if tok.decode(out["tokens"][:i], skip_special_tokens=False) == prefix + old_piece), None)
    frag = tok.encode(new_piece, add_special_tokens=False).ids
    fixed = text.replace("left[i]", "left[n - l + i]", 1)
    if not panel.program_score(example, fixed)[0]:
        raise ValueError("The minimum semantic repair did not pass the actual original isolated assertions")
    if tok.decode(out["tokens"][:a] + frag + out["tokens"][b:], skip_special_tokens=False) != fixed:
        raise ValueError("The new minimal BPE span is not exactly surrounded by archived native IDs")
    if len(frag) > 6 or b - a != 1:
        raise ValueError("Only a bounded single-expression token fork is accepted")
    insert = tok.encode("-l", add_special_tokens=False).ids
    arithmetic_text = tok.decode(out["tokens"][:b] + insert + out["tokens"][b:], skip_special_tokens=False)
    if len(insert) != 1 or arithmetic_text != text.replace("left[i]", "left[i-l]", 1) or not panel.program_score(example, arithmetic_text)[0]:
        raise ValueError("The single-token arithmetic identity failed the original isolated tests")
    alternatives = {
        "single_insert": {"archived_common_tokens": out["tokens"][:b], "original_one_action": out["tokens"][b:b+1],
                          "verified_fragment_ids": insert, "new_piece": "-l"},
        "explicit_offset": {"archived_common_tokens":out["tokens"][:a], "original_one_action":out["tokens"][a:b],
                            "verified_fragment_ids":frag, "new_piece":new_piece},
    }
    guards = [q for q in previous["histories"] if (q["domain"], q["part"]) in {("math", "fit"), ("code", "check")}]
    math = {q["id"] for q in previous["histories"] if q["domain"] == "math" and q["part"] == "check"}
    cases = {"code": previous["cases"]["code"], "math": [q for q in previous["cases"]["math"] if q["id"] in math]}
    if len(cases["math"]) != 4 or FORK in {q["id"] for q in guards}:
        raise ValueError("The narrow math guard must be separate from the local protection states")
    sources = (Path(__file__), Path(origin.__file__), origin.LOCK, old, receipt, panel.LOCK, core.closed.LOCK,
               origin.SOURCE / f"{ROLE}.json", Path("src/drydistill/olmo_rope.py"),
               Path("src/drydistill/olmo_vocab_paired_parent.py"), Path("src/drydistill/code_test.py"),
               Path("src/drydistill/_isolated_python.py"))
    result = {
        "pins": {str(f): sha(f) for f in sources}, "models": {ROLE: weights},
        "cases": cases, "batch": previous["batch"], "stops": previous["stops"], "caps": previous["caps"],
        "old_witness_id": FORK, "source_raw_sha256": sha(old), "bare_prompt_hash": origin.order("prompt", str(example["input_ids"])).hex(),
        "prospective_semantic_actuators": alternatives,
        "math_code_guards": guards, "gpu_same_device": GPU,
        "architecture": "Final existing SwiGLU down projection only. Keep the existing LM head/readout, RMS gains, Q/K and FFN widths fixed.",
        "feasibility": "On the real native left-padded stock SDPA cache, the original controls must reach the exact archived common prefix "
                       "and naturally select the old action. First test the one-token negative-index insertion; also test the equivalent "
                       "prespecified five-token positive offset. Fit only the first causally successful actuator in this fixed length order. "
                       "Require strict execution and actual EOS in genuinely free remainder before writing any weight.",
        "fitting": "Use the native down input and actual positive versus strongest other token score at each verified forced-span stage. "
                   "Solve minimum local down-output change along the readout-margin gradient through the original two RMS modules. "
                   "Subtract a QR guard span of last-layer SwiGLU inputs on unrelated old code and math. Apply "
                   "fixed 0.01-relative dual ridge and a fixed 2.5%-of-weight Frobenius cap, no saturation study and no downstream score tuning. "
                   "Test the actual BF16 state on the verified forced path, then autonomous unmodified-prompt generation.",
        "anti_control": "Negative displacement with the same realized BF16 weight-squared dose, tolerance 0.5 percent. "
                        "Same physical layer, width and protected span.",
        "scope": "One known old exposed-failure mechanism, only source old 16 code and old math. "
                 "Full original old16 code and four other old math guard prompts on the same GPU and SDPA stock generation. "
                 "No independent latest 64/36 prompt, output or score in construction, verification or new evaluation.",
        "threshold": {"desired_local_logit_margin": TARGET_LOGIT_MARGIN, "relative_ridge": RIDGE_RATIO,
                      "max_weight_relative_delta": CAP_RELATIVE_WEIGHT, "guard_rows_per_case": GUARD_ROWS},
        "inference": {"paired_seed": SEED, "paired_resamples": DRAWS},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_json(LOCK, result)
    return result


def config(model, cap, stops):
    return GenerationConfig(max_new_tokens=cap, do_sample=False, pad_token_id=model.config.pad_token_id,
                            eos_token_id=stops, use_cache=True)


def padded(model, rows):
    width = max(len(row["input_ids"]) for row in rows)
    pad = model.config.pad_token_id
    ids = [[pad] * (width - len(q["input_ids"])) + q["input_ids"] for q in rows]
    masks = [[0] * (width - len(q["input_ids"])) + [1] * len(q["input_ids"]) for q in rows]
    return torch.tensor(ids, device=model.device), torch.tensor(masks, device=model.device)


def decode_rows(tok, rows, words, stops, domain):
    output = []
    for q, generated in zip(rows, words, strict=True):
        k = next((j for j, t in enumerate(generated) if t in stops), None)
        stop = None if k is None else generated[k]
        tokens = generated[:k]
        eos = k is not None
        correct, score = panel.score(domain, q, tok.decode(tokens, skip_special_tokens=False))
        output.append({"id": q["id"], "tokens": tokens, "finish": "eos" if eos else "length",
                       "stop_id": stop, "correct": correct, "score": score, "strict": correct and eos})
    return output


class Fragment(LogitsProcessor):
    def __init__(self, plan, slot, prompt_width, turns, cache):
        self.common = plan["archived_common_tokens"]
        self.next = plan["verified_fragment_ids"][:turns]
        self.slot, self.width, self.cache = slot, prompt_width, cache
        self.marks = []
        self.states = []

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.width - len(self.common)
        if step < 0 or step >= len(self.next):
            return scores
        if input_ids[self.slot, self.width:].tolist() != self.common + self.next[:step]:
            return scores
        scores_for_case = scores[self.slot]
        target = self.next[step]
        top = scores_for_case.topk(2).indices.tolist()
        blocker = top[1] if top[0] == target else top[0]
        self.marks.append({"step": step, "natural": top[0], "blocker": blocker, "target": target,
                           "target_logit": float(scores_for_case[target]), "other_logit": float(scores_for_case[blocker]),
                           "margin": float(scores_for_case[target] - scores_for_case[blocker])})
        if self.cache is not None:
            self.states.append(tuple(self.cache[k].detach().clone() for k in ("ffn_input", "down_output", "residual")))
        forced = scores.clone()
        forced[self.slot].fill_(float("-inf"))
        forced[self.slot, target] = scores_for_case[target]
        return forced


@torch.no_grad()
def scout(plan, model, tok, mode, collect=False):
    code = plan["cases"]["code"]
    pos = next(i for i, q in enumerate(code) if q["id"] == FORK)
    left = (pos // plan["batch"]) * plan["batch"]
    rows = code[left:left + plan["batch"]]
    slot = pos - left
    ids, masks = padded(model, rows)
    layer = model.model.layers[LAYER]
    cache = {} if collect else None
    hooks = []
    if collect:
        def cap_residual(_m, args):
            cache["residual"] = args[0][slot, -1]

        def cap_down(_m, args, out):
            cache["ffn_input"] = args[0][slot, -1]
            cache["down_output"] = out[slot, -1]

        hooks = [layer.mlp.register_forward_pre_hook(cap_residual), layer.mlp.down_proj.register_forward_hook(cap_down)]
    alters = Fragment(plan, slot, ids.shape[1], mode, cache)
    try:
        with olmo_layer_rope(model):
            words = model.generate(input_ids=ids, attention_mask=masks, generation_config=config(model, plan["caps"]["code"], plan["stops"]),
                                   logits_processor=LogitsProcessorList([alters]))
    finally:
        for h in hooks:
            h.remove()
    if not torch.equal(ids, words[:, :ids.shape[1]]):
        raise ValueError("Canonical replay altered the original padded prompt")
    out = decode_rows(tok, rows, words[:, ids.shape[1]:].tolist(), plan["stops"], "code")
    return out, alters.marks, alters.states


@torch.no_grad()
def guard_span(plan, model):
    down = model.model.layers[LAYER].mlp.down_proj
    states = []
    with olmo_layer_rope(model):
        for q in plan["math_code_guards"]:
            pos = torch.tensor(np.linspace(q["prompt_tokens"] - 1, len(q["input_ids"]) - 1, GUARD_ROWS, dtype=int),
                               dtype=torch.long, device=model.device)

            def capture(_m, args, _out):
                states.append(args[0][0, pos].float())

            h = down.register_forward_hook(capture)
            try:
                model.model(input_ids=torch.tensor(q["input_ids"], device=model.device)[None], use_cache=False)
            finally:
                h.remove()
    return torch.cat(states)


def gradient_direction(model, step, state):
    _, y0, residual = state
    y = y0.detach().float().requires_grad_()
    last = model.model.layers[LAYER]
    readout = model.lm_head.weight[step["target"]].float() - model.lm_head.weight[step["blocker"]].float()
    with torch.enable_grad():
        hidden = model.model.norm(residual + last.post_feedforward_layernorm(y.bfloat16()))
        (gradient,) = torch.autograd.grad(hidden.float().dot(readout.detach()), y)
    return gradient * (max(0., TARGET_LOGIT_MARGIN - step["margin"]) / float(gradient.square().sum().clamp_min(1e-10)))


def fitted(model, marks, states, guard):
    x = torch.stack([r[0] for r in states]).float()
    dy = torch.stack([gradient_direction(model, mark, state) for mark, state in zip(marks, states, strict=True)])
    basis = torch.linalg.qr(guard.T, mode="reduced").Q
    cut = x - (x @ basis) @ basis.T
    gram = cut @ cut.T
    regularization = float(gram.diag().mean()) * RIDGE_RATIO
    gram.diagonal().add_(regularization)
    direction = torch.linalg.solve(gram, dy).T @ cut
    w = model.model.layers[LAYER].mlp.down_proj.weight.detach().float()
    scale = min(1., CAP_RELATIVE_WEIGHT * float(w.norm()) / max(float(direction.norm()), 1e-15))
    delta = (direction * scale).contiguous()
    if not torch.isfinite(delta).all() or not float(delta.norm()) > 0:
        raise ValueError("The fixed action-margin solve had no finite response")
    candidate, controls = origin.shaped_weights(w, delta)
    trace = {"ideal_relative_frobenius": float(delta.norm() / w.norm()), "solved_scale": scale,
             "old_math_code_guard_rows": len(guard), "ridge": regularization, "rank_upper_bound": len(states),
             "ideal_max_guard_pre_rms_output": float((guard @ delta.T).abs().max()), "dose": controls,
             "bf16_guard_mean_square_fraction": {
                 ("margin" if key == "repair" else "anti_margin"):
                     float(((guard @ (v.float() - w).T).square().sum() / (guard @ w.T).square().sum()).item())
                 for key, v in candidate.items()}}
    return {"margin": candidate["repair"], "anti_margin": candidate["anti_dose"]}, trace


def down_slices(path):
    with path.open("rb") as src:
        size, = struct.unpack("<Q", src.read(8))
        header = json.loads(src.read(size))
    w = header[TENSOR]
    if w["dtype"] != "BF16" or len(w["shape"]) != 2 or w["shape"][0] != 4096:
        raise ValueError("Cannot replace the exact physical FFN down matrix")
    return tuple(8 + size + i for i in w["data_offsets"])


def open_model(spec, device):
    folder = origin.verify_model(spec)
    model = core.load_paired_parent_vocab(folder, device)
    if model.dtype != torch.bfloat16 or sum(p.numel() for p in model.parameters()) != spec["parameters"]:
        raise ValueError("The old physical shape and BF16 count must be fixed")
    return model, Tokenizer.from_file(str(folder / "tokenizer.json"))


def build(plan, device):
    model, tok = open_model(plan["models"][ROLE], device)
    def target(rows):
        return next(r for r in rows if r["id"] == FORK)
    choices = plan["prospective_semantic_actuators"]
    plain, _, _ = scout(plan | choices["single_insert"], model, tok, 0)
    a = target(plain)
    tested, admitted, chosen_fit = {}, None, None
    for name, actuator in choices.items():
        n = len(actuator["archived_common_tokens"])
        forced, marks, states = scout(plan | actuator, model, tok, len(actuator["verified_fragment_ids"]), True)
        c = target(forced)
        natural_expected = a["tokens"][:n] == actuator["archived_common_tokens"] and a["tokens"][n:n+1] == actuator["original_one_action"]
        valid = (natural_expected and not a["strict"] and c["strict"] and len(marks) == len(actuator["verified_fragment_ids"])
                 and marks[0]["natural"] == actuator["original_one_action"][0])
        tested[name] = {"natural_expected_fork": natural_expected, "actual_forced_suffix": c, "forced_marks": marks, "viable": valid}
        if valid and admitted is None:
            admitted, chosen_fit = name, (marks, states)
        print("native scout", name, (c["strict"], c["finish"],len(c["tokens"])), "valid", valid, "actual_forks",marks,flush=True)
    proof = {"protocol_sha256": sha(LOCK), "natural": a, "tested": tested, "admitted_actuator": admitted}
    write_json(REPORT / "scout.json", proof)
    if admitted is None:
        return
    span_marks, states = chosen_fit
    weights, info = fitted(model, span_marks, states, guard_span(plan, model))
    write_json(REPORT / "fit.json", {"protocol_sha256": sha(LOCK), "source": sha(REPORT / "scout.json"), "fit": info,
                                     "admitted_actuator": admitted})
    print("fit", info, flush=True)
    parent = Path(plan["models"][ROLE]["path"]) / "model.safetensors"
    start, end = down_slices(parent)
    untouched = (origin.range_hash(parent, 0, start), origin.range_hash(parent, end, parent.stat().st_size))
    for name, weight in weights.items():
        with patch.multiple(origin, TENSOR=TENSOR, WORK=WORK, REPORT=REPORT, LOCK=LOCK, slices=down_slices):
            origin.export(plan, name, weight, untouched)


@torch.inference_mode()
def evaluate(plan, role, device):
    spec = plan["models"][ROLE] if role == "baseline" else panel.read(REPORT / f"{role}.json")
    if role != "baseline":
        verify(LOCK, spec["protocol_sha256"])
    model, tok = open_model(spec, device)
    if role != "baseline":
        fit = panel.read(REPORT / "fit.json")
        verify(LOCK, fit["protocol_sha256"])
        actuator = plan["prospective_semantic_actuators"][fit["admitted_actuator"]]
        forced, marks, _ = scout(plan | actuator, model, tok, len(actuator["verified_fragment_ids"]))
        write_json(REPORT / f"{role}_exact_fit_margins.json", {"protocol_sha256": sha(LOCK), "marks": marks,
            "forced_target": next(r for r in forced if r["id"] == FORK)})
    all_rows, receipts = {}, {}
    with olmo_layer_rope(model):
        for domain in ("code", "math"):
            cohort = plan["cases"][domain]
            result = []
            for start in range(0, len(cohort), plan["batch"]):
                part = cohort[start:start + plan["batch"]]
                ids, valid = padded(model, part)
                words = model.generate(input_ids=ids, attention_mask=valid, generation_config=config(model, plan["caps"][domain], plan["stops"]))
                if not torch.equal(ids, words[:, :ids.shape[1]]):
                    raise ValueError("Canonical free generation altered padded inputs")
                result.extend(decode_rows(tok, part, words[:, ids.shape[1]:].tolist(), plan["stops"], domain))
                print(role, domain, "completed", len(result), flush=True)
            all_rows[domain] = result
            path = WORK / f"{role}_{domain}.json"
            write_json(path, {"protocol_sha256": sha(LOCK), "rows": result})
            receipts[domain] = {"raw_path": str(path), "sha256": sha(path), "n": len(result),
                                "strict": sum(q["strict"] for q in result), "eos": sum(q["finish"] == "eos" for q in result),
                                "correct": sum(q["correct"] for q in result)}
    write_json(REPORT / f"{role}_scores.json", {"protocol_sha256": sha(LOCK), "domain": receipts})
    print(role, receipts, flush=True)


def summarize(plan):
    receipts, answers = {}, {}
    for role in ROLES:
        receipts[role] = panel.read(REPORT / f"{role}_scores.json")
        verify(LOCK, receipts[role]["protocol_sha256"])
        answers[role] = {}
        for d, item in receipts[role]["domain"].items():
            verify(Path(item["raw_path"]), item["sha256"])
            data = panel.read(Path(item["raw_path"]))
            verify(LOCK, data["protocol_sha256"])
            answers[role][d] = {q["id"]: q for q in data["rows"]}
            if set(answers[role][d]) != {q["id"] for q in plan["cases"][d]}:
                raise ValueError("Same-device generated rows differ from the frozen inputs")
    rng = np.random.default_rng(SEED)
    pairs = {}
    for domain in plan["cases"]:
        ids = [q["id"] for q in plan["cases"][domain]]
        bootstrap = rng.integers(0, len(ids), size=(DRAWS,len(ids)))
        pairs[domain] = {}
        for r, other in (("margin","baseline"),("anti_margin","baseline"),("margin","anti_margin")):
            a,b = [[answers[key][domain][i] for i in ids] for key in (r, other)]
            diff = np.array([int(x["strict"])-int(y["strict"]) for x,y in zip(a,b,strict=True)])
            pairs[domain][f"{r}_minus_{other}"] = origin.loaders.interval(diff, bootstrap) | {
                "wins":[i for i,d in zip(ids,diff) if d==1], "losses":[i for i,d in zip(ids,diff) if d==-1],
                "same_output_and_stop": sum((x["tokens"],x["finish"])==(y["tokens"],y["finish"]) for x,y in zip(a,b,strict=True))}
    output = REPORT / "paired.json"
    write_json(output, {"protocol_sha256":sha(LOCK), "receipts":receipts, "paired_strict":pairs,
                        "known_execution_target": {r: answers[r]["code"][FORK] for r in ROLES}})
    print(output, sha(output), pairs, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("freeze","build",*ROLES,"summarize"))
    args=cli.parse_args()
    plan=freeze()
    print("frozen", sha(LOCK), "actions", [(k, len(r["archived_common_tokens"]), r["verified_fragment_ids"])
                                          for k, r in plan["prospective_semantic_actuators"].items()], flush=True)
    if args.operation=="summarize":
        summarize(plan)
    elif args.operation!="freeze":
        with (panel.WORK.parent/f"cuda{GPU}.lease").open("r+") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            device=torch.device(f"cuda:{GPU}")
            torch.cuda.set_device(device)
            torch.set_float32_matmul_precision("highest")
            if args.operation=="build":
                build(plan,device)
            else:
                evaluate(plan,args.operation,device)
