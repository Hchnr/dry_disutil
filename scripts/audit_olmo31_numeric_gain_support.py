"""Diagnose a frozen numeric-gain screen and check naturally wrong Code equations."""

import ast
import operator
import re
from fractions import Fraction
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.fusion_export import Weights
from scripts import olmo31_numeric_gain_transfer as frozen
from scripts.ifeval_run import sha, write_json


OUTPUT = frozen.REPORT / "support_audit.json"
LHS = re.compile(r"(?:^|[\n$\[{:]|\\\()\s*(?P<expr>[0-9(.][0-9,.()+\-−*×/÷ \t]{2,64})=\s*$")
RHS_END = re.compile(r"^\s*(?:\.(?!\d)|\n|[$;]|\\(?:\)|\]|\\))")
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def value(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) < 1e8:
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
        return value(node.operand) * (1 if isinstance(node.op, ast.UAdd) else -1)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](value(node.left), value(node.right))
    raise ValueError("Unsupported arithmetic expression")


def natural_errors(tokenizer):
    history, inputs, _ = frozen.archives.sources()
    numeric = {i: tokenizer.decode([i], skip_special_tokens=False) for i in range(tokenizer.get_vocab_size())}
    numeric = {k: v for k, v in numeric.items() if re.fullmatch(r"\s*\d{1,3}", v)}
    events = {}
    for origin, case, code, math in history:
        row, generated = case["row"], code["generated"]
        if row["task"] != "gsm_diag" or code["raw_correct"]:
            continue
        for i, token in enumerate(generated):
            shown = numeric.get(token)
            if shown is None or not RHS_END.match(tokenizer.decode(generated[i + 1:i + 13], skip_special_tokens=False)):
                continue
            prefix = tokenizer.decode(generated[max(0, i - 60):i], skip_special_tokens=False)
            eq = LHS.search(prefix)
            if eq is None:
                continue
            expr = eq["expr"].strip().replace(",", "").replace("×", "*").replace("÷", "/").replace("−", "-")
            try:
                tree = ast.parse(expr, mode="eval").body
                if not isinstance(tree, ast.BinOp):
                    continue
                real = value(tree)
            except (SyntaxError, ValueError, ZeroDivisionError):
                continue
            if real.denominator != 1 or not (0 <= real <= 999) or int(shown) == real:
                continue
            correct = tokenizer.encode(shown[:len(shown)-len(shown.lstrip())] + str(real), add_special_tokens=False).ids
            if len(correct) == 1:
                key = (row["id"], expr, int(shown), int(real))
                events.setdefault(key, {"id": row["id"], "origin": origin, "expression": expr, "model_rhs": int(shown),
                    "verified_rhs": int(real), "math_teacher_final_correct": bool(math["correct"]), "observed_wrong_id": token,
                    "gold": correct, "ids": case["input"] + generated[:i], "positions": [len(case["input"]) + i - 1]})
    return list(events.values()), {str(p): sha(p) for p in inputs}, sum(case["row"]["task"] == "gsm_diag" for _, case, _, _ in history)


@torch.inference_mode()
def audit():
    plan = frozen.checked()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    tokenizer = Tokenizer.from_file(plan["settings"]["tokenizer"])
    events, sources, trajectories = natural_errors(tokenizer)
    entries = [r for phase in ("fit", "probe") for r in plan[phase]["math"]]
    captured = {}
    for role in ("code31", "math31"):
        model = frozen.load(role)
        captured[role] = [y.cpu() for _, _, y in frozen.capture(model, entries + events)]
        del model
        torch.cuda.empty_cache()
    result = {"original_plan_sha256": sha(frozen.PLAN), "original_screen_receipt_sha256": sha(frozen.REPORT / "fit.json"),
              "source_sha256": sources, "diagnostic_script_sha256": sha(Path(__file__)), "archived_math_pairs": trajectories,
              "body_agreement": [], "verified_code_errors": [], "new_teacher_generation": 0, "backward": 0,
              "actual_replay_input_tokens": 2 * sum(len(x["ids"]) for x in entries + events)}
    numeric = torch.tensor(plan["digits"])
    for case, code, math in zip(entries + events, captured["code31"], captured["math31"], strict=True):
        rows, gold = torch.arange(len(code)), torch.tensor(case["gold"])
        top = numeric[code.index_select(1, numeric).topk(2, dim=-1).indices]
        alt = torch.where(top[:, 0] == gold, top[:, 1], top[:, 0])
        if "observed_wrong_id" in case:
            alt = torch.full_like(gold, case["observed_wrong_id"])
            result["verified_code_errors"].append({key: value for key,value in case.items() if key != "ids"} | {
                "actual_prefix_tokens": len(case["ids"]), "code_native_gold_minus_observed_error": float((code[rows, gold] - code[rows, alt]).item()),
                "math_native_gold_minus_observed_error": float((math[rows, gold] - math[rows, alt]).item())})
            continue
        weak, strong = code[rows,gold] - code[rows,alt], math[rows,gold] - math[rows,alt]
        result["body_agreement"].append({"id": case["id"], "positions": len(rows),
            "code_negative": int((weak < 0).sum()), "code_numeric_top_is_gold": int((top[:,0] == gold).sum()),
            "math_positive_over_point05": int((strong > .05).sum()), "math_whole_vocab_top_is_gold": int((math.argmax(-1) == gold).sum()),
            "intersection": int(((weak < 0) & (strong > .05)).sum())})
    roles = ("olmo-code31", "olmo-math31", "olmo-code", "olmo-base")
    gain = [Weights(Path("data/models") / r).tensor(frozen.KEY, "cpu") for r in roles]
    result["raw_source_gain_identical_to_code31"] = {role:torch.equal(w.view(torch.int16), gain[0].view(torch.int16)) for role,w in zip(roles,gain,strict=True)}
    write_json(OUTPUT, result)
    print(sha(OUTPUT), {k:sum(x[k] for x in result["body_agreement"]) for k in result["body_agreement"][0] if k != "id"},
          result["verified_code_errors"], flush=True)


if __name__ == "__main__":
    audit()
