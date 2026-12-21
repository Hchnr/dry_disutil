"""Measure whether learned native code decisions reach a prospective cohort."""

import argparse
import ast
import re
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn.functional import linear

from scripts import audit_olmo3_fallback_late_teacher as late
from scripts import audit_olmo3_fallback_memory_forks as forks
from scripts import eval_olmo3_fallback_memory_physical as physical
from scripts import retry_olmo3_fallback_native_fit as retry
from scripts.ifeval_run import sha, verify, write_json

study, prior = physical.study, physical.prior
AUTHOR = Path(__file__).with_name("olmo3_fallback_coverage_author.py")
LOCK, OUT = study.receipt("coverage_protocol"), study.receipt("coverage_paired")
ROSTER = study.WORK / "coverage_author.json"
FENCE = re.compile(r"(?ms)^```(?:python|py)?[ \t]*\n(.*?)^```")
MAX_RANK, MAX_GAP = 8, 4.


def positions(text, name):
    """Registered syntax is separate from whether the resulting program is correct."""
    match = FENCE.search(text)
    if not match:
        return []
    source = match[1]
    try:
        module = ast.parse(source)
    except SyntaxError:
        return []
    fn = next((n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if fn is None:
        return []
    lines = source.splitlines(keepends=True)
    starts = [match.start(1)]
    for line in lines:
        starts.append(starts[-1] + len(line))

    def coord(line, byte_column):
        return starts[line-1] + len(lines[line-1].encode()[:byte_column].decode(errors="ignore"))

    def bounds(node):
        return (coord(node.lineno, node.col_offset), coord(node.end_lineno, node.end_col_offset))

    spans = [("signature", bounds(fn)[0], bounds(fn.body[0])[0])]
    for node in ast.walk(fn):
        category = None
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            category, node = "condition", node.test
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr)):
            category = "state_write"
        elif isinstance(node, (ast.Return, ast.Break, ast.Continue)):
            category = "exit"
        elif isinstance(node, (ast.For, ast.comprehension)):
            category, node = "iteration", node.target
        if category:
            spans.append((category, *bounds(node)))
    return spans


def token_annotations(tok, words, function):
    text = tok.decode(words, skip_special_tokens=False)
    spans = positions(text, function)
    previous = 0
    labels = []
    for i in range(len(words)):
        prefix = tok.decode(words[:i+1], skip_special_tokens=False)
        end = len(prefix)
        labels.append(sorted({c for c, start, stop in spans if previous < stop and end > start})
                      if text.startswith(prefix) and end > previous else [])
        if text.startswith(prefix):
            previous = end
    return labels, bool(spans)


def source_pairs(tok, fit):
    native_roles = [study.saved(k)["qualified"] for k in ("causal_source", "late_teacher_source")]
    cases = {q["id"]: (i, q) for i, q in enumerate(prior.READ(study.SOURCE))}
    original = study.saved("student")
    pairs = []
    for key, anchor in fit["anchors"].items():
        chosen = next(item for role in native_roles if (item := role.get(key)) is not None and
                      (item["teacher"], item["anchor"]) == (anchor["teacher"], anchor["anchor"]))
        row, case = cases[key]
        for index, (incumbent, target) in enumerate(anchor["actions"]):
            observed = {}
            for shape, native in chosen["states"].items():
                release = native["release"]
                action = release["actions"][index]
                offset = action["offset"]
                categories, _ = token_annotations(tok, release["tokens"], case["function"])
                site = set(categories[offset])
                track = study.driver.words(original[shape][row])
                if track[:offset] == release["tokens"][:offset]:
                    old_syntax, _ = token_annotations(tok, track, case["function"])
                    site.update(old_syntax[offset])
                if tok.decode([int(incumbent)], skip_special_tokens=False).strip() in ("return", "break", "continue"):
                    site.add("exit")
                observed[shape] = {"position": offset, "syntax": sorted(site)}
            kinds = sorted({c for outcome in observed.values() for c in outcome["syntax"]})
            pairs.append({"case": key, "move": index+1, "incumbent": incumbent, "target": target,
                          "spellings": [tok.decode([int(t)], skip_special_tokens=False) for t in (incumbent, target)],
                          "syntax": kinds, "shapes": observed})
    return pairs


def dependencies():
    selection = prior.pinned(retry.SELECTION)
    path = retry.paths(selection["qualifier"])
    return path, prior.pinned(path["LOCK"])


def freeze(gpu):
    if LOCK.exists():
        plan = prior.pinned(LOCK)
        verify(ROSTER, plan["roster_sha256"])
        if plan["gpu"] != gpu:
            raise ValueError("The prospective GPU changed")
        return plan
    from scripts import olmo3_fallback_coverage_author as author

    base = study.freeze()
    path, fitted = dependencies()
    files = (Path(__file__), AUTHOR, study.LOCK, study.receipt("cold_paired"), study.receipt("student"), retry.SELECTION,
             path["LOCK"], path["FIT"], path["MODEL"], forks.OUT, late.OUT)
    tok = Tokenizer.from_file(str(Path(base["model"]["path"]) / "tokenizer.json"))
    candidate = prior.READ(path["MODEL"])
    audit = prior.pinned(path["FIT"])["audit"]
    if audit["parameters"] != base["model"]["parameters"] or not audit["identical_other_tensors"]:
        raise ValueError("A shared native body and fixed parameters are required")
    history = [q for file in (study.SOURCE, study.HELD) for q in prior.READ(file)]
    names, texts = {r["function"] for r in history}, {study.driver.normalize(r["question"]) for r in history}
    additions = []
    for item in author.prospective():
        q = {k: v for k, v in item.items() if k != "oracle"}
        normal = study.driver.normalize(q["question"])
        reference = f"```python\n{item['oracle']}\n```"
        if (q["function"] in names or normal in texts or len(set(q["tests"])) < 8 or
                not study.driver.scoring.source.panel.program_score(q, reference)[0]):
            raise ValueError(f"Nonfresh or unverified exercise {q['id']}")
        names.add(q["function"])
        texts.add(normal)
        prompt = prior.OLD.prior.code_prompt(q)
        additions.append(q | {"prompt": prompt, "input_ids": tok.encode(prompt, add_special_tokens=False).ids})
    if len(additions) not in (4, 8) or len({q["id"] for q in additions}) != len(additions):
        raise ValueError("The prospective cohort must have four or eight unique cases")
    study.driver.scoring.source.fixed.reserved.write_private(ROSTER, additions)
    plan = {"pins": {str(p): sha(p) for p in files}, "roles": {"base": base["model"], "candidate": candidate},
            "roster_sha256": sha(ROSTER), "rank": MAX_RANK, "gap": MAX_GAP, "cap": base["cap"],
            "stops": base["stops"], "gpu": gpu, "pairs": source_pairs(tok, fitted), "rows": fitted["editable"],
            "scope": "Freeze independent authors before scoring. On every actual base state compare both full native "
                     "heads, sharing the unchanged body. A directional opportunity requires the original trained "
                     "winner and its original target within the fixed rank and logit gap. A structurally matched one "
                     "also shares any syntax class with its training site. Record any-pair and any-row coverage "
                     "separately, including full argmax changes. Compare freely generated candidate paths and strict "
                     "real-EOS programs. No intervention, threshold tuning, weight updates, or held reuse."}
    write_json(LOCK, plan)
    return plan


class ObserveHead:
    def __init__(self, counterfactual, pairs):
        self.weight = counterfactual
        self.incumbents = torch.tensor([r["incumbent"] for r in pairs], device=counterfactual.device)
        self.targets = torch.tensor([r["target"] for r in pairs], device=counterfactual.device)
        self.vocab = torch.arange(counterfactual.shape[0], device=counterfactual.device)
        self.samples = []

    def reading(self, raw):
        scores = raw[:, -1].float()
        best = scores.argmax(dim=1)
        selected = scores.index_select(1, self.targets)
        scores_by_token = scores[:, None, :]
        target = selected[:, :, None]
        rank = 1 + ((scores_by_token > target) | ((scores_by_token == target) &
                   (self.vocab[None, None, :] < self.targets[None, :, None]))).sum(dim=-1)
        return best, scores, rank, selected - scores.index_select(1, self.incumbents)

    def __call__(self, module, args, output):
        if not self.samples and not torch.equal(linear(args[0], module.weight), output):
            raise ValueError("Functional dense head differs from the actual native head")
        aa, _, ar, am = self.reading(output)
        bb, b, br, bm = self.reading(linear(args[0], self.weight))
        cross = b.gather(1, bb[:, None]) - b.gather(1, aa[:, None])
        winners = (aa[:, None], bb[:, None], cross, ar, am, br, bm)
        self.samples.append(torch.cat(winners, dim=1))


def examine(plan, tok, q, base, sampled):
    words = study.driver.words(base)
    if len(sampled) < len(words):
        raise ValueError(f"Missing native forward steps for {q['id']}")
    categories, parsed = token_annotations(tok, words, q["function"])
    pairs, changes, visible, touched = plan["pairs"], [], [], []
    n = len(pairs)
    for offset, (token, syntax, v) in enumerate(zip(words, categories, sampled, strict=False)):
        winner, next_winner, cross = v[:3]
        if winner != token:
            raise ValueError(f"Recorded native head argmax mismatches generated suffix at {q['id']}/{offset}")
        candidate = int(next_winner)
        if winner != candidate:
            changes.append({"offset": offset, "old": token, "new": candidate, "gap_over_old": cross, "syntax": syntax})
        if winner in plan["rows"]:
            touched.append(offset)
        for j, pair in enumerate(pairs):
            ar, am, br, bm = [v[3+k*n+j] for k in range(4)]
            if token not in (pair["incumbent"], pair["target"]):
                continue
            direction = token == pair["incumbent"]
            near = direction and ar <= plan["rank"] and -am <= plan["gap"]
            visible.append({"offset": offset, "move": j, "syntax": syntax, "near": near, "direction": direction,
                            "source_syntax": bool(set(syntax) & set(pair["syntax"])),
                            "generated_source_target": candidate == pair["target"],
                            "base_rank": ar, "candidate_rank": br, "before": am, "after": bm})
    return {"parsed": parsed, "observed_offsets": len(words), "compiled_syntax_counts": dict(Counter(
        element for slot in categories for element in slot)), "visible": visible, "changes": changes,
            "edited_rows_on_native_path": touched}


def compare(cases, baseline, candidate, coverage):
    detail = {}
    for shape in "41":
        rows = []
        for q, base, test, trace in zip(cases, baseline[shape], candidate[shape], coverage[shape], strict=True):
            a, b = (study.driver.words(r) for r in (base, test))
            divergence = next((i for i, (x,y) in enumerate(zip(a, b, strict=False)) if x != y), None)
            changes = trace["changes"]
            if (changes[0]["offset"] if changes else None) != divergence:
                raise ValueError(f"Paired free candidate and native head counterfactual disagree at {q['id']}/{shape}")
            rows.append({"id": q["id"], "mode": q["mode"], "strict": [base["strict"], test["strict"]],
                         "parsed": trace["parsed"], "first_divergence": divergence,
                         "edited_row_positions": len(trace["edited_rows_on_native_path"]),
                         "global_pair_positions": len({v["offset"] for v in trace["visible"] if v["near"]}),
                         "matched_pair_positions": len({v["offset"] for v in trace["visible"] if v["near"] and v["source_syntax"]}),
                         "matched_pair_crossings": len({v["offset"] for v in trace["visible"] if v["near"] and
                                                        v["source_syntax"] and v["generated_source_target"]}),
                         "native_head_crossings": len(changes)})
        detail[shape] = rows
    return detail


@torch.inference_mode()
def run(gpu):
    plan = freeze(gpu)
    if OUT.exists():
        return prior.pinned(OUT)
    cases = prior.READ(ROSTER)
    baseline, candidate, coverage = {}, {}, {}
    with prior.gpu_lease(gpu) as device:
        torch.set_float32_matmul_precision("highest")
        model, tok = prior.model({"models": plan["roles"]}, "base", device)
        edit = torch.tensor(plan["rows"], device=device)
        changed = prior.head_rows(plan["roles"]["candidate"], plan["rows"]).to(device)
        counterfactual = model.lm_head.weight.clone()
        counterfactual.index_copy_(0, edit, changed)
        if model.lm_head.bias is not None:
            raise ValueError("Unexpected native head bias")
        for shape in (4, 1):
            key = str(shape)
            baseline[key], coverage[key] = [], []
            for start in range(0, len(cases), shape):
                group = cases[start:start + shape]
                observer = ObserveHead(counterfactual, plan["pairs"])
                hook = model.lm_head.register_forward_hook(observer)
                try:
                    rows = prior.OLD.generate(model, tok, group, plan | {"batch": shape})
                finally:
                    hook.remove()
                data = torch.stack(observer.samples, dim=1).tolist()
                baseline[key].extend(rows)
                coverage[key].extend(examine(plan, tok, q, row, raw) for q, row, raw in
                                     zip(group, rows, data, strict=True))
        model.lm_head.weight.index_copy_(0, edit, changed)
        for shape in (4, 1):
            candidate[str(shape)] = prior.OLD.generate(model, tok, cases, plan | {"batch": shape})
    details = compare(cases, baseline, candidate, coverage)
    study.store("coverage_raw", {"baseline": baseline, "candidate": candidate, "coverage": coverage}, (LOCK,))
    result = {"pins": {str(p): sha(p) for p in (LOCK, study.receipt("coverage_raw"))}, "cases": details}
    write_json(OUT, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=3)
    cli.add_argument("--freeze-only", action="store_true")
    args = cli.parse_args()
    summary = freeze(args.gpu) if args.freeze_only else run(args.gpu)
    print(summary.get("cases", summary["pins"]), flush=True)
