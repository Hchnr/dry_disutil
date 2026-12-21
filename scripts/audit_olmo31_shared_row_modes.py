"""Audit three shared body rows on native, matched BF16 histories."""

import argparse
import ast
import fcntl
import hashlib
import io
import json
import math
import re
import tokenize
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from scripts import audit_olmo31_static_body_public as public
from scripts.ifeval_run import sha, verify, write_json
from scripts.olmo3_think_row_transport import Checkpoint

READ = public.phase.READ
REPORT = public.hold.REPORT.parent / "shared_row_modes"
WORK = public.hold.WORK.parent / REPORT.name
LOCK = REPORT / "protocol.json"
TARGET = {369: " for", 422: " if", 2860: " total"}
LAYERS = (16, 24)
REGRESSION = "gsm8k-509"
VIEWS = ("canonical", "ledger")
NOVEL = (
    ("school", "A school ordered 17 packets with 24 index cards each. Six packets were used whole, and 43 more cards were used. How many cards remain?", 221),
    ("ferry", "A ferry makes 8 crossings on Monday with 36 passengers each and 5 on Tuesday with 41 each. How many passengers crossed on those two days?", 493),
    ("flower", "A shop has 19 trays of 18 flowers. It sells 127 flowers in the morning and 86 in the afternoon. How many flowers are left?", 129),
    ("studio", "A studio sold 14 prints for 27 dollars each and spent 96 dollars for supplies. What was the revenue left after paying for supplies, in dollars?", 282),
    ("timetable", "A swimmer takes 17 minutes for warm-up and then swims 9 repeats of 4 minutes each. After a break of 11 minutes, the swimmer cools down for 13 minutes. How many minutes pass from the start to the finish?", 77),
    ("bus", "There are 57 passengers on a bus. At the first stop 16 leave and 8 get on. At the second stop 11 leave and 13 get on. How many are on the bus after the second stop?", 51),
    ("donation", "A volunteer group receives 9 boxes of 32 notebooks, keeps 48 for its next meeting, and shares the rest equally among 8 classes. How many notebooks does each class get?", 30),
    ("paper", "A print room starts with 420 sheets. It uses 3 stacks of 38 sheets each before lunch and 2 stacks of 39 sheets after lunch. How many sheets remain?", 228),
    ("courtyard", "A courtyard has three benches with 7 seats each and six benches with 4 seats each. Eight of all the seats are under repair. How many seats can be used?", 37),
    ("savings", "Nora had 115 dollars. She saves 23 dollars a week for 7 weeks, then spends 58 dollars. How many dollars does she have now?", 218),
    ("jam", "A stall filled 18 crates with 12 jars each, then receives 29 more jars outside the crates. It sells 173 jars. How many jars remain?", 72),
    ("lift", "A work lift moves 11 loads of 28 tiles each. The crew covers the first area with 109 tiles and the second area with 87 tiles. How many moved tiles are still unused?", 112),
    ("training", "Maya cycles 13 kilometers each day for 5 days and then 18 kilometers each day for 3 days. How many kilometers does she cycle?", 119),
    ("garden", "A gardener divides 156 bulbs equally among 12 rows. Three extra bulbs are planted in each row. How many bulbs are in one row now?", 16),
    ("books", "A library gets 26 cartons of 15 books each. It sends 138 books to one branch and 79 to another. How many of the received books remain?", 173),
    ("canteen", "A canteen serves 18 teams of 9 people each. Each person needs two napkins. The canteen has 370 napkins. How many napkins are left after serving everyone?", 46),
)
NOVEL_TEXT = {
    "canonical": "Work out the answer step by step. Give the final answer as \\boxed{an integer}.\n\n",
    "ledger": "Solve this as an arithmetic ledger with short prose entries headed Given, Check, and Total. "
              "Explain any conditional wording. Use an ordinary prose solution. "
              "Finish with \\boxed{an integer}.\n\n",
}
BOX = re.compile(r"\\boxed\s*\{\s*(-?\d[\d,]*)\s*\}")


def held_task(key):
    return hashlib.sha256(f"shared-row-diagnostic:{key}".encode()).digest()[0] < 85


def read_receipt(receipt, protocol):
    saved = READ(receipt)
    verify(protocol, saved["protocol_sha256"])
    verify(saved["raw"], saved["sha256"])
    return READ(saved["raw"])


def setup():
    base, plan, math_archive = public.freeze()
    _, author = public.hold.freeze()
    spec = public.hold.model_spec(base, "forward")
    root = Path(base["models"]["math_forward"]["path"])
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    if {row: tok.decode([row]) for row in TARGET} != TARGET:
        raise ValueError("Shared row vocabulary changed")
    physical = public.hold.REPORT.parent / "observed_competitors" / "physical_checkpoints.json"
    reversal = public.REPORT / "math_row_reversion" / "protocol.json"
    prior = {name: public.REPORT / f"{name}.json" for name in ("math", "code")}
    author_file = public.hold.REPORT / "forward_standalone.json"
    files = (Path(__file__).resolve(), public.LOCK, public.hold.LOCK, public.hold.ROWS,
             physical, reversal, author_file, public.hold.REPORT / "math_forward_standalone.json", *prior.values())
    cases = {}
    for view in VIEWS:
        cases[view] = []
        for ident, question, answer in NOVEL:
            prompt = NOVEL_TEXT[view] + question
            ids = tok.encode(prompt, add_special_tokens=False).ids
            cases[view].append({"id": f"shared-row-{ident}", "input_ids": ids, "answer": answer,
                                "prompt": prompt})
    novel_shapes = {view: plan["math_shapes"][f"math_{view}"] for view in
                    ("canonical", "reordered")}
    novel_shapes["ledger"] = novel_shapes.pop("reordered")
    for view, book in cases.items():
        if any(len(q["input_ids"]) > novel_shapes[view]["prompt_width"] for q in book):
            raise ValueError("New question does not fit the original prompt buckets")
    frozen = {
        "pins": {str(f): sha(f) for f in files}, "batch": base["batch"], "targets": TARGET,
        "layers": list(LAYERS), "models": {role: saved["shards"] for role, saved in
          (("math_forward", base["models"]["math_forward"]), ("forward", spec))},
        "novel_cases": cases, "novel_shapes": novel_shapes,
        "new_roles": ["math_forward", "forward"], "near_logit": 0.5,
        "archive_split": "SHA256(shared-row-diagnostic:<underlying-id>)[0] < 85 held, both views together",
        "labels": "Natural same-ID emitted word. Code labels strictly from executable reference-passing fenced code, "
                  "inside Python function body and outside strings or comments. Negative labels from unforced arithmetic.",
        "rule": "Per layer and per row direction = difference of development class means of unit-normalized native "
                "residual states with equal underlying-case weights. Threshold is midpoint of two dev class medians. "
                "Raw physical logit shifts and top-one changes are evaluated before any free-run divergence.",
        "scope": "Read-only diagnostic. No altered checkpoint, deployed gate, learned intervention or online oracle.",
    }
    if LOCK.exists():
        if READ(LOCK) != json.loads(json.dumps(frozen)):
            raise ValueError("Shared-row protocol changed")
    else:
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, frozen)
    return base, plan, math_archive, spec, author, read_receipt(author_file, public.hold.LOCK), prior


def body_offsets(text):
    """Find character offsets of Python tokens belonging to function bodies."""
    out = set()
    for block in re.finditer(r"```python[^\S\n]*\n(.*?)```", text, re.I | re.S):
        source = block.group(1)
        try:
            parsed = ast.parse(source)
            tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        except (SyntaxError, tokenize.TokenError):
            continue
        covered = set()
        for fn in ast.walk(parsed):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for item in fn.body:
                covered.update(range(item.lineno, item.end_lineno + 1))
        row_starts = list(np.cumsum([0, *[len(x) for x in source.splitlines(keepends=True)]]))
        for t in tokens:
            row, col = t.start
            if row in covered and t.type == tokenize.NAME and " " + t.string in TARGET.values():
                out.add(block.start(1) + row_starts[row - 1] + col)
    return out


def python_steps(tok, native):
    if not native["correct"]:
        return set()
    ids = native["tokens"]
    body = body_offsets(tok.decode(ids, skip_special_tokens=False))
    return {i for i, t in enumerate(ids) if t in TARGET and
            len(tok.decode(ids[:i], skip_special_tokens=False)) + 1 in body}


class PairedHead:
    def __init__(self, edited):
        self.edited = edited
        self.events = []

    def __call__(self, module, args, logits):
        self.events.append((args[0], F.linear(args[0], self.edited)))


def selected_prefills(captures, prompts):
    groups = defaultdict(list)
    for lane, ids in enumerate(prompts):
        groups[math.ceil(len(ids) / 64)].append((lane, len(ids) - 1))
    if len(groups) != len(captures):
        raise ValueError("Native prefill hook inventory changed")
    output = [None] * len(prompts)
    for group, features in zip(groups.values(), captures, strict=True):
        for i, (lane, last) in enumerate(group):
            output[lane] = features[i] if features.ndim == 2 else features[i, last]
    return torch.stack(output)


def make_item(q, native, other, group, cohort, mode, tok):
    item = {"id": q["id"], "prompt": q["input_ids"], "role": mode, "cohort": cohort,
            "group": group, "reference": None if native is None else native["tokens"],
            "finish": None if native is None else native["finish"], "answer": q.get("answer"),
            "code_steps": set(), "other": None if other is None else other["tokens"],
            "other_finish": None if other is None else other["finish"]}
    if cohort.startswith("code") and native is not None:
        item["code_steps"] = python_steps(tok, native)
    return item


def stops_for(base):
    return set(base["stops"])


def classify_novel(tok, item, tokens, finish):
    matches = BOX.findall(tok.decode(tokens, skip_special_tokens=False))
    return {"finish": finish, "boxes": len(matches),
            "strict": bool(finish == "eos" and matches and int(matches[-1].replace(",", "")) == item["answer"])}


@torch.inference_mode()
def replay(net, edited, tok, base, items, shape, view, feature, archive):
    """Run full same-cache paths and read both exact native heads at every position."""
    b = base["batch"]
    stops = stops_for(base)
    state_captures = [[] for _ in LAYERS]
    recorded, feature_records, summaries = [], [], []
    target_rows = torch.tensor(list(TARGET), device=net.lm_head.weight.device)
    hook = PairedHead(edited)
    with ExitStack() as stack:
        stack.enter_context(decoder_layer_rope())
        stack.enter_context(net.lm_head.register_forward_hook(hook))
        if feature:
            for index, records in zip(LAYERS, state_captures, strict=True):
                def capture(_, args, records=records):
                    records.append(args[0])
                stack.enter_context(net.model.layers[index].self_attn.q_proj.register_forward_pre_hook(capture))
        decoder = FixedShapeDecoder(net, batch=b, physical_batch=b, context=shape["context"],
                                    max_prompt=shape["prompt_width"])
        graph_hidden, graph_edited = hook.events[-1]
        graph_layers = [x[-1] for x in state_captures] if feature else []
        for start in range(0, len(items), b):
            pack = items[start:start + b]
            n = len(pack)
            prompts = [q["prompt"] for q in pack]
            hook.events.clear()
            for captures in state_captures:
                captures.clear()
            original = decoder.prefill(prompts, list(range(n)))
            hidden = selected_prefills([e[0] for e in hook.events], prompts)
            alternative = selected_prefills([e[1] for e in hook.events], prompts)
            h_layers = [selected_prefills(x, prompts) for x in state_captures] if feature else []
            started = [True] * n
            histories = [[] for _ in pack]
            report = [{"id": q["id"], "group": q["group"], "cohort": q["cohort"], "role": q["role"],
                       "steps": 0, "changed": 0, "shared_flips": 0, "first": None,
                       "native_archive_mismatch": 0, "other_shared_prefix_mismatch": 0,
                       "near": {t: 0 for t in TARGET}, "finish": "length"} for q in pack]
            prior_other = [q["other"] is not None for q in pack]
            for step in range(shape["cap"] + 1):
                scores, top = original[:n].max(-1)
                alt_scores, alt_top = alternative[:n].max(-1)
                both = torch.stack((top, alt_top), dim=1)
                deltas = alternative[:n, target_rows].float() - original[:n, target_rows].float()
                gaps = original[:n, target_rows].float() - scores[:, None].float()
                alt_margin = alternative[:n].gather(1, both).float()
                base_margin = original[:n].gather(1, both).float()
                margins = torch.stack((base_margin[:, 0] - base_margin[:, 1],
                                       alt_margin[:, 1] - alt_margin[:, 0]), dim=1)
                metrics = torch.cat((both, margins, deltas, gaps), dim=1).tolist()
                moves, offsets = [0] * b, [0] * b
                for lane, q in enumerate(pack):
                    if not started[lane]:
                        continue
                    m = metrics[lane]
                    old, new = int(m[0]), int(m[1])
                    winner = old if q["role"] == "math_forward" else new
                    r = report[lane]
                    if archive:
                        ref = q["reference"]
                        if step < len(ref):
                            emitted = ref[step]
                        elif q["finish"] == "eos":
                            emitted = winner
                            if emitted not in stops:
                                r["native_archive_mismatch"] += 1
                                r["finish"] = "eos"
                                started[lane] = False
                                continue
                        else:
                            started[lane] = False
                            continue
                        if emitted != winner:
                            r["native_archive_mismatch"] += 1
                        if prior_other[lane]:
                            candidate = q["other"]
                            other = new if q["role"] == "math_forward" else old
                            if step < len(candidate):
                                expected_other = candidate[step]
                                r["other_shared_prefix_mismatch"] += other != expected_other
                                prior_other[lane] = expected_other == emitted
                            elif q["other_finish"] == "eos":
                                r["other_shared_prefix_mismatch"] += other not in stops
                                prior_other[lane] = False
                            else:
                                prior_other[lane] = False
                    else:
                        emitted = winner
                    if step == shape["cap"]:
                        started[lane] = False
                        continue
                    r["steps"] += 1
                    choice = old != new
                    involved = ({old, new} & TARGET.keys()) if choice else set()
                    r["changed"] += choice
                    r["shared_flips"] += bool(involved)
                    if choice and r["first"] is None:
                        r["first"] = {"step": step, "old": old, "new": new, "base_margin": m[2],
                                      "edited_margin": m[3], "shared": sorted(involved)}
                    for i, token in enumerate(TARGET):
                        near = m[7 + i] >= -0.5
                        r["near"][token] += near
                        code_example = q["cohort"].startswith("code") and step in q["code_steps"]
                        math_example = q["cohort"].startswith("math")
                        label = ("code" if code_example else "math") if (
                            emitted == token and (code_example or math_example)) else None
                        if feature and (label is not None or token in involved):
                            data = {"id": q["id"], "cohort": q["cohort"], "group": q["group"],
                                    "role": q["role"], "step": step, "row": token, "label": label,
                                    "delta": m[4 + i], "gap": m[7 + i], "old": old, "new": new}
                            recorded.append(data)
                            states = [h[lane] if step == 0 else h[lane, 0] for h in h_layers]
                            feature_records.append(torch.stack([*states, hidden[lane]]).clone())
                    if emitted in stops:
                        r["finish"] = "eos"
                        started[lane] = False
                    else:
                        histories[lane].append(emitted)
                        moves[lane] = emitted
                        offsets[lane] = len(prompts[lane]) + step
                if not any(started) or step == shape["cap"]:
                    break
                decoder.step(moves, offsets)
                original, alternative, hidden = decoder.decode_logits, graph_edited, graph_hidden
                h_layers = graph_layers
            for lane, q in enumerate(pack):
                r = report[lane]
                r["tokens"] = histories[lane]
                if not archive:
                    r.update(classify_novel(tok, q, histories[lane], r["finish"]))
            summaries.extend(report)
            print(view, start + n, len(items), sum(r["native_archive_mismatch"] for r in report),
                  sum(r["changed"] for r in report), flush=True)
    return summaries, recorded, torch.stack(feature_records).cpu() if feature_records else None


def build_archive(tok, plan, archive, prior):
    for part in ("math", "code"):
        edited = read_receipt(prior[part], public.LOCK)
        for view, (rows, shape, _, original, _) in public.cases(plan, archive, part).items():
            newer = {q["id"]: q for q in edited[view]}
            result = []
            for q in rows:
                ident = q["id"]
                cohort = ("math_regression" if part == "math" and ident == REGRESSION else
                          f"{part}_{'hold' if held_task(ident) else 'dev'}")
                role = "math_forward" if part == "math" else "forward"
                raw, other = (original, newer) if part == "math" else (newer, original)
                result.append(make_item(q, raw[ident], other[ident], view, cohort, role, tok))
            yield view, shape, result


def build_novel(tok, plan, author, author_scores):
    shape = author["shape"]["fresh"]
    cases = READ(public.hold.ROWS)["standalone"]
    scores = {q["id"]: q for q in author_scores}
    original_path = public.hold.REPORT / "math_forward_standalone.json"
    original = {q["id"]: q for q in read_receipt(original_path, public.hold.LOCK)}
    yield "author", shape, [make_item(q, scores[q["id"]], original[q["id"]], "standalone",
                                    "code_author", "forward", tok) for q in cases]
    for view, questions in plan["novel_cases"].items():
        for role in plan["new_roles"]:
            key = f"{view}_{role}"
            items = [make_item(q, None, None, view, "math_novel", role, tok) for q in questions]
            yield key, plan["novel_shapes"][view], items


@torch.inference_mode()
def run(base, plan, math_archive, spec, author, author_scores, prior, part, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    net, tok = public.study.load(base, base["models"]["math_forward"], device)
    with ExitStack() as stack:
        edit = Checkpoint(stack, spec)
        source = Checkpoint(stack, base["models"]["math_forward"])
        if set(edit.index) != set(source.index):
            raise ValueError("Checkpoint key inventory changed")
        original_weight = source.tensor("lm_head.weight")
        edited_weight = edit.tensor("lm_head.weight")
        if original_weight.dtype != torch.bfloat16 or edited_weight.dtype != torch.bfloat16:
            raise ValueError("Native BF16 head required")
        affected = torch.where((original_weight != edited_weight).any(-1))[0].tolist()
        stated = spec["source_statistics"]["geometry"]["rows"]
        if affected != stated or not set(TARGET).issubset(affected):
            raise ValueError("Physical edited row inventory disagrees with signed construction")
        for name in edit.index:
            if name == "lm_head.weight":
                continue
            a, b = source.index[name], edit.index[name]
            if base["models"]["math_forward"]["shards"][a] != spec["shards"][b] and (
                not torch.equal(source.tensor(name), edit.tensor(name))):
                raise ValueError(f"Extra changed tensor: {name}")
        patched = edited_weight.to(device)
    frozen = READ(LOCK)
    groups = (build_archive(tok, plan, math_archive, prior) if part == "archive" else
              build_novel(tok, frozen, author, author_scores))
    for key, shape, items in groups:
        location = WORK / f"{key}.json"
        matrix = WORK / f"{key}.pt"
        receipt = REPORT / f"{key}.json"
        if receipt.exists():
            p = READ(receipt)
            verify(LOCK, p["protocol_sha256"])
            verify(location, p["json_sha256"])
            verify(matrix, p["features_sha256"])
            continue
        active_archive = part == "archive" or key == "author"
        output, events, features = replay(net, patched, tok, base, items, shape, key, True, active_archive)
        write_json(location, {"trajectories": output, "events": events})
        torch.save(features, matrix)
        write_json(receipt, {"protocol_sha256": sha(LOCK), "shape": shape, "groups": len(items),
                            "events": len(events), "json_sha256": sha(location), "json": str(location),
                            "features_sha256": sha(matrix), "features": str(matrix),
                            "confirmed_edited_rows": affected})


def collect(keys):
    rows, features, events = [], [], []
    for key in keys:
        p = READ(REPORT / f"{key}.json")
        verify(LOCK, p["protocol_sha256"])
        verify(p["json"], p["json_sha256"])
        verify(p["features"], p["features_sha256"])
        q = READ(p["json"])
        rows.extend(q["trajectories"])
        events.extend(q["events"])
        state = torch.load(p["features"], map_location="cpu", weights_only=True)
        if state is not None:
            if len(state) != len(q["events"]):
                raise ValueError("Feature alignment changed")
            features.append(state)
    return rows, events, torch.cat(features).float()


def auc(positive, negative):
    p, n = np.asarray(positive), np.asarray(negative)
    if not len(p) or not len(n):
        return None
    return float(((p[:, None] > n).mean() + 0.5 * (p[:, None] == n).mean()))


def task_mean(which, features, events):
    items = defaultdict(list)
    for j in which:
        items[events[j]["id"]].append(j)
    return torch.stack([features[arr].mean(0) for arr in items.values()]).mean(0)


def stats(vals):
    return [float(x) for x in np.quantile(vals, [0.1, 0.5, 0.9])] if len(vals) else None


def evaluate():
    keys = ["math_canonical", "math_reordered", "original_break", "direct_break", "author",
            *[f"{view}_{role}" for view in VIEWS for role in ("math_forward", "forward")]]
    raw, events, features = collect(keys)
    features = F.normalize(features, dim=-1)
    corpus = defaultdict(list)
    for j, q in enumerate(events):
        if q["label"] and q["cohort"] != "math_regression":
            corpus[q["row"], q["cohort"], q["role"], q["group"]].append(j)

    def items(row, cohort, role, view=None):
        return [i for (r, c, who, g), arr in corpus.items() if (r, c, who) == (row, cohort, role)
                and (view is None or g == view) for i in arr]

    def summary(values, selected, threshold, positive):
        x = values[selected]
        return {"events": len(x), "tasks": len({events[i]["id"] for i in selected}),
                "code_votes": int((x > threshold).sum()), "code_rate": float((x > threshold).float().mean())
                if len(x) else None, "rates_correct_if_class": "code" if positive else "math",
                "score_p10_p50_p90": stats(x), "delta_p10_p50_p90": stats([events[i]["delta"] for i in selected])}

    output = {}
    for row, word in TARGET.items():
        pos = items(row, "code_dev", "forward")
        neg = items(row, "math_dev", "math_forward")
        groups = {"old_code": items(row, "code_hold", "forward"),
                  "old_math": items(row, "math_hold", "math_forward"),
                  "author_code": items(row, "code_author", "forward"),
                  "novel_canonical": items(row, "math_novel", "math_forward", "canonical"),
                  "novel_ledger": items(row, "math_novel", "math_forward", "ledger")}
        output[word.strip()] = {"row": row, "dev_events": [len(pos), len(neg)],
                                 "dev_tasks": [len({events[i]["id"] for i in j}) for j in (pos, neg)]}
        if not pos or not neg:
            continue
        direction = F.normalize(task_mean(pos, features, events) - task_mean(neg, features, events), dim=-1)
        scores = (features * direction).sum(-1)
        threshold = (scores[pos].median(dim=0).values + scores[neg].median(dim=0).values) * .5
        views = {}
        for v, label in enumerate((*LAYERS, "readout")):
            level, limit = scores[:, v], threshold[v]
            table = {g: summary(level, selected, limit, g.endswith("code"))
                     for g, selected in groups.items()}
            pairs = {"archive": ("old_code", "old_math"),
                     "author_vs_novel_canonical": ("author_code", "novel_canonical"),
                     "author_vs_novel_ledger": ("author_code", "novel_ledger")}
            aucs = {}
            for group, (p, n) in pairs.items():
                pi, ni = groups[p], groups[n]
                aucs[group] = {
                    "state": auc(level[pi], level[ni]),
                    "edit_delta": auc([events[i]["delta"] for i in pi], [events[i]["delta"] for i in ni]),
                    "relative_position_control": auc([-events[i]["step"] for i in pi],
                                                     [-events[i]["step"] for i in ni]),
                }
            forks = [{**q, "score": float(level[b]), "code_vote": bool(level[b] > limit)}
                     for b, q in enumerate(events) if q["row"] == row and q["cohort"] == "math_regression"
                     and q["old"] != q["new"] and q["row"] in (q["old"], q["new"])]
            views[str(label)] = {"threshold": float(limit), "holdout": table, "aucs": aucs,
                                 "known_math_target_flips": forks}
        output[word.strip()]["layers"] = views

    by = defaultdict(list)
    for q in raw:
        by[(q["cohort"], q["group"], q["role"])].append(q)
    traces = {}
    for (cohort, group, role), rows in by.items():
        record = {"cases": len(rows), "steps": sum(q["steps"] for q in rows),
                  "same_history_top1_flips": sum(q["changed"] for q in rows),
                  "shared_row_top1_flips": sum(q["shared_flips"] for q in rows),
                  "cases_with_shared_row_flip": sum(q["shared_flips"] > 0 for q in rows),
                  "native_archive_mismatch": sum(q["native_archive_mismatch"] for q in rows),
                  "other_shared_prefix_mismatch": sum(q["other_shared_prefix_mismatch"] for q in rows),
                  "first_flips": [dict(q["first"], id=q["id"]) for q in rows if q["first"]],
                  "near": {t: sum(q["near"][str(t)] for q in rows) for t in TARGET}}
        if cohort == "math_novel":
            record["strict"] = sum(q["strict"] for q in rows)
            record["eos"] = sum(q["finish"] == "eos" for q in rows)
        traces[f"{cohort}/{group}/{role}"] = record
    paired = {}
    for view in VIEWS:
        left = {q["id"]: q for q in by["math_novel", view, "math_forward"]}
        right = {q["id"]: q for q in by["math_novel", view, "forward"]}
        if set(left) != set(right):
            raise ValueError("Unpaired novel generation")
        paired[view] = {"exact_paths": sum((q["tokens"], q["finish"]) ==
                         (right[k]["tokens"], right[k]["finish"]) for k, q in left.items()),
                        "gains": [k for k, q in left.items() if not q["strict"] and right[k]["strict"]],
                        "losses": [k for k, q in left.items() if q["strict"] and not right[k]["strict"]]}
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "ranks": output,
                                      "trajectories": traces, "new_math_paired": paired})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("freeze", "archive", "novel", "compare"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.part == "compare":
        evaluate()
    else:
        inputs = setup()
        if args.part == "freeze":
            print(sha(LOCK), flush=True)
        else:
            lease = public.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease"
            with lease.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                run(*inputs, args.part, args.gpu)
