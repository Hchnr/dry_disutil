"""Surgical, executable checks of a native paired code decision."""

import argparse
import ast
import io
import token
import tokenize
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import eval_olmo3_semantic_code_pairs as panel
from scripts.ifeval_run import sha, verify, write_json

REPORT, WORK = panel.REPORT, panel.WORK
LOCK = REPORT / "local_protocol.json"
LOCAL = REPORT / "local_cases_receipt.json"
DATA = WORK / "local_cases.json"
RELATIONS = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}


def freeze():
    panel.freeze()
    if LOCK.exists():
        p = panel.probe.fit_read(LOCK)
        for file, digest in p["pins"].items():
            verify(file, digest)
        return p
    p = {"pins": {str(file): sha(file) for file in (Path(__file__), panel.LOCK, Path(panel.__file__),
                                                    Path("src/drydistill/code_test.py"),
                                                    Path("src/drydistill/olmo_fixed_shape_decode.py"))},
         "local_max_token_span": 6, "minimum_teacher_edge": .0625, "minimum_causal_events": 3,
         "minimum_causal_families": 2,
         "localization": "Only a strict original peer solution and a strict actual teacher own solution. "
                         "Enumerate one executable local relation, event-index, or order-key edit in the "
                         "original generated source. Require one unique edit that executes own and fails peer. "
                         "Retain the original tokenization outside at most six changed tokens.",
         "shared_state": "At the exactly replayed mixed prefix, score desired-vs-base actions under the actual "
                         "teacher on both own and peer prompts. Standard fixed physical B8, full vocabulary, "
                         "opposing finite teacher preference on the two prompts before a rescue can count.",
         "intervention": "On each admitted own prompt verify full greedy identity with original native generation, "
                         "then replace just the localized token span and resume completely free decoding. Require "
                         "own execution and natural EOS and peer-test failure. Data reserved for later rewrite "
                         "test are not accessed."}
    write_json(LOCK, p)
    return p


def snippet(text):
    cut = text.rfind("</think>")
    start = cut + len("</think>") if cut >= 0 else 0
    rest = text[start:]
    start += len(rest) - len(rest.lstrip())
    rest = rest.strip()
    matches = list(panel.BASE.FENCED.finditer(rest))
    if matches:
        last = matches[-1]
        raw = last.group(1)
        start += last.start(1) + len(raw) - len(raw.lstrip())
        return start, raw.strip()
    return start, rest


def char_offsets(code):
    lines = code.splitlines(keepends=True)
    offsets = [0]
    acc = 0
    for line in lines:
        acc += len(line)
        offsets.append(acc)
    return offsets, lines


def node_span(node, offsets, lines):
    start, stop = node.lineno - 1, node.end_lineno - 1
    a = len(lines[start].encode()[:node.col_offset].decode())
    b = len(lines[stop].encode()[:node.end_col_offset].decode())
    return offsets[start] + a, offsets[stop] + b


def alternatives(code, axis):
    offsets, lines = char_offsets(code)
    tree = ast.parse(code)
    if axis in ("boundary", "tie"):
        for op in tokenize.generate_tokens(io.StringIO(code).readline):
            if op.type != token.OP or op.string not in RELATIONS:
                continue
            a, b = op.start, op.end
            yield offsets[a[0] - 1] + a[1], offsets[b[0] - 1] + b[1], RELATIONS[op.string]
    if axis == "tie":
        for node in ast.walk(tree):
            if not isinstance(node, ast.Subscript):
                continue
            ind = node.slice
            a, b = node_span(ind, offsets, lines)
            if code[a:b] in ("0", "-1"):
                yield a, b, "-1" if code[a:b] == "0" else "0"
    if axis == "order":
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "reverse":
                a, b = node_span(node.value, offsets, lines)
                if code[a:b] in ("True", "False"):
                    yield a, b, "False" if code[a:b] == "True" else "True"
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice) and node.slice.step is not None:
                a, b = node_span(node.slice.step, offsets, lines)
                if code[a:b] in ("1", "-1"):
                    yield a, b, "-1" if code[a:b] == "1" else "1"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("sorted", "list", "len"):
                if node.func.id == "sorted" and all(k.arg != "reverse" for k in node.keywords):
                    _, b = node_span(node, offsets, lines)
                    yield b - 1, b - 1, ", reverse=True"
                if node.func.id == "len":
                    a, b = node_span(node, offsets, lines)
                    before = code[a - 1:a]
                    if before == "-":
                        yield a - 1, a, ""
                    else:
                        yield a, a, "-"


def exact_retokenize(tokenizer, original, left, right, fix, maximum):
    text = tokenizer.decode(original, skip_special_tokens=False)
    edited = text[:left] + fix + text[right:]
    # Complete decode lengths come from the actual emitted token sequence, not from re-tokenizing that sequence.
    boundaries = [(i, len(tokenizer.decode(original[:i], skip_special_tokens=False))) for i in range(len(original) + 1)]
    before = [q for q in boundaries if q[1] <= left and q[1] >= max(0, left - 12)]
    after = [q for q in boundaries if q[1] >= right and q[1] <= right + 12]
    variants = []
    for (i, start) in before:
        for j, stop in after:
            if j <= i or j - i > maximum:
                continue
            patch_text = text[start:left] + fix + text[right:stop]
            patch = tokenizer.encode(patch_text, add_special_tokens=False).ids
            unchanged = tokenizer.decode(original[:i] + patch + original[j:], skip_special_tokens=False)
            if unchanged != edited or not patch or len(patch) > maximum:
                continue
            lead = next((k for k, (x, y) in enumerate(zip(original[i:j], patch)) if x != y),
                        min(j - i, len(patch)))
            pivot, remaining = i + lead, patch[lead:]
            if remaining and pivot < j:
                variants.append((len(remaining) + j - pivot, pivot, j, remaining))
    if not variants:
        return None
    _, i, j, patch = min(variants)
    return i, j, patch


def localize(style):
    p = freeze()
    receipt = REPORT / f"{style}_stats.json"
    panel.stats(style)
    selection = panel.probe.fit_read(receipt)["teacher_discriminates_mixed_peer_only"]
    outputs = panel.results("mixed", style)
    pm = panel.freeze()
    tokenizer = Tokenizer.from_file(str(Path(pm["roles"]["mixed"]["path"]) / "tokenizer.json"))
    rows = {r["id"]: r for r in panel.prompts(style)}
    results, missing = [], []
    for item in selection:
        case = rows[item["id"]]
        original = outputs[item["id"]]["tokens"]
        text = tokenizer.decode(original, skip_special_tokens=False)
        base, code = snippet(text)
        repairs = set()
        for i, j, patch in alternatives(code, case["axis"]):
            edited = code[:i] + patch + code[j:]
            ours = panel.BASE.program_score(case, edited)
            peer = panel.BASE.program_score(case | {"tests": case["peer_tests"]}, edited)
            if ours == (True, "pass") and peer == (False, "wrong"):
                repairs.add((i, j, patch))
        if len(repairs) != 1:
            missing.append(item | {"valid_edits": len(repairs)})
            continue
        i, j, patch = next(iter(repairs))
        result = exact_retokenize(tokenizer, original, base + i, base + j, patch, p["local_max_token_span"])
        if result is None:
            missing.append(item | {"valid_edits": 1, "token_aligned": False})
            continue
        first, end, force = result
        if force[0] == original[first]:
            raise ValueError("The certified first divergence is not a divergence")
        results.append(item | {"common": original[:first], "original": original,
                               "position": first, "old_tokens": original[first:end], "new_tokens": force,
                               "edit": {"before": code[i:j], "after": patch}})
    private = DATA.with_stem(f"local_{style}")
    panel.probe.safety.reserved.write_private(private, results)
    print("teacher/mixed semantic forks", len(selection), "unique executable token edits", len(results), flush=True)
    out = LOCAL.with_stem(f"local_{style}_receipt")
    write_json(out, {"local_protocol_sha256": sha(LOCK), "paired_scores_sha256": sha(receipt),
                     "path": str(private), "sha256": sha(private), "selected": len(results), "unavailable": missing,
                     "sites": [{"id": q["id"], "family": q["family"], "position": q["position"],
                                "edit": q["edit"], "donors": q["donors"]} for q in results]})
    return results


def local_rows(style):
    freeze()
    receipt = LOCAL.with_stem(f"local_{style}_receipt")
    p = panel.probe.fit_read(receipt)
    verify(LOCK, p["local_protocol_sha256"])
    verify(panel.REPORT / f"{style}_stats.json", p["paired_scores_sha256"])
    verify(p["path"], p["sha256"])
    return panel.probe.fit_read(p["path"])


def arranged(style, rows):
    info = {r["id"]: r for r in panel.prompts(style)}
    for q in rows:
        yield {"case": info[q["id"]], "peer_case": info[q["peer"]], **q}


def native_probe(runner, group):
    prompts = [x["prompt"] for x in group]
    logits = runner.prefill(prompts, list(range(len(group))))
    maximum = max(x["position"] for x in group)
    results = [None] * len(group)
    for t in range(maximum + 1):
        for j, r in enumerate(group):
            if t != r["position"]:
                continue
            desired, old = r["new_tokens"][0], r["old_tokens"][0]
            best = int(logits[j].argmax())
            margin = float(logits[j, desired].float() - logits[j, old].float())
            results[j] = {"id": r["id"], "condition": r["condition"], "winner": best, "margin": margin,
                          "desired": desired, "old": old, "position": t}
        if t == maximum:
            break
        active = [r["position"] > t for r in group]
        tokens = [r["common"][t] if live else 0 for r,live in zip(group,active,strict=True)]
        cursors = [len(q) + t if live else 0 for q,live in zip(prompts,active,strict=True)]
        pad = [0] * (panel.BATCH - len(group))
        runner.step(tokens + pad, cursors + pad)
        logits = runner.decode_logits[:len(group)]
    return results


@torch.inference_mode()
def preferences(role, style, device):
    p = panel.freeze()
    sites = list(arranged(style, local_rows(style)))
    requested = [{**q, "condition": name, "prompt": q[k]["input_ids"]} for q in sites
                 if role == "mixed" or role in q["donors"] for name,k in (("own", "case"), ("peer", "peer_case"))]
    decisions = []
    if requested:
        net = panel.prior.load(p["roles"][role], device)
        with decoder_layer_rope():
            runner = panel.decoder(net, p)
            for left in range(0, len(requested), panel.BATCH):
                decisions.extend(native_probe(runner, requested[left:left+panel.BATCH]))
    name = REPORT / f"{style}_{role}_local_preference.json"
    write_json(name, {"local_protocol_sha256": sha(LOCK), "decisions": decisions})
    print(role, "same-history positions", decisions, flush=True)


def regenerate(runner, group, p, patched):
    ids = [q["case"]["input_ids"] for q in group]
    native = runner.prefill(ids, list(range(len(group)))).argmax(-1).tolist()
    tokens, ends = [[] for _ in group], [None] * len(group)
    for t in range(p["cap"]):
        actions, cursors = [0] * len(group), [0] * len(group)
        for j, q in enumerate(group):
            if ends[j]:
                continue
            onset = q["position"]
            patch = q["new_tokens"]
            if t < onset and native[j] != q["common"][t]:
                raise ValueError("The unforced mixed history failed its original native replay")
            if t == onset and native[j] != q["old_tokens"][0]:
                raise ValueError("The unmodified base did not take its registered syntax action")
            action = patch[t - onset] if patched and onset <= t < onset + len(patch) else native[j]
            if action in p["stops"]:
                ends[j] = "eos"
            else:
                tokens[j].append(action)
                actions[j], cursors[j] = action, len(ids[j]) + t
        if all(ends) or t + 1 == p["cap"]:
            break
        pad = [0] * (panel.BATCH - len(group))
        native = runner.step(actions + pad, cursors + pad)[:len(group)]
    return tokens, [end or "length" for end in ends]


@torch.inference_mode()
def intervene(style, device):
    p = panel.freeze()
    segments = list(arranged(style, local_rows(style)))
    results = []
    if segments:
        net = panel.prior.load(p["roles"]["mixed"], device)
        tokenizer = Tokenizer.from_file(str(Path(p["roles"]["mixed"]["path"]) / "tokenizer.json"))
        original = panel.results("mixed", style)
        with decoder_layer_rope():
            runner = panel.decoder(net, p)
            for left in range(0, len(segments), panel.BATCH):
                group = segments[left:left+panel.BATCH]
                neutral, neutral_ends = regenerate(runner, group, p, False)
                for q, seq, end in zip(group, neutral, neutral_ends, strict=True):
                    if seq != q["original"] or end != original[q["id"]]["finish"]:
                        raise ValueError("The natural program did not reproduce its recorded tokens and finish")
                tokens, ends = regenerate(runner, group, p, True)
                for q,seq,finish in zip(group,tokens,ends,strict=True):
                    text = tokenizer.decode(seq, skip_special_tokens=False)
                    results.append({"id": q["id"], "tokens": seq, "finish": finish}
                                   | panel.all_grades(q["case"], text, finish))
    raw = WORK / f"{style}_local_forced.json"
    panel.probe.safety.reserved.write_private(raw, {"rows": results})
    write_json(REPORT / f"{style}_local_forced_completion.json", {"local_protocol_sha256": sha(LOCK),
                                                                 "path": str(raw), "sha256": sha(raw), "n": len(results)})
    print("certified semantic replacement", [(x["id"], x["own_strict"], x["peer_strict"]) for x in results], flush=True)


def stats(style):
    p = freeze()
    sites = local_rows(style)
    arms = {}
    for role in panel.ROLES:
        q = panel.probe.fit_read(REPORT / f"{style}_{role}_local_preference.json")
        verify(LOCK, q["local_protocol_sha256"])
        arms[role] = {(r["id"], r["condition"]): r for r in q["decisions"]}
    receipt = panel.probe.fit_read(REPORT / f"{style}_local_forced_completion.json")
    verify(LOCK, receipt["local_protocol_sha256"])
    verify(receipt["path"], receipt["sha256"])
    changed = {r["id"]: r for r in panel.probe.fit_read(receipt["path"])["rows"]}
    results = []
    for site in sites:
        i, donors = site["id"], []
        for r in site["donors"]:
            own, peer = arms[r][i, "own"], arms[r][i, "peer"]
            if (own["winner"] == own["desired"] and own["margin"] >= p["minimum_teacher_edge"]
                    and peer["winner"] == peer["old"] and peer["margin"] <= -p["minimum_teacher_edge"]):
                donors.append(r)
        x = changed[i]
        results.append({"id": i, "family": site["family"], "axis": site["axis"], "teacher_switches": donors,
                        "forced_own": x["own_strict"], "forced_peer": x["peer"], "edit": site["edit"],
                        "supported": bool(donors and x["own_strict"] and not x["peer"])})
    supported = [r for r in results if r["supported"]]
    ready = len(supported) >= p["minimum_causal_events"] and len({r["family"] for r in supported}) >= p["minimum_causal_families"]
    final = {"local_protocol_sha256": sha(LOCK), "style": style, "n": len(results),
             "cases": results, "supported": supported, "passed": ready}
    write_json(REPORT / f"{style}_causal_result.json", final)
    print("localized", len(results), "strict native causal rescues", supported, "ready", ready, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("action", choices=("freeze", "localize", "preference", "intervene", "stats"))
    args.add_argument("--role", choices=panel.ROLES)
    args.add_argument("--style", choices=("first", "rewrite"), default="first")
    args.add_argument("--device", default="cuda:0")
    q = args.parse_args()
    if q.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif q.action == "localize":
        localize(q.style)
    elif q.action == "preference":
        preferences(q.role, q.style, q.device)
    elif q.action == "intervene":
        intervene(q.style, q.device)
    else:
        stats(q.style)
