"""Probe role-selective hidden states at functional rather than lexical code forks."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from drydistill.code_test import check
from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_fixed_shape_decode import FixedShapeDecoder
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_lexical_code_branches as old
from scripts import audit_olmo31_winning_prefix_geometry as geometry
from scripts.ifeval_run import sha, verify, write_json

REPORT = old.REPORT / "functional_forks"
WORK = old.WORK / "functional_forks"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
ARMS = ("first_spelling", "second_spelling", "correct_operator", "opposite_operator")
LABELS = ("first_spelling", "second_spelling")


def options(q, spelling):
    arg = q["question"].split("(", 1)[1].split(")", 1)[0]
    name = q["pair"]
    if q["family"] == "runs":
        named = "start" if spelling == LABELS[0] else "edges"
        predicates = {"signal_edges": "x is True", "slot_edges": "x == 1",
                      "green_edges": "x == 'g'", "warm_edges": "x > 0"}
        text = (f"    {named} = []\n    state = [False] + [{predicates[name]} for x in {arg}] + [False]\n"
                "    for i in range(1, len(state) - 1):\n        if state[i] and not state[i")
        return text, (" -", " +"), 0 if q["variant"] == "start" else 1
    named = "max_len" if spelling == LABELS[0] else "max_length"
    events = {"step_span": ("if b == a", (" +", " -")),
              "jump_span": ("if b - a", (" ==", " >=")),
              "slope_span": ("if b", (" >", " >=")),
              "twin_span": ("if b", (" ==", " !="))}
    start, tokens = events[name]
    text = (f"    if not {arg}:\n        return 0\n    {named} = current = 1\n"
            f"    for a, b in zip({arg}, {arg}[1:]):\n        {start}")
    return text, tokens, int(q["variant"])


def freeze():
    base = old.freeze()
    if LOCK.exists():
        plan = old.READ(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        verify(CASES, plan["cases_sha256"])
        return plan
    tokenizer = Tokenizer.from_file(str(Path(base["sources"]["anchor"]["path"]) / "tokenizer.json"))
    code_tokenizer = Tokenizer.from_file(str(Path(base["sources"]["code31"]["path"]) / "tokenizer.json"))
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    cases = []
    for item in old.READ(old.CASES):
        row = {k: v for k, v in item.items() if k != "arms"}
        row["forks"] = {}
        for tag in LABELS:
            scaffold, ways, role = options(row, tag)
            start = encode(scaffold)
            authored = []
            for way in ways:
                ids = encode(scaffold + way)
                if ids[:-1] != start or ids != code_tokenizer.encode(scaffold + way, add_special_tokens=False).ids:
                    raise ValueError("The functional contrast is not a native one-token continuation")
                authored.append(ids[-1])
                if check(row["question"] + scaffold + way, row["tests"]) == "pass":
                    raise ValueError("The semantic prefix includes the whole solution")
            row["forks"][tag] = {"start": start, "candidate": authored, "role": role}
        x = row["forks"][LABELS[0]]
        row["arms"] = {k: row["forks"][k]["start"] for k in LABELS} | {
            "correct_operator": x["start"] + [x["candidate"][x["role"]]],
            "opposite_operator": x["start"] + [x["candidate"][1 - x["role"]]],
        }
        cases.append(row)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    old.SAVE(CASES, cases)
    pins = (Path(__file__), old.LOCK, old.CASES, Path("src/drydistill/olmo_fixed_shape_decode.py"))
    plan = base | {"pins": {str(p): sha(p) for p in pins}, "cases_sha256": sha(CASES), "arms": ARMS,
                   "scope": "Reuse the sixteen new task contracts under a different focused native probe. Move "
                            "the fixed prefix to the boundary operator or length predicate, before either option "
                            "can complete the specified algorithm. Compare fixed positive/opposite operator and "
                            "unforced completions. On both spelled prefixes and both same-history teachers, "
                            "capture actual hidden state and signed native gaps. Source input does not include "
                            "a finally passing program; this is a functional decision audit."}
    write_json(LOCK, plan)
    return plan


def geometry_read(net, plan, rows, width, context):
    cache = [None]

    def take(_, args):
        cache[0] = args[0]

    b = plan["batch"]
    saved = []
    with net.lm_head.register_forward_pre_hook(take):
        decoder = FixedShapeDecoder(net, batch=b, context=context, max_prompt=width, physical_batch=b)
        decode_state = cache[0]
        for label in LABELS:
            for start in range(0, len(rows), b):
                items = rows[start:start + b]
                prefixes = [q["input_ids"] for q in items]
                forced = [q["forks"][label]["start"] for q in items]
                sizes = [len(x) for x in prefixes]
                padding = [0] * (b - len(sizes))
                decoder.prefill(prefixes, list(range(len(prefixes))))
                for t in range(max(len(x) for x in forced)):
                    pos = [size + t if t < len(f) else 0 for size, f in zip(sizes, forced, strict=True)]
                    tok = [f[t] if t < len(f) else 0 for f in forced]
                    decoder.step(tok + padding, pos + padding)
                    for i, q in enumerate(items):
                        if t + 1 != len(forced[i]):
                            continue
                        ids = q["forks"][label]["candidate"]
                        a, b_alt = [int(k) for k in ids]
                        result = decoder.decode_logits[i].float()
                        h = decode_state[i].float().cpu()
                        direction = (net.lm_head.weight[a].float() - net.lm_head.weight[b_alt].float()).cpu()
                        saved.append({"case": q["id"], "pair": q["pair"], "family": q["family"], "alias": label,
                                      "code_role": q["forks"][label]["role"], "candidate": ids,
                                      "h": h, "a": direction,
                                      "margin": float(result[a] - result[b_alt]), "actual_top": int(result.argmax())})
        del decoder
    return saved


@torch.inference_mode()
def run(plan, role, device):
    source = plan["sources"][role]
    folder = Path(source["path"])
    for file, digest in source["shards"].items():
        verify(folder / file, digest)
    net = old.OLD.BASE.common.load_model(folder, device)
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    rows = old.READ(CASES)
    width = (max(len(q["input_ids"]) for q in rows) + 63) // 64 * 64
    b = plan["batch"]
    context = (width + plan["limits"][old.GROUP] + 127) // 128 * 128
    folder = REPORT / role
    directory = WORK / role
    folder.mkdir(exist_ok=True)
    directory.mkdir(exist_ok=True, mode=0o700)
    geometry_receipt, persistent_states = folder / "geometry.json", directory / "geometry.pt"
    with decoder_layer_rope():
        if geometry_receipt.exists():
            rec = old.READ(geometry_receipt)
            verify(LOCK, rec["protocol_sha256"])
            verify(persistent_states, rec["sha256"])
        else:
            saved = geometry_read(net, plan, rows, width, context)
            tmp = persistent_states.with_suffix(".pending")
            torch.save(saved, tmp)
            tmp.replace(persistent_states)
            write_json(geometry_receipt, {"protocol_sha256": sha(LOCK), "raw": str(persistent_states),
                                          "sha256": sha(persistent_states), "count": len(saved), "model": source})
        decoder = SpliceDecoder(net, batch=b, physical_batch=b, max_prompt=width, context=context)
        for arm in ARMS:
            meta, raw = folder / (arm + ".json"), directory / (arm + ".json")
            if meta.exists():
                receipt = old.READ(meta)
                verify(LOCK, receipt["protocol_sha256"])
                verify(raw, receipt["raw_sha256"])
                continue
            forced = lambda row, dose, foil, chosen=arm: old.ForcedSeed(tuple(row["case"]["arms"][chosen]))
            with patch.object(old.REPLAY, "make_splice", forced):
                outcomes = old.REPLAY.release(decoder, tok, [{"case": q} for q in rows], old.GROUP, plan)
            if any(outcomes[q["id"]]["applied"] != q["arms"][arm] for q in rows):
                raise ValueError("Functional release failed to supply the declared prefix")
            old.SAVE(raw, outcomes)
            write_json(meta, {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw),
                              "checkpoint": source, "passes": sum(x["correct"] for x in outcomes.values())})
            print(role, arm, sum(x["correct"] for x in outcomes.values()), "/", len(rows), flush=True)


def summarize(plan):
    rows = old.READ(CASES)
    states, scores, evidence = {}, {}, {}
    for role in old.ROLES:
        model_dir = REPORT / role
        diagnostic = model_dir / "geometry.json"
        record = old.READ(diagnostic)
        verify(LOCK, record["protocol_sha256"])
        verify(Path(record["raw"]), record["sha256"])
        evidence[str(diagnostic)] = sha(diagnostic)
        states[role] = {(q["case"], q["alias"]): q for q in torch.load(record["raw"], weights_only=True)}
        scores[role] = {}
        for arm in ARMS:
            path = model_dir / (arm + ".json")
            receipt = old.READ(path)
            verify(LOCK, receipt["protocol_sha256"])
            verify(Path(receipt["raw"]), receipt["raw_sha256"])
            evidence[str(path)] = sha(path)
            scores[role][arm] = old.READ(Path(receipt["raw"]))
    facts, pairs, groups = [], [], {}
    for q in rows:
        for a in LABELS:
            u, v = (states[r][q["id"], a] for r in old.ROLES)
            readout, hidden, effective = geometry.split_margin(u["h"], v["h"], u["a"], v["a"])
            facts.append({"id": q["id"], "pair": q["pair"], "family": q["family"], "alias": a,
                          "target_role": q["forks"][a]["role"], "candidates": u["candidate"],
                          "anchor_margin": u["margin"], "code_margin": v["margin"],
                          "weight_component": readout, "hidden_component": hidden,
                          "rounding_difference": v["margin"] - u["margin"] - effective,
                          "anchor_argmax": u["actual_top"], "code_argmax": v["actual_top"]})
    for family in ("runs", "length"):
        eligible = [q for q in rows if q["family"] == family]
        for pair in sorted({q["pair"] for q in eligible}):
            left, right = [q["id"] for q in eligible if q["pair"] == pair]
            h = {(role, alias): states[role][left, alias]["h"] - states[role][right, alias]["h"]
                 for role in old.ROLES for alias in LABELS}
            gaps = {r: {a: states[r][left, a]["margin"] - states[r][right, a]["margin"] for a in LABELS}
                    for r in old.ROLES}
            pairs.append({"pair": pair, "family": family, "target_contrast": gaps,
                          "same_model_role_direction_across_alias": {
                              r: float(F.cosine_similarity(h[r, LABELS[0]], h[r, LABELS[1]], dim=0))
                              for r in old.ROLES},
                          "same_alias_role_direction_across_model": {
                              a: float(F.cosine_similarity(h[old.ROLES[0], a], h[old.ROLES[1], a], dim=0))
                              for a in LABELS}})
        result = {}
        for role in old.ROLES:
            choices = [r for r in facts if r["family"] == family]
            margin_key = "anchor_margin" if role == "anchor" else "code_margin"
            argmax_key = "anchor_argmax" if role == "anchor" else "code_argmax"
            result[role] = {
                "functional_pair_correct": sum(r[margin_key] * (1 if r["target_role"] == 0 else -1) > 0 for r in choices),
                "positions": len(choices),
                "native_exact_target": sum(r[argmax_key] == r["candidates"][r["target_role"]] for r in choices),
                "by_arm": {a: int(sum(scores[role][a][q["id"]]["correct"] for q in eligible)) for a in ARMS},
            }
        groups[family] = result
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK), "evidence": evidence,
                                       "summary": groups, "matched_roles": pairs, "decisions": facts})
    print(groups, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "report", *old.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for action in args.actions:
        if action == "freeze":
            print(sha(LOCK), flush=True)
        elif action == "report":
            summarize(p)
        else:
            with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                run(p, action, device)
