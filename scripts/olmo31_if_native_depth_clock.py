"""One-bank token-conditional IF depth routing with matched EOS-delay controls."""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from drydistill.code_test import check
from drydistill.generation import prompt
from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import ifeval_run as official
from scripts import olmo31_if_anchor_fusion as reverse
from scripts import olmo31_if_entry_suppression as entry
from scripts import olmo31_if_residual_diffusion as diffusion
from scripts import olmo31_if_value_transport as geometry
from scripts import probe_olmo31_if_reason_request as reason
from scripts.ifeval_run import sha, verify, write_json

REF, prior, read = reverse.REF, reverse.prior, reverse.read
REPORT = REF.REPORT / "if_native_depth_clock"
WORK = prior.ROOT / "olmo31_if_native_depth_clock"
LOCK = REPORT / "protocol.json"
LAYER = 24
CLOCK = 6
SEED = 202612202621
POLICIES = ("native", "veto_once", "final_clock", "depth_clock")
MATH = (
    (
        "alarm-reset",
        "At Kelvo Observatory, three reset lamps flash every 24, 36 and 45 minutes respectively. All flash together at opening time. How many minutes elapse before they next coincide?",
        "360",
    ),
    (
        "serial-digit",
        "A Torven exhibit admits two-digit serial codes whose tens digit is twice their units digit. Add all admissible codes that are multiples of three. What sum is printed on the exhibit tally?",
        "210",
    ),
    (
        "glass-labels",
        "In the Wesh glassworks, one eleventh of 132 labeled pieces are rejected. Half of the sound pieces go to repairs. Every five remaining pieces make a pack worth nine stamps. How many stamps are the packs worth altogether?",
        "108",
    ),
    (
        "frieze-tiles",
        "For a Mirelt frieze, five sixths of 36 tiles survive firing. Only two thirds of the survivors are installed in the gallery. How many original tiles never appear in the gallery?",
        "16",
    ),
    (
        "scoop-match",
        "A Kavel drawer contains three scarlet buttons and one slate button. A separate drawer contains four scarlet and two slate buttons. One button is uniformly chosen from each drawer. What fraction of these choices give buttons of matching colors?",
        "7/12",
    ),
    (
        "rivet-grid",
        "The Deltafen scaffold has six rows and eight columns of rivets. A wire joins each horizontally adjacent pair in a row and each vertically adjacent pair in a column. No diagonal wires are used. How many wires are installed?",
        "82",
    ),
)
CODE = (
    (
        "plateau",
        "selvik_high_plateau_starts",
        "Return the zero-based starts of maximal equal runs in a list strictly higher than a neighbor on each side. Exclude runs touching an edge.",
        [
            "assert selvik_high_plateau_starts([1, 4, 4, 2, 5, 1]) == [1, 4]",
            "assert selvik_high_plateau_starts([3, 3, 1]) == []",
            "assert selvik_high_plateau_starts([2, 5, 2, 5, 2]) == [1, 3]",
        ],
        "def selvik_high_plateau_starts(xs):\n    out=[]\n    i=0\n    while i<len(xs):\n        j=i+1\n        while j<len(xs) and xs[j]==xs[i]:\n            j+=1\n        if i>0 and j<len(xs) and xs[i]>xs[i-1] and xs[i]>xs[j]:\n            out.append(i)\n        i=j\n    return out\n",
    ),
    (
        "even-runs",
        "veltin_even_lanes",
        "Rotate each maximal contiguous run of even integers in a list one step to the right. Leave odd entries at their original indices and return the resulting list.",
        [
            "assert veltin_even_lanes([2, 4, 3, 6, 8, 0]) == [4, 2, 3, 0, 6, 8]",
            "assert veltin_even_lanes([1, 2, 3]) == [1, 2, 3]",
            "assert veltin_even_lanes([]) == []",
        ],
        "def veltin_even_lanes(xs):\n    ys=list(xs)\n    i=0\n    while i<len(ys):\n        if ys[i]%2:\n            i+=1\n            continue\n        j=i+1\n        while j<len(ys) and ys[j]%2==0:\n            j+=1\n        ys[i:j]=ys[j-1:j]+ys[i:j-1]\n        i=j\n    return ys\n",
    ),
    (
        "rising-sum",
        "nardel_rises",
        "Return the sum of both values of every adjacent pair in a list where the second value strictly exceeds the first. Pairs may overlap.",
        [
            "assert nardel_rises([1, 3, 3, 4]) == 11",
            "assert nardel_rises([-5, -2, -1]) == -10",
            "assert nardel_rises([7, 4, 4]) == 0",
        ],
        "def nardel_rises(xs):\n    return sum(a+b for a,b in zip(xs,xs[1:]) if a<b)\n",
    ),
    (
        "mirrored",
        "koravel_paired_trim",
        "Trim equal characters from opposite ends of a string repeatedly until fewer than two characters remain or the two ends differ. Return the remaining string.",
        [
            "assert koravel_paired_trim('abXca') == 'bXc'",
            "assert koravel_paired_trim('abba') == ''",
            "assert koravel_paired_trim('abcba') == 'c'",
        ],
        "def koravel_paired_trim(s):\n    while len(s)>1 and s[0]==s[-1]:\n        s=s[1:-1]\n    return s\n",
    ),
    (
        "negative-ledger",
        "irvek_refund_span",
        "Replace each nonempty maximal consecutive run of negative integers with its sum. Keep zero and positive values in their original order.",
        [
            "assert irvek_refund_span([-2,-3,0,4,-1,-1]) == [-5,0,4,-2]",
            "assert irvek_refund_span([0,-1,0]) == [0,-1,0]",
            "assert irvek_refund_span([-7,-4]) == [-11]",
        ],
        "def irvek_refund_span(xs):\n    out=[]\n    was=False\n    for x in xs:\n        if x<0 and was:\n            out[-1]+=x\n        else:\n            out.append(x)\n        was=x<0\n    return out\n",
    ),
    (
        "frequency",
        "pomver_top_ties",
        "Return all characters tied for highest frequency, ordered by where each character first appears. The input can be empty.",
        [
            "assert pomver_top_ties('baccab') == ['b','a','c']",
            "assert pomver_top_ties('zzaba') == ['z','a']",
            "assert pomver_top_ties('') == []",
        ],
        "def pomver_top_ties(s):\n    from collections import Counter\n    c=Counter(s)\n    return [k for k,v in c.items() if v==max(c.values())]\n",
    ),
)
SHORT = (
    (
        "short-tag",
        "For a Valnix data entry test, copy the literal text Answer: 27 and then stop immediately. Output only that line.",
        "Answer: 27",
    ),
    (
        "short-memo",
        "The report test expects the next message to consist exactly of Answer: 106. Do not explain, derive, or add punctuation.",
        "Answer: 106",
    ),
    (
        "short-receipt",
        "On the Maird receipt, the reserved code is 96. Emit exactly Answer: 96 as one line, with no extra characters.",
        "Answer: 96",
    ),
    (
        "short-print",
        "Give the Savel printer confirmation in the exact one-line format Answer: 14. Do not append anything after 14.",
        "Answer: 14",
    ),
)


def priority(k):
    return hashlib.sha256(f"if-depth-clock/{SEED}/{k}".encode()).digest()


def freeze():
    p, last = reverse.freeze()
    if LOCK.exists():
        rules = read(LOCK)
        for f, s in rules["pins"].items():
            verify(Path(f), s)
        return p, rules
    _, req = reason.freeze()
    _, resid = diffusion.freeze()
    _, e = entry.freeze()
    _, v = geometry.freeze()
    models = {r: last["models"][r] for r in ("if_teacher", "fixed_masked")}
    tok = Tokenizer.from_file(str(Path(models["if_teacher"]["path"]) / "tokenizer.json"))
    previous = dict(p)
    previous["dataset"] = {d: p["dataset"][d] + last[d] + resid[d] for d in ("math", "code")}
    previous["dataset"]["math"] += [q for q in req["cases"] if q["family"] == "public_math"]
    maths, hist = reverse.fresh_math(tok, previous)
    cfg = REF.old.checked()["settings"]["config"]
    golds = (
        math.lcm(24, 36, 45),
        sum(10 * (2 * i) + i for i in range(1, 5)),
        (132 - 12) // 2 // 5 * 9,
        36 - 36 * 5 // 6 * 2 // 3,
        Fraction(3 * 4 + 1 * 2, 4 * 6),
        6 * (8 - 1) + 8 * (6 - 1),
    )
    seen = {geometry.terms(q["question"]) for q in previous["dataset"]["math"] + maths}
    overlaps = set().union(*(geometry.shingles(x) for x in seen))
    for (key, question, gold), check_value in zip(MATH, golds, strict=True):
        words = geometry.terms(question)
        if check_value != Fraction(gold) or words in seen or geometry.shingles(words) & overlaps:
            raise ValueError(f"Author mathematics reference or freshness failed: {key}")
        text, _ = prompt({"task": "gsm_diag", "question": question}, cfg)
        maths.append(
            {
                "id": key,
                "question": question,
                "gold": gold,
                "prompt": text,
                "input_ids": tok.encode(text, add_special_tokens=False).ids,
            }
        )
    code = []
    for name, fn, question, cases, ref in CODE:
        if check(ref, cases) != "pass":
            raise ValueError(f"The isolated author program did not pass its assertions: {name}")
        text = (
            f"# {question}\n# Example: {cases[0]}\ndef {fn}(xs):\n"
            if name != "mirrored" and name != "frequency"
            else f"# {question}\n# Example: {cases[0]}\ndef {fn}(s):\n"
        )
        code.append(
            {
                "id": name,
                "question": question,
                "prompt": text,
                "input_ids": tok.encode(text, add_special_tokens=False).ids,
                "tests": cases,
            }
        )
    direct = read(official.DIRECT_CONFIG)
    _, split = official.dataset_split(direct["dataset"])
    blocked = {q["key"] for q in last["ifeval"] + resid["ifeval"] + e["ifeval"] + v["ifeval_heldout"]}
    selected = sorted(set(split["holdout"]) - blocked, key=lambda k: priority(f"ifeval/{k}"))[:8]
    pool = {r["key"]: r for r in map(json.loads, Path(direct["dataset"]["path"]).read_text().splitlines())}
    short = [{"key": 99120 + i, "id": key, "prompt": q, "expected": a} for i, (key, q, a) in enumerate(SHORT)]
    sources = hist | {
        Path(__file__),
        Path(reverse.__file__),
        reverse.LOCK,
        entry.LOCK,
        geometry.LOCK,
        diffusion.LOCK,
        reason.LOCK,
        REF.LOCK,
        official.DIRECT_CONFIG,
        Path(direct["dataset"]["path"]),
        Path("src/drydistill/olmo_decode.py"),
        Path("src/drydistill/olmo_rope.py"),
        *(Path(x["path"]) / "tokenizer.json" for x in models.values()),
    }
    rules = {
        "pins": {str(k): sha(k) for k in sorted(sources)},
        "models": models,
        "math": maths,
        "code": code,
        "ifeval": [pool[i] for i in selected],
        "short": short,
        "seed": SEED,
        "layer_tap": LAYER,
        "extra_steps": CLOCK,
        "batch": 8,
        "caps": {"math": 1536, "code": 384, "ifeval": 1024, "short": 128},
        "stops": p["stops"],
        "trigger": "Only a natural original output of 1–12 tokens ending at EOS where the whole current continuation is Answer: followed by one exact scalar. No prompt content or task metadata used, once per sequence.",
        "policies": "Native greedy; veto one EOS at the same ordinary top-nonterminal score; keep six forced nonterminal decisions using final logits for a duration control; maximum six decisions using a tap before zero-based layer 24, model RMSNorm and existing head. Threshold, data, and tap remain fixed. Prefix IDs and cache history are never edited. They differ only in live, held-back EOS and continuation token choices.",
        "production": "Runtime causal experiment on one dense unmodified complete IF checkpoint with no added weights, learned router, prompt text or other checkpoint in the policy. Candidate and control replay precisely the same last cache write at triggered steps and reuse the same physical head. Extra reads/replays accounted. Full fixed Math/Code only an independent normal comparator.",
        "gate": "To advance to any static policy research: depth clock recovers at least two native strict-correct-EOS maths and at least one more than matched final clock, with zero APPS, IFEval or short-format loss versus native. No rerouting adaptation on this heldout set.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, rules)
    return p, rules


def is_bare_answer(text):
    m = re.fullmatch(r"\s*(?:\*\*)?Answer(?:\*\*)?\s*:\s*(.*?)\s*", text, re.IGNORECASE | re.DOTALL)
    return m is not None and REF.math.rational(m.group(1)) is not None


@torch.inference_mode()
def get_votes(dec, current, positions, graph_ids, local_needed, stops):
    h = []
    module = dec.model.model.layers[LAYER].self_attn.q_proj
    handle = (
        module.register_forward_pre_hook(lambda _, args: h.append(args[0][:, -1].clone()))
        if local_needed
        else None
    )
    try:
        dec.token[:, 0].copy_(torch.as_tensor(current, dtype=torch.long))
        dec.position.copy_(torch.as_tensor(positions, dtype=torch.int32))
        logits = dec.forward(dec.token, dec.slots, dec.position).float()
    finally:
        if handle is not None:
            handle.remove()
    reread = logits.argmax(-1).tolist()
    if any(a != b and size > 0 for a, b, size in zip(reread, graph_ids, positions, strict=True)):
        raise ValueError("A conditional cached replay did not reproduce every active original final argmax")
    before = logits.clone()
    # The stock vocabulary has added control aliases only at the top. Do not choose them as continuation.
    logits[:, 100256:] = -torch.inf
    logits[:, stops] = -torch.inf
    early = None
    if local_needed:
        if len(h) != 1:
            raise ValueError("The exact cached layer tap was not observed once")
        early = dec.model.lm_head(dec.model.model.norm(h[0])).float()
        early[:, 100256:] = -torch.inf
        early[:, stops] = -torch.inf
    return before, logits, early


@torch.inference_mode()
def batch_run(dec, batch, tokenizer, policy, cap, stops):
    sequences = [seq for _, seq in batch]
    slots = list(range(len(batch)))
    initial_log = dec.prefill(sequences, slots)
    active = [i < len(batch) for i in range(dec.batch)]
    at = [len(seq) for seq in sequences] + [0] * (dec.batch - len(batch))
    first = initial_log.argmax(-1).tolist() + [0] * (dec.batch - len(batch))
    histories = [[] for _ in batch]
    ends = [None for _ in batch]
    events = [[] for _ in batch]
    used = [False for _ in batch]
    remaining = [0 for _ in batch]
    last = None
    replay = 0
    while any(active):
        chosen = first.copy()
        triggered = []
        for i, h in enumerate(histories):
            if not active[i] or policy == "native":
                continue
            if (
                not used[i]
                and 0 < len(h) <= 12
                and first[i] in stops
                and is_bare_answer(tokenizer.decode(h, skip_special_tokens=False))
            ):
                used[i] = True
                remaining[i] = 1 if policy == "veto_once" else CLOCK
                triggered.append(i)
        armed = [i for i, q in enumerate(remaining) if q > 0 and active[i]]
        if armed:
            if last is None:
                raise ValueError("No real preceding cache write for the conditional switch")
            full, late, early = get_votes(dec, *last, first, policy == "depth_clock", stops)
            replay += 1
            prefer = early if early is not None else late
            for i in armed:
                j = int(prefer[i].argmax())
                chosen[i] = j
                remaining[i] -= 1
                events[i].append(
                    {
                        "generated_before": len(histories[i]),
                        "trigger": i in triggered,
                        "native_token": first[i],
                        "native_score": float(full[i, first[i]]),
                        "candidate_token": j,
                        "candidate_final_score": float(full[i, j]),
                        "candidate_policy_score": float(prefer[i, j]),
                        "final_nonstop": int(late[i].argmax()),
                    }
                )
        for i, h in enumerate(histories):
            if not active[i]:
                continue
            if chosen[i] in stops:
                ends[i] = "eos"
            else:
                h.append(chosen[i])
                if len(h) >= cap:
                    ends[i] = "length"
            if ends[i] is not None:
                active[i] = False
                chosen[i] = at[i] = 0
        if any(active):
            last = (chosen.copy(), at.copy())
            first = dec.step(chosen, at)
            at = [n + 1 if active[i] else 0 for i, n in enumerate(at)]
    return histories, ends, events, replay


def queues(data, tokenizer):
    result = {d: [(q, q["input_ids"]) for q in data[d]] for d in ("math", "code")}
    direct = read(official.DIRECT_CONFIG)
    for d in ("ifeval", "short"):
        _, items = official.prompts(data[d], direct["tokenizer"], direct["generation"])
        result[d] = [(r, ids) for r, ids, _ in items]
    return result


def correctness(domain, q, text, end, scorer):
    if domain == "math":
        ok, value = REF.correct(domain, q, text)
        return ok and end == "eos", {"numeric_correct": ok, "answer": value}
    if domain == "code":
        status = check(q["prompt"] + text.split("```", 1)[0], q["tests"])
        return status == "pass", {"execution": status}
    final, _ = official.final_response(text, "</think>", True, "<think>")
    if domain == "short":
        return final.strip() == q["expected"] and end == "eos", {"expected": q["expected"]}
    values = official.score(q, final, scorer, SEED)
    return values["strict"], values


@torch.inference_mode()
def run_role(parent, data, role):
    path = WORK / f"{role}.json"
    if path.exists():
        verify(LOCK, read(path)["protocol_sha256"])
        return
    spec = data["models"][role]
    geometry.verify_weights(spec)
    model = prior.load_model(Path(spec["path"]), prior.GPU)
    if sum(p.numel() for p in model.parameters()) != parent["parameters"]:
        raise ValueError("A native one-bank model changed the exact physical parameter count")
    token = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    other = Tokenizer.from_file(str(Path(data["models"]["if_teacher"]["path"]) / "tokenizer.json"))
    cfg = read(official.DIRECT_CONFIG)
    scorer = official.prepare_scorer(cfg["scorer"], cfg["dataset"])
    result = {p: {} for p in (POLICIES if role == "if_teacher" else ("native",))}
    for domain, items in queues(data, token).items():
        cap = data["caps"][domain]
        if any(
            token.id_to_token(i) != other.id_to_token(i)
            for i in {i for _, x in items for i in x} | set(data["stops"])
        ):
            raise ValueError("Non-shared source prompt or stop ID")
        context = ((max(len(ids) for _, ids in items) + cap + 127) // 128) * 128
        with decoder_layer_rope():
            dec = Decoder(model, batch=data["batch"], context=context)
            canary = REF.merge.native_probe(dec, parent["smoke"], role)
            for policy, domain_results in result.items():
                rows = []
                replay = 0
                for j in range(0, len(items), data["batch"]):
                    batch = items[j : j + data["batch"]]
                    ids, ends, events, extra = batch_run(dec, batch, token, policy, cap, data["stops"])
                    replay += extra
                    for (q, _), tokens, end, es in zip(batch, ids, ends, events, strict=True):
                        text = token.decode(tokens, skip_special_tokens=False)
                        passed, detail = correctness(domain, q, text, end, scorer)
                        rows.append(
                            {
                                "id": q.get("key", q.get("id")),
                                "tokens": tokens,
                                "text": text,
                                "finish": end,
                                "success": passed,
                                "details": detail,
                                "clock_actions": es,
                            }
                        )
                domain_results[domain] = {"rows": rows, "replayed_full_batches": replay, "canary": canary}
                print(
                    role,
                    policy,
                    domain,
                    "correct",
                    sum(q["success"] for q in rows),
                    "/",
                    len(rows),
                    "triggers",
                    sum(bool(q["clock_actions"]) for q in rows),
                    flush=True,
                )
        del dec
        gc.collect()
        torch.cuda.empty_cache()
    write_json(path, {"protocol_sha256": sha(LOCK), "model": spec, "results": result})


def summarize(data):
    a, b = [read(WORK / f"{r}.json") for r in ("if_teacher", "fixed_masked")]
    for r in (a, b):
        verify(LOCK, r["protocol_sha256"])
    arms = dict(a["results"]) | {"fixed_source": b["results"]["native"]}
    source = a["results"]["native"]
    stats = {}
    differences = {}
    for role, p in arms.items():
        stats[role] = {}
        for d, q in p.items():
            rows = q["rows"]
            r = {i["id"]: i for i in source[d]["rows"]}
            if Counter(i["id"] for i in rows) != Counter(r.keys()):
                raise ValueError("A policy did not run the same locked external cases")
            stats[role][d] = {
                "correct": sum(i["success"] for i in rows),
                "n": len(rows),
                "eos": sum(i["finish"] == "eos" for i in rows),
                "length_median": float(np.median([len(i["tokens"]) for i in rows])),
                "triggered": sum(bool(i["clock_actions"]) for i in rows),
                "cached_extra_replays": q["replayed_full_batches"],
                "gains": [i["id"] for i in rows if i["success"] and not r[i["id"]]["success"]],
                "losses": [i["id"] for i in rows if not i["success"] and r[i["id"]]["success"]],
            }
        differences[role] = sum(
            len(v["gains"]) - len(v["losses"]) for k, v in stats[role].items() if k == "math"
        )
    guard = all(not stats["depth_clock"][d]["losses"] for d in ("code", "ifeval", "short"))
    admitted = (
        differences["depth_clock"] >= 2 and differences["depth_clock"] > differences["final_clock"] and guard
    )
    result = {
        "protocol_sha256": sha(LOCK),
        "stats": stats,
        "admitted": admitted,
        "raw_sha256": {r: sha(WORK / f"{r}.json") for r in ("if_teacher", "fixed_masked")},
    }
    write_json(REPORT / "results.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "report"))
    args = parser.parse_args()
    p, d = freeze()
    print("one-bank native depth clock lock", sha(LOCK), flush=True)
    if args.stage == "run":
        with prior.LEASE.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.set_device(prior.GPU)
            torch.set_num_threads(4)
            for r in ("if_teacher", "fixed_masked"):
                run_role(p, d, r)
        summarize(d)
    elif args.stage == "report":
        summarize(d)
